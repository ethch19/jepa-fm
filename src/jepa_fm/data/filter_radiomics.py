import argparse
import contextlib
import io
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from neuroCombat import neuroCombat

from jepa_fm.data.utils import PARQUET_META_KEY, read_schema_meta

_STEP_FORMS = "match:<csv>, top:<csv>:<n>, combat, heterogeneity"

_STEPS: dict[str, tuple[str, int]] = {
    form.split(":")[0]: (form, form.count(":")) for form in _STEP_FORMS.split(", ")
}

_MASK_SUFFIX = re.compile(r"[_.]Mask[_.]([123])$")
_MASK_WORD = re.compile(r"mask[\s_.]*([123])$")

_FEATURE_COLUMNS = ("feature", "feature_name")
_MASK_COLUMNS = ("mask", "mask_type")


class FeatureRequest(NamedTuple):
    raw: str
    name: str
    mask: str | None
    rank: int


class Resolution(NamedTuple):
    kept: list[str]
    unmatched: list[FeatureRequest]
    skipped_by_mask: list[FeatureRequest]
    checked: int  # rows that survived the mask filter before the top-n cap


def normalise_feature_name(name: str) -> tuple[str, str | None]:
    """Drop a trailing ``_Mask_<k>`` / ``.Mask.<k>`` suffix.
    Replace every ``.`` with ``-``"""
    mask = None
    suffix = _MASK_SUFFIX.search(name)
    if suffix:
        mask = "tumour" if suffix.group(1) == "1" else suffix.group(1)
        name = name[: suffix.start()]

    return name.replace(".", "-"), mask


def _mask_type(value: str | int | float | None) -> str | None:
    if bool(pd.isna(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip().lower()
    code = _MASK_WORD.search(text)
    if code:
        return "tumour" if code.group(1) == "1" else code.group(1)
    return "tumour" if text in ("1", "tumour") else (text or None)


def read_feature_list(path: Path) -> list[FeatureRequest]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    column = next((col for col in _FEATURE_COLUMNS if col in frame.columns), None)
    if column is None:
        raise SystemExit(
            f"{path.name}: no feature column, expected 'feature' or 'feature_name'; "
            f"found {sorted(frame.columns)}"
        )

    ranks = frame["rank"] if "rank" in frame.columns else range(len(frame))
    mask_column = next((col for col in _MASK_COLUMNS if col in frame.columns), None)
    masks = frame[mask_column] if mask_column is not None else [None] * len(frame)

    requests = []
    for rank, raw, mask in zip(ranks, frame[column], masks):
        name, suffix_mask = normalise_feature_name(str(raw).strip())
        requests.append(
            FeatureRequest(
                raw=str(raw),
                name=name,
                mask=suffix_mask or _mask_type(mask),
                rank=int(rank),
            )
        )
    return sorted(requests, key=lambda request: request.rank)


def resolve(
    requests: Sequence[FeatureRequest],
    columns: Sequence[str],
    mask: str = "tumour",
    n: int | None = None,
) -> Resolution:
    requested = [request for request in requests if request.mask in (None, mask)]
    if not requested:
        masks = sorted({request.mask for request in requests if request.mask})
        raise SystemExit(f"no rows with mask {mask!r}; the feature list has {masks}")

    repeats = [name for name, count in Counter(r.name for r in requested).items() if count > 1]
    if repeats:
        raise SystemExit(f"feature list repeats {', '.join(repeats)}")

    available = set(columns)
    unmatched = [request for request in requested if request.name not in available]
    matched = [request.name for request in requested if request.name in available]
    return Resolution(
        kept=matched[:n],
        unmatched=unmatched,
        skipped_by_mask=[
            request for request in requests if request.mask is not None and request.mask != mask
        ],
        checked=len(requested),
    )


def anova_r2(features: np.ndarray, batch: np.ndarray) -> np.ndarray:
    grand = features.mean(axis=0)
    between = np.zeros(features.shape[1])
    for cohort in np.unique(batch):
        rows = batch == cohort
        between += rows.sum() * (features[rows].mean(axis=0) - grand) ** 2
    total = ((features - grand) ** 2).sum(axis=0)
    return np.divide(between, total, out=np.zeros_like(between), where=total > 0)


def harmonise(
    features: np.ndarray, batch: np.ndarray
) -> tuple[np.ndarray, list[dict[str, int | str]], np.ndarray]:
    cohorts, counts = np.unique(batch, return_counts=True)
    short = [
        f"cohort {cohort!r} has {count} lesion(s)"
        for cohort, count in zip(cohorts, counts)
        if count < 2
    ]
    if short:
        raise SystemExit(f"{'; '.join(short)}; ComBat needs at least 2")

    dropped: list[dict[str, int | str]] = []
    mad = np.median(np.abs(features - np.median(features, axis=0)), axis=0)
    keep = mad != 0
    if not keep.all():
        dropped.append(
            {"stage": "constant", "removed": int((~keep).sum()), "remaining": int(keep.sum())}
        )
        features = features[:, keep]

    if features.shape[1] < 2:
        raise SystemExit(f"harmonise needs at least two features, got {features.shape[1]}")

    before = anova_r2(features, batch)

    with contextlib.redirect_stdout(io.StringIO()):
        harmonised = np.asarray(
            neuroCombat(
                dat=features.T,
                covars=pd.DataFrame({"dataset": batch}),
                batch_col="dataset",
                eb=True,
            )["data"]
        ).T

    offending = np.flatnonzero(~np.isfinite(harmonised).all(axis=0)).tolist()
    if offending:
        raise SystemExit(f"harmonise produced non-finite values for features {offending}")

    after = anova_r2(harmonised, batch)
    print(
        f"combat: anova R² median {np.median(before):.2f} -> {np.median(after):.2f}, "
        f"max {before.max():.2f} -> {after.max():.2f}"
    )
    return harmonised, dropped, keep


def zero_mad_features(features: np.ndarray, batch: np.ndarray) -> np.ndarray:
    keep = np.ones(features.shape[1], dtype=bool)
    for cohort in np.unique(batch):
        rows = features[batch == cohort]
        keep &= np.median(np.abs(rows - np.median(rows, axis=0)), axis=0) > 0
    return keep


def rcv(features: np.ndarray) -> np.ndarray:
    mad = np.median(np.abs(features - np.median(features, axis=0)), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = mad / np.abs(np.median(features, axis=0))
    return np.asarray(scores, dtype=float)


def rm_correlated_features(features: np.ndarray, max_abs_rho: float) -> list[int]:
    matrix = np.nan_to_num(np.abs(pd.DataFrame(features).corr(method="pearson").to_numpy()))
    if matrix.size == 0:
        return []
    mean_abs = matrix.mean(axis=0)
    rows, cols = np.nonzero(np.triu(matrix > max_abs_rho, k=1))
    delete = np.where(mean_abs[cols] > mean_abs[rows], cols, rows)
    return sorted(set(range(matrix.shape[1])) - set(delete.tolist()))


def _rank(scores: np.ndarray, n: int) -> np.ndarray:
    return np.argsort(-np.nan_to_num(scores, nan=0.0, posinf=0.0))[:n]


def heterogeneity(
    features: np.ndarray, batch: np.ndarray, n: int
) -> tuple[list[int], np.ndarray, list[dict], list[float]]:
    mask = zero_mad_features(features, batch)
    survivors = np.flatnonzero(mask)
    dropped: list[dict] = []
    if not mask.all():
        dropped.append(
            {"stage": "degenerate", "removed": int((~mask).sum()), "remaining": len(survivors)}
        )

    harmonised, combat_dropped, combat_keep = harmonise(features[:, mask], batch)
    dropped.extend(combat_dropped)
    survivors = survivors[combat_keep]

    scores = rcv(harmonised)
    ranked = _rank(scores, n)
    return (
        [int(survivors[index]) for index in ranked],
        harmonised[:, ranked],
        dropped,
        scores.tolist(),
    )


def _parse_step(spec: str) -> tuple[str, Path | None, int | None]:
    name, *rest = spec.split(":")
    if name not in _STEPS:
        raise SystemExit(f"unknown step {spec!r}; expected one of {_STEP_FORMS}")
    form, arity = _STEPS[name]
    if len(rest) != arity:
        raise SystemExit(
            f"--step {spec!r}: {name} takes {form}, got {len(rest)} field(s)"
        )
    if name in ("combat", "heterogeneity"):
        return name, None, None
    if not rest[0]:
        raise SystemExit(f"--step {spec!r}: missing csv path")
    if name == "match":
        return "match", Path(rest[0]), None
    try:
        n = int(rest[1])
    except ValueError:
        raise SystemExit(f"--step {spec!r}: top needs an integer cap, got {rest[1]!r}") from None
    if n < 1:
        raise SystemExit(f"--step {spec!r}: top needs a cap of at least 1, got {rest[1]!r}")
    return "top", Path(rest[0]), n


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter a radiomics cache by feature list, ComBat and rCV"
    )
    parser.add_argument("--radiomics", type=Path, required=True)
    parser.add_argument("--lesions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", action="append", required=True,
                        help=f"repeatable; one of {_STEP_FORMS}")
    parser.add_argument("--n-features", type=int, default=15)
    parser.add_argument("--max-abs-rho", type=float, default=0.99)
    parser.add_argument("--min-features", type=int, default=10)
    args = parser.parse_args(argv)
    if args.n_features < 1:
        raise SystemExit(f"--n-features must be >= 1, got {args.n_features}")
    args.step = [_parse_step(spec) for spec in args.step]
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    steps = {name for name, _, _ in args.step}
    if ({"combat", "heterogeneity"} & steps) == {"combat", "heterogeneity"}:
        raise SystemExit(
            "--step heterogeneity harmonises internally; do not combine it with "
            "--step combat in either order"
        )
    meta = read_schema_meta(args.radiomics, PARQUET_META_KEY)
    table = pq.read_table(args.radiomics)
    if "uuid" not in table.column_names:
        raise SystemExit(f"{args.radiomics.name}: no uuid column")
    uuids = [str(uuid) for uuid in table.column("uuid").to_pylist()]
    columns = [name for name in table.column_names if name != "uuid"]
    features = table.select(columns).to_pandas().to_numpy(dtype=np.float32)

    schema = pq.read_schema(args.lesions)
    missing = [name for name in ("uuid", "dataset") if name not in schema.names]
    if missing:
        raise SystemExit(f"{args.lesions.name}: missing lesion column(s) {missing}")
    rows = pq.read_table(args.lesions, columns=["uuid", "dataset"]).to_pylist()
    if [str(row["uuid"]) for row in rows] != uuids:
        raise SystemExit(
            f"{args.lesions.name}: uuid order does not match {args.radiomics.name}"
        )

    batch = np.array([str(row["dataset"]) for row in rows])

    n_in = len(columns)
    stages: list[dict] = []
    warned: set[Path] = set()
    for name, csv, n in args.step:
        before = len(columns)
        dropped: list[dict] = []
        if name in ("match", "top"):
            if not csv.is_file():
                raise SystemExit(f"--step {name}: {csv} is not a file")
            resolution = resolve(read_feature_list(csv), columns, n=n)
            if resolution.unmatched and csv not in warned:
                warned.add(csv)
                print(
                    f"{csv.name}: {len(resolution.unmatched)} unmatched feature(s): "
                    + ", ".join(request.raw for request in resolution.unmatched)
                )
            where = {column: index for index, column in enumerate(columns)}
            features = features[:, [where[column] for column in resolution.kept]]
            columns = resolution.kept
            line = (
                f"{name} {csv.name}: {before} -> {len(columns)} "
                f"(skipped {len(resolution.unmatched)} unmatched, "
                f"{len(resolution.skipped_by_mask)} wrong mask)"
            )
            if name == "top":
                line += f", kept {len(resolution.kept)} of {resolution.checked} requested"
            print(line)
        elif name == "combat":
            features, dropped, combat_keep = harmonise(features, batch)
            columns = [column for column, kept in zip(columns, combat_keep) if kept]
        else:
            kept, harmonised, dropped, _ = heterogeneity(features, batch, args.n_features)
            features = harmonised
            columns = [columns[index] for index in kept]
        stages.append(
            {
                "stage": name,
                "removed": before - len(columns),
                "remaining": len(columns),
                "dropped": dropped,
            }
        )

    kept = rm_correlated_features(features, args.max_abs_rho)
    if len(kept) < len(columns):
        stages.append(
            {"stage": "correlated", "removed": len(columns) - len(kept), "remaining": len(kept)}
        )
        features = features[:, kept]
        columns = [columns[index] for index in kept]

    if len(columns) < args.min_features:
        raise SystemExit(
            f"selected {len(columns)} feature(s), below --min-features {args.min_features}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    filtered = pa.table(
        {"uuid": uuids, **{column: features[:, i] for i, column in enumerate(columns)}}
    )
    out_meta = {
        **meta,
        "mask": "tumour",
        "n_lesions": len(uuids),
        "n_features": len(columns),
        "selection": {
            **meta.get("selection", {}),
            "n_in": n_in,
            "n_out": len(columns),
            "stages": stages,
        },
    }
    pq.write_table(
        filtered.replace_schema_metadata(
            {PARQUET_META_KEY: json.dumps(out_meta, default=int).encode()}
        ),
        args.out,
        compression="zstd",
    )
    print(
        f"features {n_in} -> {len(columns)}: "
        + ", ".join(f"{stage['stage']} -{stage['removed']}" for stage in stages)
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
