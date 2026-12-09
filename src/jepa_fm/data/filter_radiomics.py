import contextlib
import io
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

MASK_OF_SUFFIX: dict[str, str] = {"1": "tumour", "2": "parenchymal", "3": "annular"}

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
        mask = MASK_OF_SUFFIX[suffix.group(1)]
        name = name[: suffix.start()]

    return name.replace(".", "-"), mask


def _mask_type(value: str | int | float | None) -> str | None:
    if bool(pd.isna(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if text in MASK_OF_SUFFIX:
        return MASK_OF_SUFFIX[text]
    code = _MASK_WORD.search(text.lower())
    if code:
        return MASK_OF_SUFFIX[code.group(1)]
    return text.lower() or None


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
    mask: str,
    n: int | None = None,
) -> Resolution:
    requested = [request for request in requests if request.mask == mask]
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
        skipped_by_mask=[request for request in requests if request.mask != mask],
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


def dedup_by_correlation(
    features: np.ndarray, order: Sequence[int], max_abs_rho: float
) -> list[int]:
    matrix = pd.DataFrame(features).corr(method="spearman").abs().to_numpy()
    kept: list[int] = []
    for idx in order:
        if matrix[idx, kept].max(initial=0.0) <= max_abs_rho:
            kept.append(int(idx))
    return kept


def heterogeneity(
    features: np.ndarray, batch: np.ndarray, n: int, max_abs_rho: float
) -> tuple[list[int], list[dict], list[float]]:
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
    ranked = np.argsort(-np.nan_to_num(scores, nan=0.0, posinf=0.0))[:n]
    chosen = [int(survivors[index]) for index in ranked]

    unique = dedup_by_correlation(harmonised[:, ranked], range(len(chosen)), max_abs_rho)
    kept = [chosen[position] for position in unique]
    if len(kept) < len(chosen):
        dropped.append(
            {"stage": "correlated", "removed": len(chosen) - len(kept), "remaining": len(kept)}
        )

    return kept, dropped, scores.tolist()
