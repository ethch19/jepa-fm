from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from jepa_fm.evals.tasks import Endpoint, TaskSpec

MAX_EXACT_LEVELS = 4


def strata_columns(endpoint: Endpoint, extra: Sequence[str] = ()) -> tuple[str, ...]:
    return ("dataset", endpoint.target_columns[0], *extra)


@dataclass(frozen=True)
class Assignment:
    split: np.ndarray
    draw: int
    smd: dict[str, float] = field(default_factory=dict)

    @property
    def max_smd(self) -> float:
        return max(self.smd.values(), default=0.0)


def draw_split(
    frame: pd.DataFrame,
    *,
    endpoint: Endpoint,
    val_fraction: float,
    seed: int,
    draw: int,
    exact_strata: Sequence[str] = (),
) -> np.ndarray:
    for column in exact_strata:
        if column not in frame.columns:
            raise ValueError(f"exact_strata {column!r} is not a column of the frame")
        levels = int(cast(pd.Series, frame[column]).nunique(dropna=False))
        if levels > MAX_EXACT_LEVELS:
            raise ValueError(
                f"exact_strata {column!r} has {levels} levels, "
                f"at most {MAX_EXACT_LEVELS} are allowed"
            )
    strata = strata_columns(endpoint, exact_strata)
    missing = [column for column in strata if column not in frame.columns]
    if missing:
        raise ValueError(f"missing strata column(s) {missing} in the frame")

    work = frame.reset_index(drop=True)
    split = np.full(len(work), "train", dtype=object)
    rng = np.random.default_rng(seed + draw)
    for key, block in work.groupby(list(strata), sort=True, dropna=False, observed=True):
        groups = sorted(block["group"].unique())
        if len(groups) == 1:
            print(f"{key}: 1 group, cannot hold out")
            continue
        n_val = min(len(groups) - 1, max(1, round(val_fraction * len(groups))))
        order = rng.permutation(len(groups))
        held_out = {groups[index] for index in order[:n_val]}
        split[block.index.to_numpy()[block["group"].isin(list(held_out)).to_numpy()]] = "val"

    overlap = set(work["group"][split == "train"]) & set(work["group"][split == "val"])
    if overlap:
        raise ValueError(f"group(s) in both train and val: {sorted(overlap)[:5]}")
    return split

def smd_continuous(train: np.ndarray, val: np.ndarray) -> float:
    """Standardised mean difference against the pooled standard deviation"""
    train, val = np.asarray(train, dtype=float), np.asarray(val, dtype=float)
    if len(train) < 2 or len(val) < 2:
        return 0.0
    pooled = (train.var(ddof=1) + val.var(ddof=1)) / 2
    if pooled == 0:
        return 0.0
    return float(abs(train.mean() - val.mean()) / np.sqrt(pooled))


def smd_categorical(train: pd.Series, val: pd.Series) -> float:
    train = pd.Series(train, dtype=object).fillna("<nan>")
    val = pd.Series(val, dtype=object).fillna("<nan>")
    worst = 0.0
    for level in set(train) | set(val):
        p_train = float((train == level).mean())
        p_val = float((val == level).mean())
        pooled = (p_train * (1 - p_train) + p_val * (1 - p_val)) / 2
        if pooled > 0:
            worst = max(worst, abs(p_train - p_val) / float(np.sqrt(pooled)))
    return worst


def balance_smd(
    frame: pd.DataFrame,
    split: np.ndarray,
    columns: Sequence[str],
    categorical_max_levels: int = 10,
) -> dict[str, float]:
    values: dict[str, float] = {}
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"{column!r} is not a column of the frame")
        series = cast(pd.Series, frame[column])
        continuous = bool(
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
            and series.nunique(dropna=True) > categorical_max_levels
        )
        train = cast(pd.Series, series[split == "train"])
        val = cast(pd.Series, series[split == "val"])
        if continuous:
            train, val = train.dropna(), val.dropna()
        if len(train) < 2 or len(val) < 2:
            print(f"{column}: too few rows for SMD")
            values[column] = 0.0
        elif continuous:
            values[column] = smd_continuous(
                train.to_numpy(dtype=float), val.to_numpy(dtype=float)
            )
        else:
            values[column] = smd_categorical(train, val)
    return values


def rerandomised_split(
    frame: pd.DataFrame,
    *,
    endpoint: Endpoint,
    balance_columns: Sequence[str],
    val_fraction: float,
    seed: int,
    n_tries: int,
    tolerance: float,
    exact_strata: Sequence[str] = (),
    categorical_max_levels: int = 10,
) -> Assignment:
    datasets = (
        "+".join(sorted(frame["dataset"].astype(str).unique()))
        if "dataset" in frame.columns
        else "frame"
    )
    missing = [column for column in balance_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{datasets}: balance column(s) {missing} are not in the frame")

    best: Assignment | None = None
    for draw in range(1, n_tries + 1):
        split = draw_split(
            frame,
            endpoint=endpoint,
            val_fraction=val_fraction,
            seed=seed,
            draw=draw,
            exact_strata=exact_strata,
        )
        candidate = Assignment(
            split, draw, balance_smd(frame, split, balance_columns, categorical_max_levels)
        )
        if best is None or candidate.max_smd < best.max_smd:
            best = candidate
        if candidate.max_smd <= tolerance:
            return candidate

    assert best is not None
    worst, value = max(best.smd.items(), key=lambda item: item[1], default=("", 0.0))
    print(f"{datasets}: no draw met SMD tolerance {tolerance}; worst {worst} at {value:.3f}")
    return best


def split_fingerprint(frame: pd.DataFrame, task: TaskSpec) -> str:
    digest = hashlib.sha256()
    digest.update(f"{task.name}\0{task.endpoint!r}\0".encode())
    pairs = sorted(zip(frame["dataset"].astype(str), frame["node_id"].astype(str)))
    for dataset, node_id in pairs:
        digest.update(f"{dataset}\0{node_id}\0".encode())
    return digest.hexdigest()


def load_split(path: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(path), columns=["dataset", "node_id", "split"])


def resolve_split(
    task: TaskSpec, frames: Mapping[str, pd.DataFrame], split_dir: Path
) -> pd.DataFrame:
    missing = [spec.name for spec in task.datasets if spec.name not in frames]
    if missing:
        raise ValueError(f"{task.name}: no frame for dataset(s) {missing}")
    pooled = pd.concat(
        [frames[spec.name] for spec in task.pooled_datasets], ignore_index=True
    )
    balance_columns = sorted({column for spec in task.datasets for column in spec.balance})

    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = split_dir / f"{task.name}.parquet"
    meta_path = split_dir / f"{task.name}.json"
    fingerprint = split_fingerprint(pooled, task)
    stored = load_split(parquet_path) if parquet_path.is_file() else None
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    if stored is not None and meta.get("fingerprint") == fingerprint:
        joined = pooled[["dataset", "node_id"]].merge(
            stored, on=["dataset", "node_id"], how="left"
        )
        if len(joined) != len(pooled) or bool(joined["split"].isna().any()):
            raise ValueError(
                f"{task.name}: split file is stale; {parquet_path} does not cover the "
                f"current rows, delete it to redraw"
            )
        split = joined["split"].to_numpy()
        print(f"split: {task.name} reused (draw {meta.get('draw')})")
    else:
        if stored is not None:
            old = str(meta.get("fingerprint", ""))
            print(f"split: {task.name} changed ({old[:8]} -> {fingerprint[:8]}), redrawing")
        assignment = rerandomised_split(
            pooled,
            endpoint=task.endpoint,
            balance_columns=balance_columns,
            val_fraction=task.val_fraction,
            seed=task.seed,
            n_tries=task.n_tries,
            tolerance=task.smd_tolerance,
            exact_strata=task.exact_strata,
            categorical_max_levels=task.categorical_max_levels,
        )
        split = assignment.split
        n_val = int((split == "val").sum())
        if n_val == 0:
            raise ValueError(
                f"{task.name}: the draw holds no validation row, nothing to select on"
            )
        pd.DataFrame(
            {"dataset": pooled["dataset"], "node_id": pooled["node_id"], "split": split}
        ).to_parquet(parquet_path, index=False)
        meta_path.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "seed": task.seed,
                    "draw": assignment.draw,
                    "max_smd": assignment.max_smd,
                    "smd": assignment.smd,
                    "n_train": int((split == "train").sum()),
                    "n_val": n_val,
                    "balance_columns": balance_columns,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

    parts = [pooled.assign(split=split)]
    parts.extend(
        frames[spec.name].assign(split="external") for spec in task.external_datasets
    )
    return pd.concat(parts, ignore_index=True)
