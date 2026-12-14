from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

if TYPE_CHECKING:
    from jepa_fm.evals.linear_probe.probe import ProbeConfig


def fold_indices(
    frame: pd.DataFrame, labels: np.ndarray, cfg: ProbeConfig
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_rows = len(frame)
    if cfg.cv_folds <= 1:
        split = frame["split"].to_numpy()
        return [(np.flatnonzero(split == "train"), np.flatnonzero(split == "val"))]
    n_folds = min(cfg.cv_folds, n_rows)
    if "group" in frame.columns:
        splitter: StratifiedGroupKFold | StratifiedKFold = StratifiedGroupKFold(
            n_splits=n_folds, shuffle=True, random_state=cfg.fold_seed
        )
        return list(splitter.split(np.zeros(n_rows), labels, frame["group"].to_numpy()))
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg.fold_seed)
    return list(splitter.split(np.zeros(n_rows), labels))


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculates mean per group after CV, per task, dataset, selector and model"""
    skip = {"fold", "selected", "n_rows", "n_features", "n_pos", "n_neg"}
    metrics = [c for c in frame.select_dtypes("number").columns if c not in skip]
    keys = ["task", "dataset", "selector", "model"]
    grouped = frame.groupby(keys, sort=False)[metrics]
    means = cast(pd.DataFrame, grouped.mean())
    spread = cast(pd.DataFrame, grouped.std(ddof=0)).add_suffix("_sd")
    return means.join(spread).reset_index()
