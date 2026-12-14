from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jepa_fm.evals.models import score_metrics
from jepa_fm.evals.targets import Target, subset

# counts describe the cohort, not the model
_COUNTS = frozenset({"n_pos", "n_neg"})


@dataclass(frozen=True)
class StatsConfig:
    n_boot: int = 1000
    seed: int = 0


def _metric(target: Target, score: np.ndarray, metric: str) -> float:
    return float(score_metrics(target, score)[metric])


def bootstrap_ci(
    target: Target, score: np.ndarray, metric: str, cfg: StatsConfig
) -> tuple[float, float]:
    if cfg.n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(cfg.seed)
    values = np.asarray(score, dtype=np.float64)
    estimates = np.empty(cfg.n_boot, dtype=np.float64)
    for draw in range(cfg.n_boot):
        rows = rng.integers(0, target.n_rows, target.n_rows)
        estimates[draw] = _metric(subset(target, rows), values[rows], metric)
    low, high = np.nanpercentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def summarise(
    target: Target, score: np.ndarray, cfg: StatsConfig
) -> dict[str, float]:
    metrics = score_metrics(target, score)
    summary: dict[str, float] = dict(metrics)
    for metric, value in metrics.items():
        if metric in _COUNTS:
            continue
        if np.isnan(value):
            summary[f"{metric}_ci_low"] = float("nan")
            summary[f"{metric}_ci_high"] = float("nan")
            continue
        low, high = bootstrap_ci(target, score, metric, cfg)
        summary[f"{metric}_ci_low"] = low
        summary[f"{metric}_ci_high"] = high
    return summary
