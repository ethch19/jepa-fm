from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from jepa_fm.evals.cohorts import Cohort, pooled
from jepa_fm.evals.models import score_metrics
from jepa_fm.evals.stats import StatsConfig, summarise
from jepa_fm.evals.targets import Target, target_from_frame
from jepa_fm.evals.tasks import DatasetRole, TaskSpec

ScoreFn = Callable[[Cohort], np.ndarray]


@dataclass(frozen=True)
class Scored:
    rows: pd.DataFrame
    predictions: dict[str, tuple[Target, np.ndarray]]


def score_cohort(
    task: TaskSpec, cohort: Cohort, score_fn: ScoreFn, stats_cfg: StatsConfig
) -> tuple[dict[str, float], tuple[Target, np.ndarray]]:
    target = target_from_frame(cohort.frame, task.endpoint)
    if target.n_rows == 0:
        raise ValueError(f"{cohort.name}: no rows to score")
    score = np.asarray(score_fn(cohort), dtype=np.float64)
    if score.shape[0] != target.n_rows:
        raise ValueError(
            f"{cohort.name}: {score.shape[0]} scores for {target.n_rows} rows"
        )
    metrics = {
        "n_rows": float(target.n_rows),
        **score_metrics(target, score),
        **summarise(target, score, stats_cfg),
    }
    return metrics, (target, score)


def score_stage(
    task: TaskSpec,
    cohorts: Sequence[Cohort],
    score_fn: ScoreFn,
    stats_cfg: StatsConfig,
    *,
    model: str,
    selector: str = "none",
    fold: int = -1,
    stage: str = "val",
    selected: bool = True,
    extra: Mapping[str, object] | None = None,
) -> Scored:
    """Score the pooled validation split and every external cohort"""
    labels: dict[str, object] = {
        "task": task.name,
        "stage": stage,
        "dataset": "pooled",
        "fold": fold,
        "selector": selector,
        "model": model,
        "selected": selected,
        **(extra or {}),
    }
    rows: list[dict[str, object]] = []
    predictions: dict[str, tuple[Target, np.ndarray]] = {}

    features, frame = pooled(cohorts, "val")
    if len(frame):
        cohort = Cohort("pooled", DatasetRole.POOLED, frame, features)
        metrics, predictions["pooled"] = score_cohort(task, cohort, score_fn, stats_cfg)
        rows.append({**labels, **metrics})

    for cohort in cohorts:
        if cohort.role is not DatasetRole.EXTERNAL:
            continue
        metrics, predictions[cohort.name] = score_cohort(
            task, cohort, score_fn, stats_cfg
        )
        rows.append(
            {**labels, "stage": "external", "dataset": cohort.name, "fold": -1, **metrics}
        )

    return Scored(pd.DataFrame(rows), predictions)
