from collections.abc import Callable, Sequence
from pathlib import Path

import mlflow
import pandas as pd

from jepa_fm.evals.extract import FeatureExtractor, build_extractor
from jepa_fm.evals.report import log_or_warn
from jepa_fm.evals.runner import (
    checkpoint_run,
    evaluate,
    load_evals_tasks,
    log_checkpoint,
    select_checkpoints,
)
from jepa_fm.runtime.config import EvalsConfig


def run_after_training(
    evals: EvalsConfig,
    checkpoints: Sequence[Path],
    extractor_factory: Callable[..., FeatureExtractor] = build_extractor,
) -> pd.DataFrame:
    if not checkpoints:
        raise ValueError("evals: the training run saved no checkpoint")
    chosen = select_checkpoints(checkpoints, evals.checkpoints)
    tasks = load_evals_tasks(evals)
    if not tasks:
        return pd.DataFrame()

    nested = mlflow.active_run() is not None
    summaries = []
    for ckpt in chosen:
        ckpt = Path(ckpt).expanduser()
        with checkpoint_run(
            evals.mlflow_experiment, ckpt, [task.name for task in tasks], nested=nested
        ):
            result = evaluate(ckpt, tasks, evals, extractor_factory)
            print(f"ckpt={ckpt.name}: {len(result.summary)} row(s)")
            log_or_warn(
                ckpt.stem,
                lambda: log_checkpoint(evals.mlflow_experiment, ckpt, result, nested),
            )
        summaries.append(result.summary.assign(ckpt=str(ckpt)))
    return pd.concat(summaries, ignore_index=True)
