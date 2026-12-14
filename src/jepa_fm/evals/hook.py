from collections.abc import Callable, Sequence
from pathlib import Path

import mlflow
import pandas as pd

from jepa_fm.evals.extract import FeatureExtractor, build_extractor
from jepa_fm.evals.report import eval_run, log_results
from jepa_fm.evals.runner import (
    evaluate,
    load_evals_tasks,
    log_summary,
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
        result = evaluate(ckpt, tasks, evals, extractor_factory)
        print(f"ckpt={ckpt.name}: {len(result.summary)} row(s)")
        with eval_run(evals.mlflow_experiment, f"eval-{ckpt.stem}", nested=nested):
            log_summary(ckpt, result.summary)
            if not result.probe.empty:
                log_results(result.probe, result.out_dir)
        summaries.append(result.summary.assign(ckpt=str(ckpt)))
    return pd.concat(summaries, ignore_index=True)
