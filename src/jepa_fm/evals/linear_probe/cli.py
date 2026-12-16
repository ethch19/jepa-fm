from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import hydra
import pandas as pd
from dotenv import load_dotenv
from omegaconf import DictConfig

from jepa_fm.evals.cohorts import load_cohorts
from jepa_fm.evals.linear_probe.probe import ProbeConfig, probe_config, run_probe_task
from jepa_fm.evals.tasks import TaskSpec
from jepa_fm.evals.tuning import write_search_meta

REPO = Path(__file__).parents[4]


def _probe_and_report(
    tasks: Sequence[TaskSpec],
    cache_dir: Path,
    split_dir: Path,
    ckpt: Path,
    probe: ProbeConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from jepa_fm.evals.report import local_models_dir, report_dir, report_task, write_results

    out_dir = report_dir(cache_dir)
    models_dir = local_models_dir(cache_dir)
    frames: list[pd.DataFrame] = []
    winners: list[pd.DataFrame] = []
    for task in tasks:
        try:
            cohorts = load_cohorts(task, cache_dir, ckpt, split_dir=split_dir)
        except RuntimeError as exc:
            raise ValueError(
                f"no cached features for {task.name}; run jepa-eval first"
            ) from exc
        result = run_probe_task(task, cohorts, probe, models_dir=models_dir)
        if result.search is not None:
            write_search_meta(split_dir, task.name, result.search, result.search["split"])
        frame, winner = report_task(
            result,
            task.name,
            out_dir,
            probe.max_survival_days,
            km_split=probe.km_split,
        )
        frames.append(frame.assign(ckpt=str(ckpt)))
        winners.append(winner)
    results = pd.concat(frames, ignore_index=True)
    best = pd.concat(winners, ignore_index=True)
    write_results(results, out_dir, "probe_results")
    write_results(best, out_dir, "best")
    return results, best


@hydra.main(version_base=None, config_path=str(REPO / "config" / "evals"), config_name="eval")
def main(cfg: DictConfig) -> None:
    from jepa_fm.evals.report import eval_run, log_results, report_dir
    from jepa_fm.evals.runner import _cache_dir, _resolved, evals_config, load_evals_tasks

    load_dotenv(REPO / ".env")
    evals = evals_config(cfg)
    probe = probe_config(evals)
    if probe is None:
        raise ValueError("the config declares no linear_probe block to run")
    tasks = load_evals_tasks(evals)
    if not tasks:
        raise ValueError(f"no task file in {evals.config_dir}")

    ckpt = Path(cfg.ckpt).expanduser().resolve()
    if not ckpt.is_file():
        raise ValueError(f"ckpt must be a checkpoint file, got {ckpt}")
    cache_dir = _cache_dir(evals)
    split_dir = (
        _resolved(evals.split_dir) if evals.split_dir else report_dir(cache_dir) / "splits"
    )
    results, best = _probe_and_report(tasks, cache_dir, split_dir, ckpt, probe)
    print(best.to_string(index=False))
    with eval_run(evals.mlflow_experiment, f"probe-{ckpt.stem}"):
        log_results(results, report_dir(cache_dir))


if __name__ == "__main__":
    main()
