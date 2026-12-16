from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
from typing import cast

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig

from jepa_fm.evals.cohorts import Cohort, build_cohorts
from jepa_fm.evals.extract import (
    FeatureExtractor,
    build_extractor,
    cache_mismatch,
    cache_paths,
    load_encoder,
    load_features,
    write_cache,
)
from jepa_fm.evals.finetune.run import FinetuneEvalConfig, finetune_config, run_finetune_task
from jepa_fm.evals.ingest import build_frame, labelled_rows
from jepa_fm.evals.linear_probe import ProbeConfig, probe_config, run_probe_task
from jepa_fm.evals.tuning import write_search_meta
from jepa_fm.evals.report import (
    checkpoint_dir,
    eval_run,
    log_endpoint,
    log_or_warn,
    log_results,
    local_models_dir,
    report_task,
    splits_dir,
    write_results,
)
from jepa_fm.evals.tasks import DatasetSpec, Endpoint, TaskSpec, load_tasks
from jepa_fm.runtime.config import EvalsConfig
from jepa_fm.runtime.lejepa import AMP_DTYPE, git_sha

REPO = Path(__file__).parents[3]


@dataclass(frozen=True)
class ExtractionConfig:
    cache_dir: Path
    split_dir: Path
    batch_size: int
    num_workers: int
    amp: str | None = None
    device: str = "cpu"
    recompute_cache: bool = False
    mlflow_experiment: str = "jepa-fm-eval"


@dataclass(frozen=True)
class Evaluation:
    summary: pd.DataFrame
    probe: pd.DataFrame
    out_dir: Path


def evaluate(
    ckpt: Path,
    tasks: Sequence[TaskSpec],
    evals: EvalsConfig,
    extractor_factory: Callable[..., FeatureExtractor] = build_extractor,
) -> Evaluation:
    cache_dir = _cache_dir(evals)
    split_dir = _resolved(evals.split_dir) if evals.split_dir else splits_dir(cache_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = "bf16" if device.type == "cuda" else None
    cfg = ExtractionConfig(
        cache_dir=cache_dir,
        split_dir=split_dir,
        batch_size=evals.batch_size,
        num_workers=evals.num_workers,
        amp=amp,
        device=device.type,
        recompute_cache=evals.recompute_cache,
        mlflow_experiment=evals.mlflow_experiment,
    )

    net, data_cfg, model_target = load_encoder(ckpt, device)
    extractor = extractor_factory(
        net, device, AMP_DTYPE if amp else None, evals.batch_size, evals.num_workers
    )
    stat = ckpt.stat()
    frame = run_stages(
        tasks,
        cfg,
        extractor,
        {
            "ckpt": str(ckpt),
            "ckpt_size": stat.st_size,
            "ckpt_mtime_ns": stat.st_mtime_ns,
            "crop_size": data_cfg["crop_size"],
            "voxel_format": data_cfg["voxel_format"],
            "model_target": model_target,
        },
        probe_config(evals),
        finetune_config(evals, device, cache_dir),
    )
    extract = frame["stage"] == "extract"
    return Evaluation(
        summary=frame[extract].reset_index(drop=True),
        probe=frame[~extract].reset_index(drop=True),
        out_dir=checkpoint_dir(cache_dir, ckpt),
    )


def run_tasks(
    tasks: Sequence[TaskSpec],
    extractor: FeatureExtractor,
    cfg: ExtractionConfig,
    expected: Mapping[str, object],
) -> tuple[pd.DataFrame, list[Cohort]]:
    if not tasks:
        raise ValueError("run_tasks got no task")
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    specs: dict[str, DatasetSpec] = {}
    endpoint_of: dict[str, Endpoint] = {}
    for task in tasks:
        for spec in task.datasets:
            specs.setdefault(spec.name, spec)
            endpoint_of.setdefault(spec.name, task.endpoint)
    uncached = {spec.name for task in tasks if not task.cache for spec in task.datasets}

    frames = {name: build_frame(spec, endpoint_of[name]) for name, spec in specs.items()}
    features: dict[str, np.ndarray] = {}
    decisions: dict[str, str] = {}
    for name, spec in specs.items():
        features[name], decisions[name] = _features(
            spec, frames[name], extractor, cfg, expected, name in uncached
        )

    cohorts: list[Cohort] = []
    rows = []
    for task in tasks:
        keep = {
            spec.name: labelled_rows(frames[spec.name], task.endpoint).to_numpy()
            for spec in task.datasets
        }
        task_cohorts = build_cohorts(
            task,
            {
                # one combined label table per dataset: keep the rows this task's
                # endpoint has a label for, and the matching feature rows
                spec.name: task.endpoint.encode(frames[spec.name][keep[spec.name]])
                for spec in task.datasets
            },
            {spec.name: features[spec.name][keep[spec.name]] for spec in task.datasets},
            cfg.split_dir,
        )
        cohorts.extend(task_cohorts)
        for cohort in task_cohorts:
            splits = cast(pd.Series, cohort.frame["split"])
            rows.append(
                {
                    "stage": "extract",
                    "task": task.name,
                    "dataset": cohort.name,
                    "role": str(cohort.role),
                    "n_rows": len(cohort.frame),
                    "n_train": int((splits == "train").sum()),
                    "n_val": int((splits == "val").sum()),
                    "feature_dim": int(cohort.features.shape[1]),
                    "cache": decisions[cohort.name],
                }
            )
    return pd.DataFrame(rows), cohorts


def run_stages(
    tasks: Sequence[TaskSpec],
    cfg: ExtractionConfig,
    extractor: FeatureExtractor,
    expected: Mapping[str, object],
    probe_cfg: ProbeConfig | None = None,
    finetune_cfg: FinetuneEvalConfig | None = None,
) -> pd.DataFrame:
    """Extraction, then the probe, then the fine-tune over the same cohorts."""
    summary, cohorts = run_tasks(tasks, extractor, cfg, expected)
    frames: list[pd.DataFrame] = [summary]
    if probe_cfg is None and finetune_cfg is None:
        return summary

    ckpt = Path(str(expected["ckpt"]))
    out_dir = checkpoint_dir(cfg.cache_dir, ckpt)
    out_dir.mkdir(parents=True, exist_ok=True)
    cursor = 0
    if probe_cfg is not None:
        probe_frames: list[pd.DataFrame] = []
        winners: list[pd.DataFrame] = []
        for task in tasks:
            names = summary.loc[summary["task"] == task.name, "dataset"].tolist()
            task_cohorts = cohorts[cursor : cursor + len(names)]
            cursor += len(names)
            result = run_probe_task(
                task, task_cohorts, probe_cfg,
                models_dir=local_models_dir(cfg.cache_dir),
            )
            search = getattr(result, "search", None)
            if search is not None:
                write_search_meta(cfg.split_dir, task.name, search, search["split"])
            frame, winner = report_task(
                result,
                task.name,
                out_dir,
                probe_cfg.max_survival_days,
                km_split=probe_cfg.km_split,
            )
            rows = frame.assign(ckpt=str(expected["ckpt"]))
            log_or_warn(
                task.name,
                lambda: log_endpoint(task.name, rows, out_dir),
            )
            probe_frames.append(rows)
            winners.append(winner)
        results = pd.concat(probe_frames, ignore_index=True)
        best = pd.concat(winners, ignore_index=True)
        write_results(results, out_dir, "probe_results")
        write_results(best, out_dir, "best")
        print(best.to_string(index=False))
        frames.append(results)

    if finetune_cfg is not None:
        cursor = 0
        fine_frames: list[pd.DataFrame] = []
        for task in tasks:
            names = summary.loc[summary["task"] == task.name, "dataset"].tolist()
            task_cohorts = cohorts[cursor : cursor + len(names)]
            cursor += len(names)
            fine_frames.append(
                run_finetune_task(task, ckpt, finetune_cfg, task_cohorts)
            )
        frames.append(pd.concat(fine_frames, ignore_index=True))

    return pd.concat(frames, ignore_index=True)


def _features(
    spec: DatasetSpec,
    frame: pd.DataFrame,
    extractor: FeatureExtractor,
    cfg: ExtractionConfig,
    expected: Mapping[str, object],
    uncached: bool,
) -> tuple[np.ndarray, str]:
    npz, labels_path, sidecar_path = cache_paths(
        cfg.cache_dir, Path(str(expected["ckpt"])), spec.name
    )
    reason = (
        "recompute_cache"
        if cfg.recompute_cache
        else cache_mismatch(npz, sidecar_path, expected)
    )
    if reason is None:
        features, uuids = load_features(npz)
        if uuids == frame["node_id"].tolist():
            return features, "hit"
        reason = f"the cache holds other rows than {spec.meta_file.name}"

    if uncached:
        print(f"dataset={spec.name}: extracting without a cache ({reason})")
        return _extract(spec, frame, extractor), "disabled"

    print(f"dataset={spec.name}: extracting ({reason})")
    features = _extract(spec, frame, extractor)
    write_cache(
        npz,
        labels_path,
        sidecar_path,
        features,
        frame["node_id"].tolist(),
        frame,
        {
            **expected,
            "dataset": spec.name,
            "role": str(spec.role),
            "feature_dim": int(features.shape[1]),
            "n_rows": len(frame),
            "amp": cfg.amp,
            "git_sha": git_sha(),
            "written_at": datetime.now().isoformat(timespec="seconds"),
        },
    )
    return features, "written"


def _extract(
    spec: DatasetSpec, frame: pd.DataFrame, extractor: FeatureExtractor
) -> np.ndarray:
    features, uuids = extractor(frame, spec.name)
    if uuids != frame["node_id"].tolist():
        raise RuntimeError(
            f"dataset={spec.name}: the extractor returned rows in another order"
        )
    return np.asarray(features)


def select_checkpoints(
    saved: Sequence[Path], checkpoints: int | str
) -> list[Path]:
    if checkpoints == "all":
        return list(saved)
    if isinstance(checkpoints, bool) or not isinstance(checkpoints, int) or checkpoints < 1:
        raise ValueError(
            f"checkpoints must be a positive int or 'all', got {checkpoints!r}"
        )
    return list(saved)[-checkpoints:]


def epoch_of(ckpt: Path) -> int | None:
    match = re.search(r"epoch_(\d+)", ckpt.stem)
    return int(match.group(1)) if match else None


@contextmanager
def checkpoint_run(
    experiment: str, ckpt: Path, tasks: Sequence[str], nested: bool = False
) -> Generator[None]:
    """One run per checkpoint, with each finished endpoint logged into it"""
    epoch = epoch_of(ckpt)
    run_cm = eval_run(
        experiment,
        f"linear_probe/{_run_label(ckpt)}/{ckpt.stem}",
        nested=nested or mlflow.active_run() is not None,
    )
    try:
        run_cm.__enter__()
    except Exception as err:  # noqa: BLE001 - a tracking outage keeps the local results
        print(f"mlflow logging failed for {ckpt.stem}: {err}; local results kept")
        yield
        return
    try:
        try:
            mlflow.set_tags(
                {
                    "ckpt": str(ckpt.expanduser().resolve()),
                    "eval_type": "linear_probe",
                }
                | ({} if epoch is None else {"epoch": str(epoch)})
            )
            mlflow.log_param("tasks", ",".join(tasks))
        except Exception as err:  # noqa: BLE001 - a tracking outage keeps the local results
            print(f"mlflow logging failed for {ckpt.stem}: {err}; local results kept")
        yield
    except BaseException as err:
        try:
            run_cm.__exit__(type(err), err, err.__traceback__)
        except Exception:  # noqa: BLE001 - keep the evaluation error
            pass
        raise
    else:
        try:
            run_cm.__exit__(None, None, None)
        except Exception as err:  # noqa: BLE001 - a tracking outage keeps the local results
            print(f"mlflow logging failed for {ckpt.stem}: {err}; local results kept")


def _run_label(ckpt: Path) -> str:
    """<name>_<date> of the training run directory, without time and uuid"""
    parts = ckpt.parent.name.split("_")
    if len(parts) >= 3 and re.fullmatch(r"\d{8}-\d{6}", parts[-2]):
        return f"{'_'.join(parts[:-2])}_{parts[-2].split('-')[0]}"
    return ckpt.parent.name


def _without_nan(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Drop the keys whose value is NaN, i.e. the other endpoints' columns"""
    return [
        {
            key: value
            for key, value in record.items()
            if not (isinstance(value, (float, np.floating)) and np.isnan(value))
        }
        for record in records
    ]


def log_summary(
    ckpt: Path,
    summary: pd.DataFrame,
) -> None:
    """The extraction stage's own record, into the run the caller opened."""
    epoch = epoch_of(ckpt)
    mlflow.set_tags(
        {"ckpt": str(ckpt.expanduser().resolve())}
        | ({} if epoch is None else {"epoch": str(epoch)})
    )
    mlflow.log_param("n_datasets", len(summary))
    records = _without_nan(summary.to_dict("records"))
    mlflow.log_dict({"datasets": records}, "datasets.json")


def log_checkpoint(
    experiment: str, ckpt: Path, result: Evaluation, nested: bool = False
) -> None:
    """Fold the checkpoint summary into its active run, opening one if needed."""
    if mlflow.active_run() is not None:
        _log_checkpoint(ckpt, result)
        return
    frames = [frame for frame in (result.probe, result.summary) if "task" in frame]
    tasks = list(dict.fromkeys(str(task) for frame in frames for task in frame["task"]))
    with checkpoint_run(experiment, ckpt, tasks, nested=nested):
        _log_checkpoint(ckpt, result)


def _log_checkpoint(ckpt: Path, result: Evaluation) -> None:
    log_summary(ckpt, result.summary)
    if not result.probe.empty:
        log_results(result.probe)


def load_evals_tasks(evals: EvalsConfig) -> list[TaskSpec]:
    config_dir = _resolved(evals.config_dir)
    names = evals.tasks or sorted(path.stem for path in config_dir.glob("*.yaml"))
    return load_tasks(config_dir, names) if names else []


def _resolved(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else REPO / path


def _cache_dir(evals: EvalsConfig) -> Path:
    if evals.cache_dir:
        return _resolved(evals.cache_dir)
    root = os.environ.get("CKPT_DIR")
    if not root:
        raise RuntimeError(
            "CKPT_DIR is not set and evals.cache_dir is null; set one of them (.env is read from the repo root)"
        )
    return Path(root).expanduser() / "embeddings"


def evals_config(cfg: DictConfig) -> EvalsConfig:
    block = cfg.get("linear_probe")
    return EvalsConfig(
        enabled=True,
        config_dir=cfg.config_dir,
        tasks=list(cfg.tasks),
        checkpoints=cfg.checkpoints,
        cache_dir=cfg.cache_dir,
        split_dir=cfg.split_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        recompute_cache=cfg.recompute_cache,
        mlflow_experiment=cfg.mlflow_experiment,
        stats=dict(cfg.stats),
        linear_probe=dict(block) if block is not None else None,
    )


@hydra.main(version_base=None, config_path=str(REPO / "config" / "evals"), config_name="eval")
def main(cfg: DictConfig) -> None:
    load_dotenv(REPO / ".env")
    evals = evals_config(cfg)
    tasks = load_evals_tasks(evals)
    if not tasks:
        raise ValueError(f"no task file in {_resolved(evals.config_dir)}")

    ckpt = Path(cfg.ckpt).expanduser().resolve()
    saved = sorted(ckpt.glob("epoch_*.pt")) if ckpt.is_dir() else [ckpt]
    if not saved:
        raise ValueError(f"ckpt directory holds no epoch_*.pt: {ckpt}")
    if not all(path.is_file() for path in saved):
        raise ValueError(
            f"ckpt must be a checkpoint file or run directory, got {cfg.ckpt!r}"
        )

    for chosen in select_checkpoints(saved, evals.checkpoints):
        with checkpoint_run(
            evals.mlflow_experiment, chosen, [task.name for task in tasks]
        ):
            result = evaluate(chosen, tasks, evals)
            print(f"ckpt={chosen.name}")
            print(result.summary.to_string(index=False))
            log_or_warn(
                chosen.stem,
                lambda: log_checkpoint(evals.mlflow_experiment, chosen, result),
            )


if __name__ == "__main__":
    main()
