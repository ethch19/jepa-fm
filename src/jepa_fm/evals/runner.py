from collections.abc import Callable, Mapping, Sequence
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
from jepa_fm.evals.ingest import build_frame
from jepa_fm.evals.tasks import DatasetSpec, Endpoint, TaskSpec, load_tasks
from jepa_fm.runtime.config import EvalsConfig
from jepa_fm.runtime.lejepa import AMP_DTYPE, git_sha, mirror_mlflow_env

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


def evaluate(
    ckpt: Path,
    tasks: Sequence[TaskSpec],
    evals: EvalsConfig,
    extractor_factory: Callable[..., FeatureExtractor] = build_extractor,
) -> tuple[pd.DataFrame, Path]:
    cache_dir = _cache_dir(evals)
    split_dir = _resolved(evals.split_dir) if evals.split_dir else cache_dir / "splits"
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
    )

    net, data_cfg, model_target = load_encoder(ckpt, device)
    extractor = extractor_factory(
        net, device, AMP_DTYPE if amp else None, evals.batch_size, evals.num_workers
    )
    stat = ckpt.stat()
    summary, _ = run_tasks(
        tasks,
        extractor,
        cfg,
        {
            "ckpt": str(ckpt),
            "ckpt_size": stat.st_size,
            "ckpt_mtime_ns": stat.st_mtime_ns,
            "crop_size": data_cfg["crop_size"],
            "voxel_format": data_cfg["voxel_format"],
            "model_target": model_target,
        },
    )
    return summary, split_dir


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
        task_cohorts = build_cohorts(
            task,
            {
                spec.name: (
                    frames[spec.name]
                    if task.endpoint == endpoint_of[spec.name]
                    else task.endpoint.encode(frames[spec.name])
                )
                for spec in task.datasets
            },
            features,
            cfg.split_dir,
        )
        cohorts.extend(task_cohorts)
        for cohort in task_cohorts:
            splits = cast(pd.Series, cohort.frame["split"])
            rows.append(
                {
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


def log_summary(
    experiment: str,
    ckpt: Path,
    summary: pd.DataFrame,
    artifacts: Sequence[Path] = (),
    nested: bool = False,
) -> None:
    if not nested:
        mirror_mlflow_env()
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
        mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"eval-{ckpt.stem}", nested=nested):
        epoch = epoch_of(ckpt)
        mlflow.set_tags({"ckpt": str(ckpt)} | ({} if epoch is None else {"epoch": str(epoch)}))
        mlflow.log_param("n_datasets", len(summary))
        mlflow.log_dict({"datasets": summary.to_dict("records")}, "datasets.json")
        for path in artifacts:
            mlflow.log_artifact(str(path), artifact_path=path.stem)


def split_files(split_dir: Path, tasks: Sequence[TaskSpec]) -> list[Path]:
    return [
        path
        for name in dict.fromkeys(task.name for task in tasks)
        for path in (split_dir / f"{name}.parquet", split_dir / f"{name}.json")
        if path.is_file()
    ]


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


@hydra.main(version_base=None, config_path=str(REPO / "config" / "evals"), config_name="eval")
def main(cfg: DictConfig) -> None:
    load_dotenv(REPO / ".env")
    evals = EvalsConfig(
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
    )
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
        summary, split_dir = evaluate(chosen, tasks, evals)
        print(f"ckpt={chosen.name}")
        print(summary.to_string(index=False))
        log_summary(
            evals.mlflow_experiment,
            chosen,
            summary,
            split_files(split_dir, tasks),
        )


if __name__ == "__main__":
    main()
