from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jepa_fm.evals.extract import cache_mismatch, cache_paths, load_features, load_labels
from jepa_fm.evals.splits import resolve_split
from jepa_fm.evals.tasks import DatasetRole, TaskSpec


@dataclass(frozen=True)
class Cohort:
    name: str
    role: DatasetRole
    frame: pd.DataFrame # label/metadata
    features: np.ndarray


def pooled(
    cohorts: Sequence[Cohort], split: str = "train"
) -> tuple[np.ndarray, pd.DataFrame]:
    if split not in {"train", "val"}:
        raise ValueError(f"pooled(split) takes 'train' or 'val', got {split!r}")

    features: list[np.ndarray] = []
    frames: list[pd.DataFrame] = []
    for cohort in cohorts:
        if cohort.role is not DatasetRole.POOLED:
            continue
        mask = (cohort.frame["split"] == split).to_numpy()
        if mask.any():
            features.append(cohort.features[mask])
            frames.append(cohort.frame.loc[mask])
    if not features:
        return np.zeros((0, 0), dtype=np.float32), pd.DataFrame()
    return np.concatenate(features), pd.concat(frames, ignore_index=True)


def load_cohorts(
    task: TaskSpec,
    cache_dir: Path,
    ckpt: Path,
    expected: Mapping[str, object] | None = None,
    split_dir: Path | None = None,
) -> list[Cohort]:
    features: dict[str, np.ndarray] = {}
    frames: dict[str, pd.DataFrame] = {}
    for spec in task.datasets:
        npz, labels_path, sidecar_path = cache_paths(
            Path(cache_dir), Path(ckpt), spec.name
        )
        if (reason := cache_mismatch(npz, sidecar_path, expected or {})) is not None:
            raise RuntimeError(f"{task.name}: no usable cache for {spec.name}: {reason}")
        features[spec.name] = load_features(npz)[0]
        frames[spec.name] = load_labels(labels_path)
    return build_cohorts(
        task, frames, features, split_dir or Path(cache_dir).parent / "eval" / "splits"
    )


def build_cohorts(
    task: TaskSpec,
    frames: Mapping[str, pd.DataFrame],
    features: Mapping[str, np.ndarray],
    split_dir: Path,
) -> list[Cohort]:
    assigned = resolve_split(task, frames, split_dir)
    cohorts: list[Cohort] = []
    for spec in task.datasets:
        frame = frames[spec.name].assign(
            split=assigned.loc[assigned["dataset"] == spec.name, "split"].to_numpy()
        )
        if len(frame) != len(features[spec.name]):
            raise RuntimeError(
                f"dataset={spec.name}: {len(frame)} rows carry "
                f"{len(features[spec.name])} feature rows"
            )
        cohorts.append(Cohort(spec.name, spec.role, frame, features[spec.name]))
    return cohorts
