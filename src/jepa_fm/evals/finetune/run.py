from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
import warnings
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch import nn

from jepa_fm.evals.cohorts import Cohort, load_cohorts
from jepa_fm.evals.evaluate import score_stage
from jepa_fm.evals.extract import load_encoder
from jepa_fm.evals.finetune.data import build_frame_loader, build_loaders
from jepa_fm.evals.finetune.train import FinetuneConfig, build_model, fit
from jepa_fm.evals.models import SELECTION_METRIC
from jepa_fm.evals.report import (
    checkpoint_dir,
    eval_sets,
    local_models_dir,
    plot_km_sets,
    write_results,
)
from jepa_fm.evals.stats import StatsConfig
from jepa_fm.evals.tasks import DatasetRole, Endpoint, EndpointKind, TaskSpec
from jepa_fm.models.utils import global_average_pooling
from jepa_fm.runtime.config import EvalsConfig


@dataclass(frozen=True)
class FinetuneEvalConfig:
    finetune: FinetuneConfig
    stats: StatsConfig = field(default_factory=StatsConfig)
    cache_dir: Path = Path("outputs/eval")
    batch_size: int = 8
    num_workers: int = 8
    max_survival_days: int = 1095
    km_split: str = "median"
    seed: int = 0
    device: str = "cuda"

SERVED_KEYS = frozenset({"batch_size", "num_workers", "max_survival_days", "km_split"})


def finetune_config(
    evals: EvalsConfig, device: torch.device | str, cache_dir: Path
) -> FinetuneEvalConfig | None:
    if not evals.enabled or evals.finetune is None:
        return None
    settings = dict(evals.finetune)
    loop_keys = {config_field.name for config_field in fields(FinetuneConfig)}
    if unknown := set(settings) - loop_keys - SERVED_KEYS:
        raise ValueError(
            f"evals.finetune has unknown key(s) {sorted(unknown)}; "
            f"use {sorted(loop_keys | SERVED_KEYS)}"
        )
    typed = OmegaConf.merge(
        OmegaConf.structured(FinetuneConfig),
        {key: value for key, value in settings.items() if key in loop_keys},
    )
    return FinetuneEvalConfig(
        finetune=cast(FinetuneConfig, OmegaConf.to_object(typed)),
        stats=StatsConfig(**evals.stats),
        cache_dir=Path(cache_dir),
        batch_size=int(settings.get("batch_size", evals.batch_size)),
        num_workers=int(settings.get("num_workers", evals.num_workers)),
        max_survival_days=int(settings.get("max_survival_days", 1095)),
        km_split=str(settings.get("km_split", "median")),
        device=str(device),
    )


def feature_dim(net: nn.Module, crop_size: Sequence[int], device: torch.device) -> int:
    with torch.no_grad():
        probe = torch.zeros(1, 1, *crop_size, device=device)
        return int(global_average_pooling(net, probe).shape[-1])


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    cohort: Cohort,
    cfg: FinetuneEvalConfig,
    endpoint: Endpoint,
    crop_size: Sequence[int],
    voxel_format: str,
) -> np.ndarray:
    model.eval()
    loader = build_frame_loader(
        cohort.frame,
        endpoint,
        crop_size,
        voxel_format,
        cohort.name,
        cfg.batch_size,
        cfg.num_workers,
    )
    scores = [
        model(imgs.to(cfg.device)).float().cpu() for imgs, _ in loader
    ]
    return torch.cat(scores).numpy()


def run_finetune_task(
    task: TaskSpec,
    ckpt: Path,
    cfg: FinetuneEvalConfig,
    cohorts: Sequence[Cohort] | None = None,
) -> pd.DataFrame:
    """Fine-tune one task on its pooled train rows and score val + external"""
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    ckpt = Path(ckpt)
    cohorts = (
        list(cohorts)
        if cohorts is not None
        else load_cohorts(task, cfg.cache_dir, ckpt)
    )
    kind = EndpointKind(task.endpoint.kind)
    net, data_cfg, _ = load_encoder(ckpt, device)
    crop_size, voxel_format = data_cfg["crop_size"], data_cfg["voxel_format"]

    frame = _pooled_frame(cohorts, task)
    train_loader, val_loader = build_loaders(
        frame,
        task.endpoint,
        crop_size,
        voxel_format,
        task.name,
        cfg.batch_size,
        cfg.num_workers,
        seed=cfg.seed,
    )
    if kind is EndpointKind.SURVIVAL and cfg.batch_size < 64:
        warnings.warn(
            f"finetune: batch_size {cfg.batch_size} < 64 for Cox, risk sets are small",
            stacklevel=2,
        )

    model = build_model(
        net,
        feature_dim(net, crop_size, device),
        kind,
        _n_classes(task, frame),
    )
    history, best = fit(model, train_loader, val_loader, kind, cfg.finetune, device)
    metric = SELECTION_METRIC[kind]
    print(f"{task.name}: best epoch {best['epoch']} {metric}={best['metric']:.3f}")
    models_dir = local_models_dir(cfg.cache_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": best["state"],
            "epoch": best["epoch"],
            "metric": best["metric"],
            "crop_size": list(crop_size),
            "voxel_format": voxel_format,
            "task": task.name,
        },
        models_dir / f"finetune_{task.name}.pt",
    )

    scored = score_stage(
        task,
        cohorts,
        lambda cohort: predict_loader(
            model, cohort, cfg, task.endpoint, crop_size, voxel_format
        ),
        cfg.stats,
        model="finetune",
        stage="val",
        fold=-1,
        selected=True,
        extra={"epoch": best["epoch"]},
    )
    out_dir = checkpoint_dir(cfg.cache_dir, ckpt)
    out_dir.mkdir(parents=True, exist_ok=True)
    for eval_set in eval_sets(scored.rows):
        _plot_history(history, metric, task.name, eval_set, out_dir)
    if kind is EndpointKind.SURVIVAL:
        plot_km_sets(
            task.name,
            scored.predictions,
            out_dir,
            cfg.finetune.max_survival_days,
            km_split=cfg.km_split,
        )
    write_results(scored.rows, out_dir, f"finetune_{task.name}")
    return scored.rows


def _pooled_frame(cohorts: Sequence[Cohort], task: TaskSpec) -> pd.DataFrame:
    frames = [cohort.frame for cohort in cohorts if cohort.role is DatasetRole.POOLED]
    if not frames:
        raise ValueError(f"{task.name}: no pooled cohort to fine-tune on")
    return pd.concat(frames, ignore_index=True)


def _n_classes(task: TaskSpec, frame: pd.DataFrame) -> int:
    if EndpointKind(task.endpoint.kind) is not EndpointKind.MULTICLASS:
        return task.endpoint.n_classes
    declared = task.endpoint.n_classes
    if declared:
        return declared
    column = task.endpoint.target_columns[0]
    return int(frame[column].max()) + 1


def _plot_history(
    history: pd.DataFrame, metric: str, task: str, eval_set: str, out_dir: Path
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(history["epoch"], history["train_loss"])
    axes[0].set_title("train loss")
    axes[1].plot(history["epoch"], history["val_metric"])
    axes[1].set_title(f"val {metric}")
    for axes_i in axes:
        axes_i.set_xlabel("epoch")
    figure.suptitle(f"{task}: {eval_set} (fine-tune)")
    figure.tight_layout()
    path = Path(out_dir) / f"metrics_{task}_{eval_set}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    return path
