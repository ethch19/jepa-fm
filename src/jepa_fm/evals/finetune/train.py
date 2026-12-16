from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_fm.evals.finetune.losses import bce_loss, ce_loss, cox_partial_nll
from jepa_fm.evals.models import SELECTION_METRIC, score_metrics
from jepa_fm.evals.targets import Target
from jepa_fm.evals.tasks import EndpointKind
from jepa_fm.models.utils import global_average_pooling


@dataclass(frozen=True)
class FinetuneConfig:
    epochs: int = 50
    warmup_epochs: int = 5
    head_lr: float = 1e-3
    backbone_lr: float = 1e-5
    weight_decay: float = 0.05
    early_stopping: int = 10
    max_gradnorm: float | None = 1.0


class LinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout(x))


class DownstreamModel(nn.Module):
    def __init__(self, net: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.net = net
        self.head = head

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.head(global_average_pooling(self.net, imgs)[:, 0])


def build_model(
    net: nn.Module,
    feature_dim: int,
    target_kind: str,
    n_classes: int,
    dropout: float = 0.0,
) -> DownstreamModel:
    kind = EndpointKind(target_kind)
    out_dim = int(n_classes) if kind is EndpointKind.MULTICLASS else 1
    return DownstreamModel(net, LinearHead(int(feature_dim), out_dim, dropout))


def _batch_loss(
    model: DownstreamModel, imgs: torch.Tensor, target: torch.Tensor, kind: EndpointKind
) -> torch.Tensor:
    logits = model(imgs)
    if kind is EndpointKind.SURVIVAL:
        return cox_partial_nll(logits.squeeze(1), target[:, 0].float(), target[:, 1])
    if kind is EndpointKind.MULTICLASS:
        return ce_loss(logits, target)
    return bce_loss(logits.squeeze(1), target.float())


@torch.no_grad()
def _val_metric(
    model: DownstreamModel, loader: DataLoader, kind: EndpointKind, device: torch.device
) -> float:
    model.eval()
    scores: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for imgs, target in loader:
        scores.append(model(imgs.to(device)).float().cpu())
        targets.append(torch.as_tensor(target).cpu())
    if not scores:
        return float("nan")
    score = torch.cat(scores).numpy()
    target = torch.cat(targets)
    if kind is EndpointKind.SURVIVAL:
        target = Target(
            kind,
            event=target[:, 0].numpy().astype(np.int64),
            time=target[:, 1].numpy().astype(np.float64),
        )
        score = score.ravel()
    else:
        target = Target(kind, y=target.long().numpy())
        score = score if kind is EndpointKind.MULTICLASS else score.ravel()
    return float(score_metrics(target, score)[SELECTION_METRIC[kind]])


def _schedule(epoch: int, epochs: int) -> float:
    return 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))


def _optimizer(
    model: DownstreamModel, phase_head: bool, backbone_lr: float, head_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    groups = [
        {"params": model.head.parameters(), "lr": head_lr},
    ]
    if not phase_head:
        groups.insert(0, {"params": model.net.parameters(), "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def load_finetune_checkpoint(
    path: str | Path,
    net: nn.Module,
    feature_dim: int,
    target_kind: str,
    n_classes: int,
    device: torch.device,
) -> DownstreamModel:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_model(net, feature_dim, target_kind, n_classes)
    model.load_state_dict(payload["state"])
    model.to(device)
    model.eval()
    return model


def fit(
    model: DownstreamModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    target_kind: str,
    cfg: FinetuneConfig,
    device: torch.device,
) -> tuple[pd.DataFrame, dict]:
    """
    Phase 1: trains the head only with the backbone frozen
    Phase 2: unfreezes the backbone and train on lower LR
    """
    kind = EndpointKind(target_kind)
    model.to(device)
    model.train()
    history: list[dict[str, object]] = []
    best: dict = {
        "epoch": 0,
        "metric": float("nan"),
        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }

    for epoch in range(cfg.epochs):
        phase_head = epoch < cfg.warmup_epochs
        scale = _schedule(epoch, cfg.epochs)
        head_lr, backbone_lr = cfg.head_lr * scale, cfg.backbone_lr * scale

        for param in model.net.parameters():
            param.requires_grad_(not phase_head)
        if phase_head:
            model.net.eval()
        else:
            model.net.train()
        model.head.train()
        optimizer = _optimizer(model, phase_head, backbone_lr, head_lr, cfg.weight_decay)

        total, rows = 0.0, 0
        for imgs, target in train_loader:
            batch = len(imgs)
            optimizer.zero_grad(set_to_none=True)
            loss = _batch_loss(model, imgs.to(device), target.to(device), kind)
            loss.backward()
            if cfg.max_gradnorm is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], cfg.max_gradnorm
                )
            optimizer.step()
            total += loss.detach().item() * batch
            rows += batch

        metric = _val_metric(model, val_loader, kind, device)
        history.append(
            {
                "epoch": epoch,
                "phase": "head" if phase_head else "full",
                "lr_backbone": 0.0 if phase_head else backbone_lr,
                "lr_head": head_lr,
                "train_loss": total / max(1, rows),
                "val_metric": metric,
            }
        )
        if metric == metric and (
            best["metric"] != best["metric"] or metric > best["metric"]
        ):
            best = {
                "epoch": epoch,
                "metric": metric,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        if epoch - int(best["epoch"]) >= cfg.early_stopping:
            break

    model.load_state_dict(best["state"])
    return pd.DataFrame(history), best
