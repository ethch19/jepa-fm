from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn import functional as F


def cox_partial_nll(
    score: torch.Tensor, event: torch.Tensor, time: torch.Tensor
) -> torch.Tensor:
    """Negative Cox partial log-likelihood with Breslow ties"""
    order = torch.argsort(time, descending=True)
    s, e = score[order], event[order].bool()
    log_risk = torch.logcumsumexp(s, dim=0)
    ll = s[e] - log_risk[e]
    return -ll.mean() if e.any() else score.sum() * 0.0


def bce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy on logits, averaged over the batch, unweighted."""
    return F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))


def ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over class logits, averaged over the batch, unweighted."""
    return F.cross_entropy(logits, labels.long())


TaskLoss = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

LOSSES: dict[str, TaskLoss] = {
    "binary": bce_loss,
    "multiclass": ce_loss,
    "survival": cox_partial_nll,
}


def task_loss(kind: str) -> TaskLoss:
    """The loss for an endpoint kind. ``survival`` takes ``(score, event, time)``."""
    try:
        return LOSSES[str(kind)]
    except KeyError:
        raise ValueError(
            f"unknown endpoint kind {kind!r}; use one of {sorted(LOSSES)}"
        ) from None
