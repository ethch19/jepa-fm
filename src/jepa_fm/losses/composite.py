import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Sequence


class LossTerm(nn.Module, ABC):
    def __init__(self, weight: float = 1.0, warmup_steps: int = 0):
        super().__init__()
        self.weight = float(weight)
        self.warmup_steps = int(warmup_steps)

    def scale(self, step: int | None = None) -> float:
        """Linear ramp to 1.0 over the first `warmup_steps` steps, then flat"""
        if self.warmup_steps <= 0 or step is None:
            return 1.0
        return min(1.0, (step + 1) / self.warmup_steps)

    @abstractmethod
    def forward(self, z: torch.Tensor, **ctx) -> torch.Tensor:
        """z: (B, V, C) latents -> unweighted scalar. ``ctx`` carries the
        encoder-space latents, batch features and modules a term may need."""


class CompositeLoss(nn.Module):
    """Weighted sum of named loss terms, optionally gated per batch kind"""

    def __init__(
        self,
        terms: dict[str, LossTerm],
        kinds: dict[str, Sequence[str]] | None = None,
    ):
        super().__init__()
        self.terms = nn.ModuleDict(terms)
        self.kinds = kinds
        if kinds is not None:
            named = {name for names in kinds.values() for name in names}
            if unknown := named - set(self.terms):
                raise ValueError(f"kinds name unknown terms: {sorted(unknown)}")
            if unused := set(self.terms) - named:
                raise ValueError(f"no kind runs these terms: {sorted(unused)}")

    def forward(
        self, z: torch.Tensor, *, kind: str | None = None, step: int | None = None, **ctx
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``kind`` is the batch's kind (mse/predicted): only the terms it lists run,
        and the ones that did not run are absent from ``parts``."""
        if kind is None:
            active = self.terms
        elif self.kinds is not None and kind in self.kinds:
            active = {name: self.terms[name] for name in self.kinds[kind]}
        else:
            raise ValueError(f"no loss term owns batch kind {kind!r}")
        values = {name: term(z, **ctx) for name, term in active.items()}
        total = z.new_zeros(())
        for name, value in values.items():
            term = self.terms[name]
            total = total + term.scale(step) * term.weight * value
        return total, values
