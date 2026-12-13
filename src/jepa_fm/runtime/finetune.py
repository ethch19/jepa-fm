from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn
from torch.utils.checkpoint import checkpoint

from jepa_fm.runtime.config import OptimConfig

PREFIXES = ("backbone.", "encoder.")


def load_encoder_state(net: nn.Module, checkpoint: str | Path, prefix: str | None = None) -> None:
    raw = torch.load(Path(checkpoint).expanduser(), map_location="cpu", weights_only=True)
    state: dict = raw.get("state_dict", raw.get("model", raw))
    for p in ((prefix,) if prefix else PREFIXES):
        if any(key.startswith(p) for key in state):
            state = {k[len(p):]: v for k, v in state.items() if k.startswith(p)}
            break
    else:
        if prefix:
            raise ValueError(f"checkpoint {checkpoint} has no keys starting with {prefix!r}")
    net.load_state_dict(state, strict=True)


def _freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def _stage_module(backbone: nn.Module, unfreeze: str | Sequence[str]) -> nn.Module:
    names = [unfreeze] if isinstance(unfreeze, str) else list(unfreeze)
    if not names:
        raise ValueError("unfreeze cannot be empty")
    modules = [backbone.get_submodule(name) for name in names]
    return modules[0] if len(modules) == 1 else nn.Sequential(*modules)


def _apply_stage_unfreeze(
    backbone: nn.Module, unfreeze: str | Sequence[str] | None
) -> tuple[Sequence[nn.Module], frozenset[int]]:
    if unfreeze is None:
        raise ValueError("method 'stage' needs unfreeze=<dotted path of the trainable module>")
    stage = _stage_module(backbone, unfreeze)
    _freeze(backbone)
    for p in stage.parameters():
        p.requires_grad_(True)
    if not any(p.requires_grad for p in stage.parameters()):
        raise ValueError(
            f"unfreeze={unfreeze!r} ({type(stage).__name__}) has no trainable parameters"
        )
    parent = {id(m): p for p in backbone.modules() for m in p.children()}
    keep = {id(stage)}
    node = stage
    while (up := parent.get(id(node))) is not None:
        keep.add(id(up))
        node = up
    frozen = [m for m in backbone.children() if id(m) not in keep]
    return frozen, frozenset(id(p) for p in stage.parameters())


def _finetune_full(
    backbone: nn.Module, unfreeze: str | Sequence[str] | None
) -> tuple[Sequence[nn.Module], frozenset[int]]:
    if unfreeze is not None:
        raise ValueError(f"method 'full' unfreezes everything; drop unfreeze (got {unfreeze!r})")
    for p in backbone.parameters():
        p.requires_grad_(True)
    return [], frozenset(id(p) for p in backbone.parameters())


METHODS: dict[
    str, Callable[[nn.Module, str | Sequence[str] | None], tuple[Sequence[nn.Module], frozenset[int]]]
] = {
    "full": _finetune_full,
    "stage": _apply_stage_unfreeze,
}


def reinit_(module: nn.Module) -> nn.Module:
    for m in module.modules():
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm3d, nn.InstanceNorm3d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
            m.reset_running_stats()
    return module


def _recompute(stage: nn.Module) -> None:
    inner = stage.forward

    def forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        return checkpoint(inner, *args, use_reentrant=False, **kwargs)

    object.__setattr__(stage, "forward", forward)


class FinetuneEncoder(nn.Module):
    stage: nn.Module

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module | None,
        feature_dim: int,
        stage: nn.Module,
        frozen: Sequence[nn.Module],
        pretrained_ids: frozenset[int],
        reinitialised: tuple[nn.Module, ...] = (),
        checkpoint_blocks: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.feature_dim = feature_dim
        object.__setattr__(self, "stage", stage)
        self.frozen_modules = list(frozen)
        self.reinitialised = reinitialised
        fresh_ids = {id(p) for m in reinitialised for p in m.parameters()}
        self.pretrained_ids = frozenset(pretrained_ids - fresh_ids)
        self.checkpoint_blocks = checkpoint_blocks
        if checkpoint_blocks:
            _recompute(stage)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x) if self.head is None else self.head(self.backbone(x))

    def train(self, mode: bool = True) -> "FinetuneEncoder":
        super().train(mode)
        if mode:
            for module in self.modules():
                stochastic = isinstance(module, nn.modules.dropout._DropoutNd) or hasattr(
                    module, "drop_prob"
                )
                if not stochastic and not any(p.requires_grad for p in module.parameters()):
                    module.training = False
        return self

    def stage_params(self) -> list[nn.Parameter]:
        return [p for p in self.stage.parameters() if p.requires_grad]

    def build_optimiser(
        self, optim_cfg: OptimConfig, params: Sequence[nn.Parameter]
    ) -> torch.optim.Optimizer:
        """`stage_params()` at `lr_pretrained`, everything else at `lr`"""
        low = {id(p) for p in self.stage_params()}
        rate = optim_cfg.lr if optim_cfg.lr_pretrained is None else optim_cfg.lr_pretrained
        groups: list[dict[str, Any]] = []
        for in_low in (True, False):
            for decoupled, wd in ((True, optim_cfg.weight_decay), (False, 0.0)):
                sel = [
                    p
                    for p in params
                    if p.requires_grad
                    and (id(p) in low) == in_low
                    and (p.dim() >= 2) == decoupled
                ]
                if sel:
                    groups.append(
                        {"params": sel, "lr": rate if in_low else optim_cfg.lr, "weight_decay": wd}
                    )
        flat = cast(
            dict[str, Any],
            OmegaConf.to_container(OmegaConf.structured(optim_cfg), resolve=True),
        )
        flat.pop("lr_pretrained", None)
        return instantiate(flat, _convert_="all", params=groups)


def build_encoder(
    *,
    checkpoint: str,
    backbone: nn.Module,
    method: str = "stage",
    unfreeze: str | Sequence[str] = "layer4.2",
    checkpoint_prefix: str | None = None,
    feature_dim: int | None = None,
    head: str = "none",
    head_activation: str = "none",
    reinit_blocks: int = 0,
    checkpoint_blocks: bool = False,
    **model_block_extras,
) -> FinetuneEncoder:
    if backbone is None:
        raise ValueError(
            "model.backbone is required (the model YAML must define the backbone block)"
        )
    load_encoder_state(backbone, checkpoint, prefix=checkpoint_prefix)
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, got {method}")
    frozen, low_ids = METHODS[method](backbone, unfreeze)
    stage = backbone if method == "full" else _stage_module(backbone, unfreeze)
    reinitialised: tuple[nn.Module, ...] = ()
    if reinit_blocks:
        if method != "stage":
            raise ValueError(f"reinit_blocks={reinit_blocks} needs method='stage' (got {method!r})")
        blocks = list(stage.children()) if isinstance(stage, (nn.Sequential, nn.ModuleList)) else []
        blocks = [m for m in blocks if any(p.numel() for p in m.parameters())] or [stage]
        if not 0 <= reinit_blocks <= len(blocks):
            raise ValueError(f"reinit_blocks must be within [0, {len(blocks)}], got {reinit_blocks}")
        reinitialised = tuple(reinit_(m) for m in blocks[-reinit_blocks:])
    dim = feature_dim if feature_dim is not None else getattr(backbone, "feature_dim", None)
    if dim is None:
        raise ValueError("feature_dim must be set for this backbone")
    if head_activation != "none" and head != "mlp":
        raise ValueError(f"head_activation needs head='mlp', got head={head!r}")
    encoder_head: nn.Module | None
    if head == "none":
        encoder_head = None
    elif head == "linear":
        encoder_head = nn.Linear(dim, dim)
    elif head == "mlp":
        if head_activation == "none":
            act: nn.Module = nn.Identity()
        elif head_activation == "gelu":
            act = nn.GELU()
        else:
            raise ValueError(f"head_activation must be 'none' or 'gelu', got {head_activation}")
        encoder_head = nn.Sequential(nn.Linear(dim, dim), act, nn.Linear(dim, dim))
    else:
        raise ValueError(f"head must be 'none', 'linear' or 'mlp', got {head}")
    encoder = FinetuneEncoder(
        backbone=backbone,
        head=encoder_head,
        feature_dim=dim,
        stage=stage,
        frozen=frozen,
        pretrained_ids=low_ids,
        reinitialised=reinitialised,
        checkpoint_blocks=checkpoint_blocks,
    )
    return encoder
