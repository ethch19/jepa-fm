import itertools
import math
import os
import subprocess
from datetime import datetime
from pathlib import Path

import hydra
import mlflow
import torch
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from jepa_fm.data.datasets import PretrainDataset
from jepa_fm.data.samplers import PairPatchSampler
from jepa_fm.data.utils import PairOrder, SplitType
from jepa_fm.models.utils import global_average_pooling
from jepa_fm.probe import EmbeddingMetric
from jepa_fm.probe.extract import extract_embeddings, group_rows
from jepa_fm.utils import MetricLog, log_metric_figures, system_metrics

AMP_DTYPE = torch.bfloat16


def _loader_kwargs(cfg: DictConfig, with_batch_size: bool = True) -> dict:
    kwargs = dict(
        num_workers=cfg.trainer.num_workers,
        pin_memory=cfg.loader.pin_memory,
    )
    if with_batch_size:  # mutually exclusive with batch_sampler, which sizes batches
        kwargs["batch_size"] = cfg.trainer.lesions_per_batch
    if cfg.trainer.num_workers > 0:
        kwargs |= dict(
            persistent_workers=cfg.loader.persistent_workers,
            prefetch_factor=cfg.loader.prefetch_factor,
        )
    return kwargs


def build_train_loader(cfg: DictConfig) -> DataLoader:
    """A batch is (B, V, D, H, W): B lesions, V random views of each."""
    pairs = cfg.data.get("pairs")
    paired = bool(pairs and pairs.path)  # pair mode for PretrainDataset
    dataset = PretrainDataset(
        SplitType.TRAIN,
        cfg.data.meta_path,
        cfg.data.crop_size,
        views=cfg.data.views,
        voxel_format=cfg.data.voxel_format,
        **({"pairs": pairs.mode, "order": PairOrder(pairs.order)} if paired else {}),
    )
    if not paired:
        return DataLoader(dataset, shuffle=True, drop_last=True, **_loader_kwargs(cfg))
    return DataLoader(
        dataset,
        batch_sampler=PairPatchSampler(
            len(dataset), cfg.trainer.lesions_per_batch, seed=cfg.seed
        ),
        **_loader_kwargs(cfg, with_batch_size=False),
    )


def build_probe_loader(cfg: DictConfig) -> DataLoader:
    dataset = PretrainDataset(
        SplitType.TRAIN,
        cfg.data.meta_path,
        cfg.data.crop_size,
        views=1,
        inference=True,
        voxel_format=cfg.data.voxel_format,
    )
    size = len(dataset)
    if cfg.probe.samples is not None:
        size = min(cfg.probe.samples, size)
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(cfg.seed)
    )[:size].tolist()
    return DataLoader(
        Subset(dataset, indices),
        shuffle=False,
        drop_last=False,
        **_loader_kwargs(cfg) | {"persistent_workers": False},
    )


def build_lr_scheduler(
    optimiser: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 1e-3,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup, then cosine decay from lr to min_lr_ratio * lr.

    Stepped once per optimiser step, in main.
    """

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(optimiser, factor)


def train_step(
    net: torch.nn.Module,
    projector: torch.nn.Module,
    predictor: torch.nn.Module | None,
    optimiser: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    imgs: torch.Tensor,
    features: torch.Tensor,
    amp_dtype: torch.dtype | None = None,
    max_grad_norm: float | None = None,
    term_grad_norms: bool = False,
    indices: tuple[torch.Tensor, torch.Tensor] | None = None,
    step: int | None = None,
) -> dict[str, float]:
    with torch.autocast(
        imgs.device.type, dtype=amp_dtype, enabled=amp_dtype is not None
    ):
        latents = global_average_pooling(net, imgs)

    b, v = latents.shape[:2]
    proj = projector(latents.float().flatten(0, 1)).view(b, v, -1)
    total, parts = loss_fn(
        proj,
        latents=latents,
        features=features,
        predictor=predictor,
        projector=projector,
        indices=indices,
        step=step,
    )

    components = {"encoder": [*net.parameters(), *projector.parameters()]}
    if predictor is not None:
        components["predictor"] = [*predictor.parameters()]
    params = [p for p in itertools.chain(*components.values()) if p.requires_grad]

    optimiser.zero_grad(set_to_none=True)
    term_norms = _term_grad_norms(loss_fn, parts, params) if term_grad_norms else {}
    total.backward()

    component_norms: dict[str, torch.Tensor] = {}
    one_dim_norms: list[torch.Tensor] = []
    for name, group in components.items():
        grads = [p for p in group if p.grad is not None]
        weights = [p for p in grads if p.ndim >= 2]
        component_norms[name] = (
            torch.nn.utils.clip_grad_norm_(
                weights, max_grad_norm, error_if_nonfinite=False
            )
            if max_grad_norm
            else _norm([torch.linalg.vector_norm(p.grad) for p in weights])
        )
        one_dim_norms.append(
            _norm([torch.linalg.vector_norm(p.grad) for p in grads if p.ndim < 2])
        )
    grad_norm = _norm(list(component_norms.values()))
    total_norm = _norm([grad_norm, *one_dim_norms])
    optimiser.step()

    metrics: dict[str, float] = {
        "loss": total.item(),
        "grad_norm": float(grad_norm),
        "grad_norm/all": float(total_norm),
    }
    metrics |= {
        f"grad_norm/{name}": float(value) for name, value in component_norms.items()
    }
    metrics |= {name: value.item() for name, value in parts.items()}
    metrics |= term_norms
    for name, term in loss_fn.terms.items():
        if term.warmup_steps > 0:
            metrics[f"{name}/scale"] = term.scale(step)
        if (n := getattr(term, "n", 0)) > 0:  # metrics for delta-radiomics floor splits
            metrics |= {
                "pairs/scored": float(n),
                "pairs/above_floor": float(getattr(term, "above_floor_fraction")),
            }
    return metrics


def _norm(values: list[torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(torch.stack(values)) if values else torch.zeros(())


def _term_grad_norms(
    loss_fn: torch.nn.Module, parts: dict[str, torch.Tensor], params: list[torch.Tensor]
) -> dict[str, float]:
    """gradnorm respect to each loss term and branch"""
    norms: dict[str, float] = {}
    for name, value in parts.items():
        term = loss_fn.terms[name]
        for branch, contribution in {
            "": value,
            **getattr(term, "branches", {}),
        }.items():
            grads = torch.autograd.grad(
                term.weight * contribution,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            used = [torch.linalg.vector_norm(g) for g in grads if g is not None]
            if used:
                key = f"grad_norm/{name}/{branch}" if branch else f"grad_norm/{name}"
                norms[key] = float(torch.linalg.vector_norm(torch.stack(used)))
    return norms


def flatten_config(tree: dict, prefix: str = "") -> dict[str, str | int | float | bool]:
    """Convert config to flat structure scalars"""
    flat: dict[str, str | int | float | bool] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat |= flatten_config(value, f"{name}.")
        elif isinstance(value, (str, int, float, bool)):
            flat[name] = value
        else:
            flat[name] = str(value)
    return flat


def checkpoint_dir(run_name: str, run_id: str) -> Path:
    root = os.environ.get("CKPT_DIR")
    if not root:
        raise RuntimeError(
            "CKPT_DIR is not set. Point it at the checkpoint disk in .env"
        )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(root).expanduser() / f"{run_name}_{stamp}_{run_id}"


def unwrap(net: torch.nn.Module) -> torch.nn.Module:
    return getattr(net, "_orig_mod", net)


def save_checkpoint(
    path: Path,
    epoch: int,
    net: torch.nn.Module,
    projector: torch.nn.Module,
    predictor: torch.nn.Module | None,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    cfg: DictConfig,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": unwrap(net).state_dict(),
            "projector": projector.state_dict(),
            "predictor": None if predictor is None else predictor.state_dict(),
            "optimiser": optimiser.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        path,
    )
    return path


def load_checkpoint(
    path: Path,
    net: torch.nn.Module,
    projector: torch.nn.Module,
    predictor: torch.nn.Module | None,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    unwrap(net).load_state_dict(ckpt["model"])
    projector.load_state_dict(ckpt["projector"])
    if predictor is not None and ckpt.get("predictor"):
        predictor.load_state_dict(ckpt["predictor"])
    optimiser.load_state_dict(ckpt["optimiser"])
    if "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"]


def prune_checkpoints(saved: list[Path], keep: int) -> None:
    while len(saved) > keep:
        saved.pop(0).unlink(missing_ok=True)


def mirror_mlflow_env() -> None:
    for ours, theirs in (
        ("MLFLOW_USERNAME", "MLFLOW_TRACKING_USERNAME"),
        ("MLFLOW_PASSWORD", "MLFLOW_TRACKING_PASSWORD"),
    ):
        if (value := os.environ.get(ours)) is not None:
            os.environ[theirs] = value


def git_sha() -> str:
    """SHA of the running code"""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def build_model(
    cfg: DictConfig, device: torch.device
) -> tuple[torch.nn.Module, torch.nn.Module]:
    net = instantiate(cfg.model).to(device)
    projector = instantiate(cfg.projector).to(device)
    return net, projector


def build_predictor(
    cfg: DictConfig, features: torch.Tensor | None, device: torch.device
) -> torch.nn.Module | None:
    if cfg.predictor is None:
        return None
    if cfg.predictor.dim != cfg.projector.in_dim:
        raise RuntimeError(
            f"predictor.dim={cfg.predictor.dim} must equal projector.in_dim="
            f"{cfg.projector.in_dim}: the predictor works in encoder space"
        )
    cond_dim = 0 if features is None else features.shape[1]
    if cond_dim == 0:
        raise RuntimeError(
            "no radiomics cache under data.meta_path: the predictor needs a "
            "*_radiomics.parquet (PARQUET_META_KEY in its schema) to build its "
            "conditioning input"
        )
    return instantiate(cfg.predictor, cond_dim=cond_dim).to(device)


def build_optimiser(
    cfg: DictConfig, params: list[torch.nn.Parameter]
) -> torch.optim.Optimizer:
    return instantiate(
        cfg,
        _convert_="all",
        params=[
            {"params": [p for p in params if p.dim() >= 2]},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ],
    )


def run_probe(
    net: torch.nn.Module,
    projector: torch.nn.Module,
    metrics: dict[str, EmbeddingMetric],
    loader: DataLoader,
    cfg: DictConfig,
    device: torch.device,
    epoch: int,
    epoch_log: MetricLog,
) -> None:
    embeddings, labels = extract_embeddings(
        unwrap(net), projector, loader, cfg.probe.spaces, device, AMP_DTYPE
    )
    values: dict[str, float] = {}
    groups = group_rows(labels, cfg.probe.group_by)
    qualify = len(embeddings) * len(groups) > 1

    for space, z in embeddings.items():
        for group, rows in groups.items():
            idx = torch.as_tensor(rows)
            if len(idx) < 4 * z.shape[1]:
                # a rank cannot exceed the row count
                print(
                    f"probe: {space}/{group} has {len(idx)} rows, "
                    f"rankme saturates near {len(idx)}"
                )
            scope = f"probe/{space}/{group}/" if qualify else "probe/"
            for name, metric in metrics.items():
                scalars = metric(z[idx])
                # a module that returns a value named after itself is a flat metric set,
                # anything else is a family of sub-metrics under the module name
                prefix = scope if name in scalars else f"{scope}{name}/"
                values |= {f"{prefix}{key}": value for key, value in scalars.items()}

    epoch_log.log(values, step=epoch)
    epoch_log.flush()


@hydra.main(
    version_base=None,
    config_path=str(Path(__file__).parents[3] / "config"),
    config_name="train",
)
def main(cfg: DictConfig) -> None:
    load_dotenv(Path(__file__).parents[3] / ".env")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available")

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda")
    amp_dtype = AMP_DTYPE

    net, projector = build_model(cfg, device)
    train_loader = build_train_loader(cfg)
    probe_loader = build_probe_loader(cfg)
    predictor = build_predictor(cfg, train_loader.dataset.features, device)
    if cfg.trainer.term_grad_norms and cfg.trainer.get("torch_compile", True):
        # per-term norms walk the graph again with retain_graph=True, which a compiled backward corrupts silently: causes inf grad norm and zeroed updates
        raise ValueError("term_grad_norms requires torch_compile=false")
    net = torch.compile(net) if cfg.trainer.get("torch_compile", True) else net
    loss_fn = instantiate(cfg.loss).to(device)
    for term in loss_fn.terms.values():
        if hasattr(term, "resolve_floor"):
            term.resolve_floor(train_loader.dataset.features)
    params = [*net.parameters(), *projector.parameters()]
    if predictor is not None:
        params += [*predictor.parameters()]
    optimiser = build_optimiser(cfg.optim, params)
    probe_metrics = instantiate(cfg.probe.metrics)
    scheduler = build_lr_scheduler(
        optimiser, total_steps=len(train_loader) * cfg.trainer.epochs, **cfg.scheduler
    )
    mirror_mlflow_env()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "jepa-fm-pretrain"))

    with mlflow.start_run(run_name=cfg.run_name) as run:
        run_ckpt_dir = checkpoint_dir(cfg.run_name, run.info.run_id)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        mlflow.log_params(flatten_config(resolved))
        mlflow.log_param("ckpt_dir", str(run_ckpt_dir))
        mlflow.log_param("git_sha", git_sha())
        mlflow.log_dict(resolved, "config.yaml")

        start_epoch = 0
        if cfg.trainer.resume_from:
            start_epoch = (
                load_checkpoint(
                    Path(cfg.trainer.resume_from).expanduser(),
                    net,
                    projector,
                    predictor,
                    optimiser,
                    scheduler,
                )
                + 1
            )
            mlflow.log_param("resumed_from_epoch", start_epoch - 1)

        step = 0
        n_ckpt = 0
        saved: list[Path] = []
        metrics_log = MetricLog(flush_every=1)
        epoch_log = MetricLog()
        for epoch in range(start_epoch, cfg.trainer.epochs):
            net.train()
            projector.train()
            if predictor is not None:
                predictor.train()
            if isinstance(train_loader.batch_sampler, PairPatchSampler):
                train_loader.batch_sampler.set_epoch(epoch)
            progress = tqdm(
                train_loader, desc=f"epoch {epoch}", unit="batch", leave=False
            )

            for imgs, _, _, features, *lesion_ids in progress:
                indices = None
                if lesion_ids:  # lesion set
                    indices = tuple(
                        index.to(device, non_blocking=True)
                        for index in train_loader.dataset.pairs_of(lesion_ids[0])
                    )
                metrics = train_step(
                    net,
                    projector,
                    predictor,
                    optimiser,
                    loss_fn,
                    imgs.as_subclass(torch.Tensor).to(device, non_blocking=True),
                    features.to(device, non_blocking=True),
                    amp_dtype,
                    cfg.trainer.max_grad_norm,
                    term_grad_norms=cfg.trainer.term_grad_norms
                    and (step + 1) % cfg.trainer.log_every == 0,
                    indices=indices,
                    step=step,
                )
                step += 1
                scheduler.step()
                progress.set_postfix(
                    **{
                        k: f"{v:.4f}"
                        for k, v in metrics.items()
                        if not k.startswith("grad_norm/")
                    }
                )

                if step % cfg.trainer.log_every == 0:
                    batches = len(train_loader)
                    metrics_log.log(
                        {f"train/{name}": value for name, value in metrics.items()}
                        | {
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/epoch": epoch + (step - 1) % batches / batches,
                        }
                        | system_metrics(device),
                        step=step,
                    )

            is_last = epoch == cfg.trainer.epochs - 1
            if is_last or (epoch + 1) % cfg.trainer.ckpt_interval == 0:
                saved.append(
                    save_checkpoint(
                        run_ckpt_dir / f"epoch_{epoch:04d}.pt",
                        epoch,
                        net,
                        projector,
                        predictor,
                        optimiser,
                        scheduler,
                        cfg,
                    )
                )
                prune_checkpoints(saved, cfg.trainer.keep_last)
                if n_ckpt % cfg.probe.every_n_ckpt == 0 or is_last:
                    run_probe(
                        net,
                        projector,
                        probe_metrics,
                        probe_loader,
                        cfg,
                        device,
                        epoch,
                        epoch_log,
                    )
                n_ckpt += 1

        metrics_log.flush()
        epoch_log.flush()
        try:
            log_metric_figures({**metrics_log.history, **epoch_log.history})
        except Exception as exc:
            print(f"metric figures failed: {exc}")


if __name__ == "__main__":
    main()
