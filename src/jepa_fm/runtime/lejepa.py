import itertools
import math
import os
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import cast, Any

import hydra
import mlflow
import torch
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from jepa_fm.data.datasets import PretrainDataset
from jepa_fm.data.samplers import PreBatchSampler
from jepa_fm.data.utils import check_batches_match_config, read_batch_meta
from jepa_fm.models.utils import global_average_pooling
from jepa_fm.models import ConvNeXt, Projector, ConditionedPredictor
from jepa_fm.probe import EmbeddingMetric
from jepa_fm.probe.extract import extract_embeddings, group_rows
from jepa_fm.utils import MetricLog, log_metric_figures, mean_metrics, system_metrics
from jepa_fm.losses import CompositeLoss, LossTerm
import jepa_fm.runtime.config as rt_config

AMP_DTYPE = torch.bfloat16

def build_train_loader(data_config: rt_config.DataConfig, trainer_config: rt_config.TrainerConfig, loader_config: rt_config.LoaderConfig, seed: int) -> tuple[DataLoader, PretrainDataset]:
    """A batch is (B, V, D, H, W): B lesions, V random views of each."""
    batches = data_config.batches
    dataset = PretrainDataset(
        data_config.lesions,
        data_config.features,
        tuple(data_config.crop_size),
        views=data_config.views,
        voxel_format=data_config.voxel_format,
        batch_path=batches,
    )
    if batches is None:
        if trainer_config.num_workers > 0:
            loader = DataLoader(
                dataset,
                batch_size=trainer_config.lesions_per_batch,
                shuffle=True,
                drop_last=True,
                num_workers=trainer_config.num_workers,
                pin_memory=loader_config.pin_memory,
                persistent_workers=loader_config.persistent_workers,
                prefetch_factor=loader_config.prefetch_factor,
            )
        else:
            loader = DataLoader(
                dataset,
                batch_size=trainer_config.lesions_per_batch,
                shuffle=True,
                drop_last=True,
                num_workers=0,
                pin_memory=loader_config.pin_memory,
            )
    else:
        check_batches_match_config(
            read_batch_meta(batches),
            trainer_config.lesions_per_batch,
            data_config.views,
        )
        assert dataset.batches is not None
        sampler = PreBatchSampler(dataset.batches, dataset.kinds, seed=seed)
        if trainer_config.num_workers > 0:
            loader = DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=trainer_config.num_workers,
                pin_memory=loader_config.pin_memory,
                persistent_workers=loader_config.persistent_workers,
                prefetch_factor=loader_config.prefetch_factor,
            )
        else:
            loader = DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=0,
                pin_memory=loader_config.pin_memory,
            )
    return loader, dataset


def build_probe_loader(data_config: rt_config.DataConfig, probe_config: rt_config.ProbeConfig, trainer_config: rt_config.TrainerConfig, loader_config: rt_config.LoaderConfig, seed: int) -> DataLoader:
    dataset = PretrainDataset(
        data_config.lesions,
        data_config.features,
        tuple(data_config.crop_size),
        views=1,
        inference=True,
        voxel_format=data_config.voxel_format,
    )
    size = len(dataset)
    if probe_config.samples is not None:
        size = min(probe_config.samples, size)
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed)
    )[:size].tolist()
    subset = Subset(dataset, indices)
    if trainer_config.num_workers > 0:
        return DataLoader(
            subset,
            batch_size=trainer_config.lesions_per_batch,
            shuffle=False,
            drop_last=False,
            num_workers=trainer_config.num_workers,
            pin_memory=loader_config.pin_memory,
            persistent_workers=False,
            prefetch_factor=loader_config.prefetch_factor,
        )
    return DataLoader(
        subset,
        batch_size=trainer_config.lesions_per_batch,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=loader_config.pin_memory,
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


def check_batch_kinds(
    loss_fn: CompositeLoss, dataset: PretrainDataset, batches: str | None
) -> None:
    if loss_fn.kinds is None:
        return
    if dataset.kinds is None:
        where = (
            "no batch file is configured (data.batches is unset)"
            if batches is None
            else f"{batches} has no 'kind' column"
        )
        raise ValueError(f"the loss gates terms by kind but {where}")
    unknown = sorted(set(dataset.kinds) - set(loss_fn.kinds))
    if unknown:
        raise ValueError(
            f"{batches} carries batch kinds the loss does not gate: {unknown}; "
            f"kinds it knows: {sorted(loss_fn.kinds)}"
        )
    unused = sorted(set(loss_fn.kinds) - set(dataset.kinds))
    if unused:
        raise ValueError(f"{batches} has no {unused} batches but the loss gates on them")


def train_step(
    net: torch.nn.Module,
    projector: torch.nn.Module,
    pred_projector: torch.nn.Module,
    predictor: torch.nn.Module | None,
    optimiser: torch.optim.Optimizer,
    loss_fn: CompositeLoss,
    imgs: torch.Tensor,
    features: torch.Tensor,
    amp_dtype: torch.dtype | None = None,
    max_grad_norm: float | None = None,
    term_grad_norms: bool = False,
    step: int | None = None,
    kind: str | None = None,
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
        pred_projector=pred_projector,
        kind=kind,
        step=step,
    )

    components = {
        "encoder": [
            *net.parameters(),
            *projector.parameters(),
            *pred_projector.parameters(),
        ]
    }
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
        if not grads:  # kind-gated step: this branch was unused, log nothing for it
            continue
        # weights = [p for p in grads if p.ndim >= 2]
        component_norms[name] = (
            torch.nn.utils.clip_grad_norm_(
                grads, max_grad_norm, error_if_nonfinite=False
            ) # clip on all dimensions
            if max_grad_norm
            else _norm([torch.linalg.vector_norm(p.grad) for p in grads])
        )
        # one_dim_norms.append(
        #     _norm([torch.linalg.vector_norm(p.grad) for p in grads if p.ndim < 2])
        # )
    grad_norm = _norm(list(component_norms.values()))
    # total_norm = _norm([grad_norm, *one_dim_norms])
    optimiser.step()

    metrics: dict[str, float] = {
        "loss": total.item(),
        "grad_norm": float(grad_norm),
        # "grad_norm/all": float(total_norm),
    }
    metrics |= {
        f"grad_norm/{name}": float(value) for name, value in component_norms.items()
    }
    metrics |= {name: value.item() for name, value in parts.items()}
    metrics |= term_norms
    for name, term in loss_fn.terms.items():
        loss_term = cast(LossTerm, term)
        if loss_term.warmup_steps > 0:
            metrics[f"{name}/scale"] = loss_term.scale(step)
    return metrics


def _norm(values: list[torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(torch.stack(values)) if values else torch.zeros(())


def _term_grad_norms(
    loss_fn: CompositeLoss,
    parts: dict[str, torch.Tensor],
    params: Sequence[torch.Tensor],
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
    pred_projector: torch.nn.Module,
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
            "pred_projector": pred_projector.state_dict(),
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
    pred_projector: torch.nn.Module,
    predictor: torch.nn.Module | None,
    optimiser: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    unwrap(net).load_state_dict(ckpt["model"])
    projector.load_state_dict(ckpt["projector"])
    pred_projector.load_state_dict(ckpt["pred_projector"])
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
    model_cfg: rt_config.ModelConfig, proj_cfg: rt_config.ProjectorConfig, device: torch.device
) -> tuple[ConvNeXt, Projector, Projector]:
    net = cast(ConvNeXt, instantiate(model_cfg).to(device))
    projector = cast(Projector, instantiate(proj_cfg).to(device))
    # pair terms see cat([predicted, target])
    pred_projector = cast(
        Projector, instantiate(proj_cfg, in_dim=proj_cfg.out_dim).to(device)
    )
    return net, projector, pred_projector


def build_predictor(
    pred_cfg: rt_config.PredictorConfig | None, proj_cfg: rt_config.ProjectorConfig, features: torch.Tensor | None, device: torch.device
) -> ConditionedPredictor | None:
    if pred_cfg is None:
        return None
    if pred_cfg.dim != proj_cfg.out_dim:
        raise RuntimeError(
            f"predictor.dim={pred_cfg.dim} must equal projector.in_dim="
            f"{proj_cfg.in_dim}: the predictor works in encoder space"
        )
    cond_dim = 0 if features is None else features.shape[1]
    if cond_dim == 0:
        raise RuntimeError(
            "no feature cache under data.features: the predictor needs a "
            "*_radiomics.parquet (PARQUET_META_KEY in its schema) to build its "
            "conditioning input"
        )
    return cast(ConditionedPredictor, instantiate(pred_cfg, cond_dim=cond_dim).to(device))


def build_optimiser(
    optim_cfg: rt_config.OptimConfig,
    params: list[torch.nn.Parameter],
    net: torch.nn.Module | None = None,
) -> torch.optim.Optimizer:
    if (hook := getattr(net, "build_optimiser", None)) is not None:
        return cast(torch.optim.Optimizer, hook(optim_cfg, params))
    flat = cast(dict[str, Any], OmegaConf.to_container(OmegaConf.structured(optim_cfg), resolve=True))
    args = {k: v for k, v in flat.items() if v is not None}
    return instantiate(
        args,
        _convert_="all",
        params=[
            {"params": [p for p in params if p.dim() >= 2]},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ],
    )


def run_probe(
    net: ConvNeXt,
    projector: Projector,
    pred_projector: Projector,
    predictor: ConditionedPredictor | None,
    metrics: dict[str, EmbeddingMetric],
    loader: DataLoader,
    cfg: DictConfig,
    device: torch.device,
    epoch: int,
    epoch_log: MetricLog,
) -> None:
    embeddings, labels = extract_embeddings(
        unwrap(net), projector, pred_projector, predictor, loader, cfg.probe.spaces, device, AMP_DTYPE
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

    typed_cfg = cast(rt_config.LeJepaConfig, OmegaConf.merge(OmegaConf.structured(rt_config.LeJepaConfig), cfg))

    torch.manual_seed(typed_cfg.seed)
    device = torch.device("cuda")
    amp_dtype = AMP_DTYPE

    net, projector, pred_projector = build_model(
        model_cfg=typed_cfg.model,
        proj_cfg=typed_cfg.projector,
        device=device
    )
    train_loader, train_dataset = build_train_loader(
        data_config=typed_cfg.data,
        trainer_config=typed_cfg.trainer,
        loader_config=typed_cfg.loader,
        seed=typed_cfg.seed
    )
    dataset_features = train_dataset.features # conditioning features, rdmx
    predictor_features = (None if dataset_features is None else torch.as_tensor(dataset_features, dtype=torch.float32))
    probe_loader = build_probe_loader(
        data_config=typed_cfg.data,
        probe_config=typed_cfg.probe,
        trainer_config=typed_cfg.trainer,
        loader_config=typed_cfg.loader,
        seed=typed_cfg.seed
    )
    predictor = build_predictor(
        pred_cfg=typed_cfg.predictor,
        proj_cfg=typed_cfg.projector,
        features=predictor_features,
        device=device
    )
    if typed_cfg.trainer.term_grad_norms and typed_cfg.trainer.torch_compile:
        # per-term norms walk the graph again with retain_graph=True, which a compiled backward corrupts silently: causes inf grad norm and zeroed updates
        raise ValueError("term_grad_norms requires torch_compile=false")
    net = (cast(ConvNeXt, torch.compile(net)) if typed_cfg.trainer.torch_compile else net)
    loss_fn: CompositeLoss = instantiate(typed_cfg.loss).to(device)
    check_batch_kinds(loss_fn, train_dataset, typed_cfg.data.batches)
    params = [*net.parameters(), *projector.parameters(), *pred_projector.parameters()]
    if predictor is not None:
        params += [*predictor.parameters()]
    optimiser = build_optimiser(typed_cfg.optim, params, net=unwrap(net))
    probe_metrics = instantiate(typed_cfg.probe.metrics)
    scheduler = build_lr_scheduler(
        optimiser,
        total_steps=len(train_loader) * typed_cfg.trainer.epochs,
        warmup_steps=typed_cfg.scheduler.warmup_steps,
        min_lr_ratio=typed_cfg.scheduler.min_lr_ratio
    )
    mirror_mlflow_env()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment(
        typed_cfg.experiment
        or os.environ.get("MLFLOW_EXPERIMENT_NAME", "jepa-fm-pretrain")
    )

    with mlflow.start_run(run_name=typed_cfg.run_name) as run:
        run_ckpt_dir = checkpoint_dir(typed_cfg.run_name, run.info.run_id)
        resolved_container = OmegaConf.to_container(typed_cfg, resolve=True)
        if not isinstance(resolved_container, dict):
            raise TypeError("Resolved config must be a dictionary")
        resolved = cast(dict[str, Any], resolved_container)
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
                    pred_projector,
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
        epoch_log = MetricLog(flush_every=1)
        if device.type == "cuda":
            # the peaks then cover the training loop alone: building the encoder loads a
            # second copy of the checkpoint, which would otherwise set the high-water mark
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(start_epoch, cfg.trainer.epochs):
            epoch_samples: list[dict[str, float]] = []
            freeze = typed_cfg.trainer.freeze_encoder_epochs
            enc = getattr(unwrap(net), "module", unwrap(net))
            stage = getattr(enc, "stage", None)
            if freeze and stage is not None:
                for param in stage.parameters():
                    param.requires_grad_(epoch >= freeze)
            net.train()
            projector.train()
            pred_projector.train()
            if predictor is not None:
                predictor.train()
            sampler = train_loader.batch_sampler
            if isinstance(sampler, PreBatchSampler):
                sampler.set_epoch(epoch)
            progress = tqdm(
                train_loader, desc=f"epoch {epoch}", unit="batch", leave=False
            )

            for i, (imgs, _, _, features) in enumerate(progress):
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                metrics = train_step(
                    net,
                    projector,
                    pred_projector,
                    predictor,
                    optimiser,
                    loss_fn,
                    imgs.as_subclass(torch.Tensor).to(device, non_blocking=True),
                    features.to(device, non_blocking=True),
                    amp_dtype,
                    cfg.trainer.max_grad_norm,
                    # set_epoch permutes the batch order, so the loop index is not a row
                    kind=sampler.kind_at(i)
                    if isinstance(sampler, PreBatchSampler)
                    else None,
                    term_grad_norms=cfg.trainer.term_grad_norms
                    and (step + 1) % cfg.trainer.log_every == 0,
                    step=step,
                )
                step += 1
                if device.type == "cuda":
                    metrics["peak_alloc_gb"] = (
                        torch.cuda.max_memory_allocated(device) / 1e9
                    )
                scheduler.step()
                progress.set_postfix(
                    {
                        k: f"{v:.4f}"
                        for k, v in metrics.items()
                        if not k.startswith("grad_norm/")
                    }
                )

                if step % cfg.trainer.log_every == 0:
                    batches = len(train_loader)
                    step_metrics = (
                        {f"train/{name}": value for name, value in metrics.items()}
                        | {
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/epoch": epoch + (step - 1) % batches / batches,
                        }
                        | system_metrics(device)
                    )
                    metrics_log.log(step_metrics, step=step)
                    epoch_samples.append(
                        {
                            key: value
                            for key, value in step_metrics.items()
                            if key.startswith("train/") and key != "train/epoch"
                        }
                    )

            # the epoch series only exists because mlflow charts use step as x-axis
            if epoch_samples:
                epoch_log.log(
                    {
                        f"epoch/{key}": value
                        for key, value in mean_metrics(epoch_samples).items()
                    },
                    step=epoch,
                )

            is_last = epoch == cfg.trainer.epochs - 1
            if is_last or (epoch + 1) % cfg.trainer.ckpt_interval == 0:
                saved.append(
                    save_checkpoint(
                        run_ckpt_dir / f"epoch_{epoch:04d}.pt",
                        epoch,
                        net,
                        projector,
                        pred_projector,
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
                        pred_projector,
                        predictor,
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
        if typed_cfg.evals.enabled:
            try:
                from jepa_fm.evals.hook import run_after_training

                run_after_training(typed_cfg.evals, saved)
            except Exception as exc:
                print(f"evals failed: {exc}")
        try:
            log_metric_figures(
                {**metrics_log.history, **epoch_log.history},
                {key.partition("/")[0]: "epoch" for key in epoch_log.history}, # metrics_log in steps
            )
        except Exception as exc:
            print(f"metric figures failed: {exc}")


if __name__ == "__main__":
    main()
