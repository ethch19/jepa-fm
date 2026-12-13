from collections.abc import Callable, Mapping
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from jepa_fm.data.downstream import EvaluationDataset
from jepa_fm.models.utils import global_average_pooling

FeatureExtractor = Callable[[pd.DataFrame, str], tuple[np.ndarray, list[str]]]


def load_encoder(
    ckpt_path: Path, device: torch.device
) -> tuple[nn.Module, dict, str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = ckpt.get("config", {})
    data = config.get("data", {})
    for key in ("crop_size", "voxel_format"):
        if key not in data:
            raise ValueError(f"checkpoint config has no data: {key}")
    model_cfg = config["model"]
    net = instantiate(OmegaConf.create(model_cfg))
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()
    data_cfg = {"crop_size": list(data["crop_size"]), "voxel_format": data["voxel_format"]}
    net.eval_data_cfg = data_cfg
    return net, data_cfg, model_cfg["_target_"]


def build_extractor(
    net: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    num_workers: int,
) -> FeatureExtractor:
    data_cfg = getattr(net, "eval_data_cfg", None)
    if data_cfg is None:
        raise ValueError("build_extractor needs a net returned by load_encoder")

    def extract(frame: pd.DataFrame, name: str) -> tuple[np.ndarray, list[str]]:
        ds = EvaluationDataset(
            frame, data_cfg["crop_size"], data_cfg["voxel_format"], name=name
        )
        return extract_cohort(net, ds, device, amp_dtype, batch_size, num_workers)

    return extract


@torch.no_grad()
def extract_cohort(
    net: nn.Module,
    ds: EvaluationDataset,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, list[str]]:
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    net.eval()
    features: list[np.ndarray] = []
    uuids: list[str] = []
    for imgs, uuid in tqdm(loader, desc=f"extract {ds.name}", unit="batch", leave=False):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            latents = global_average_pooling(net, imgs.to(device, non_blocking=True))[:, 0]
        features.append(latents.float().cpu().numpy())
        uuids.extend(uuid)
    return np.concatenate(features), uuids


def cache_paths(cache_dir: Path, ckpt: Path, name: str) -> tuple[Path, Path, Path]:
    root = cache_dir / ckpt.parent.name / ckpt.stem
    return root / f"{name}.npz", root / f"{name}.labels.parquet", root / f"{name}.json"


def load_features(npz: Path) -> tuple[np.ndarray, list[str]]:
    with np.load(Path(npz)) as data:
        return data["features"], [str(uuid) for uuid in data["uuid"]]


def load_labels(path: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(path))


def cache_mismatch(npz: Path, sidecar: Path, expected: Mapping[str, object]) -> str | None:
    labels = npz.with_name(npz.name.replace(".npz", ".labels.parquet"))
    for path in (npz, labels, sidecar):
        if not path.is_file():
            return f"missing {path.name}"
    try:
        found = json.loads(sidecar.read_text())
    except json.JSONDecodeError as err:
        return f"unreadable {sidecar.name}: {err}"
    for key, value in expected.items():
        if found.get(key) != value:
            return f"{key} {found.get(key)!r} != {value!r}"
    return None


def write_cache(
    npz: Path,
    labels_path: Path,
    sidecar_path: Path,
    features: np.ndarray,
    uuids: list[str],
    labels: pd.DataFrame,
    sidecar: dict,
) -> dict:
    if features.shape[0] != len(labels):
        raise RuntimeError(
            f"{labels_path.name}: {features.shape[0]} feature rows for "
            f"{len(labels)} label rows"
        )
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, features=features, uuid=np.asarray(uuids))
    labels.to_parquet(labels_path)
    sidecar_path.write_text(json.dumps(sidecar, indent=2))
    return sidecar

