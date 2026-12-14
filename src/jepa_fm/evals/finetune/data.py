from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import torch
from torch.utils.data import DataLoader

from jepa_fm.data.downstream import EvaluationDataset
from jepa_fm.data.utils import VoxelFormat
from jepa_fm.evals.tasks import Endpoint, EndpointKind

SURVIVAL_COLUMNS = ("event", "time")


class FinetuneDataset(EvaluationDataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        crop_size: Sequence[int],
        voxel_format: VoxelFormat | str,
        name: str,
        endpoint: Endpoint,
        augment: bool = False,
    ) -> None:
        super().__init__(frame, crop_size, voxel_format, name=name, augment=augment)
        self.endpoint = endpoint
        self.target_columns = self._resolve_columns()

    def _resolve_columns(self) -> tuple[str, ...]:
        columns = self.endpoint.target_columns
        if all(column in self.labels.columns for column in columns):
            return columns
        canonical = (
            SURVIVAL_COLUMNS
            if self.endpoint.kind is EndpointKind.SURVIVAL
            else ("label",)
        )
        if not all(column in self.labels.columns for column in canonical):
            raise ValueError(
                f"{self.name}: frames need the endpoint columns {columns} "
                f"or the canonical {canonical}"
            )
        return canonical

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        imgs, _ = super().__getitem__(idx)
        return imgs, self._target(idx)

    def _target(self, idx: int) -> torch.Tensor:
        row = self.labels.iloc[idx]
        if self.endpoint.kind is EndpointKind.SURVIVAL:
            event, time = (row[column] for column in self.target_columns)
            return torch.tensor([float(event), float(time)], dtype=torch.float32)
        value = row[self.target_columns[0]]
        if self.endpoint.kind is EndpointKind.MULTICLASS:
            return torch.tensor(int(value), dtype=torch.long)
        return torch.tensor(float(value), dtype=torch.float32)


def build_frame_loader(
    frame: pd.DataFrame,
    endpoint: Endpoint,
    crop_size: Sequence[int],
    voxel_format: VoxelFormat | str,
    name: str,
    batch_size: int,
    num_workers: int,
    augment: bool = False,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    dataset = FinetuneDataset(
        frame.reset_index(drop=True),
        crop_size,
        voxel_format,
        name,
        endpoint,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        persistent_workers=num_workers > 0,
    )


def build_loaders(
    frame: pd.DataFrame,
    endpoint: Endpoint,
    crop_size: Sequence[int],
    voxel_format: VoxelFormat | str,
    name: str,
    batch_size: int,
    num_workers: int,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader]:
    train = frame.loc[frame["split"] == "train"]
    val = frame.loc[frame["split"] == "val"]
    for split, part in (("train", train), ("val", val)):
        if part.empty:
            raise ValueError(f"{name}: no {split} rows")
    return (
        build_frame_loader(
            train,
            endpoint,
            crop_size,
            voxel_format,
            name,
            batch_size,
            num_workers,
            augment=True,
            shuffle=True,
            seed=seed,
        ),
        build_frame_loader(
            val,
            endpoint,
            crop_size,
            voxel_format,
            name,
            batch_size,
            num_workers,
            seed=seed,
        ),
    )
