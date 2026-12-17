from collections.abc import Sequence

import pandas as pd
import torch
from torch.utils.data import Dataset

from jepa_fm.data.datasets import PretrainDataset
from jepa_fm.data.lesions import Lesion
from jepa_fm.data.utils import VoxelFormat, centroid_crop, load_file

REQUIRED_COLUMNS = ("node_id", "npy_img_path", "centroid_x", "centroid_y", "centroid_z")


def prepare_frame(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"{name}: missing required column(s) {missing}")

    npy_only = frame["npy_img_path"].str.endswith(".npy", na=False)
    if not npy_only.all():
        print(f"{name}: dropped {int((~npy_only).sum())} rows")
    frame = frame.loc[npy_only]
    if frame.empty:
        raise ValueError(f"{name}: no rows with a .npy image")

    duplicated = frame["node_id"].duplicated()
    if duplicated.any():
        example = frame.loc[duplicated, "node_id"].iloc[0]
        raise ValueError(
            f"{name}: {int(duplicated.sum())} duplicate node_id values, e.g. {example!r}"
        )

    return frame.sort_values("node_id", ascending=True).reset_index(drop=True)


class EvaluationDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        crop_size: Sequence[int],
        voxel_format: VoxelFormat | str = VoxelFormat.REVERSED,
        *,
        name: str,
        augment: bool = False,
    ) -> None:
        self.name = name
        self.labels = frame
        self.crop_size = tuple(int(round(s)) for s in crop_size)
        self.voxel_format = (
            VoxelFormat[voxel_format.upper()]
            if isinstance(voxel_format, str)
            else voxel_format
        )
        self.augment = augment
        self.transform = (
            PretrainDataset.train_transform(self.crop_size)
            if augment
            else PretrainDataset.inf_transform()
        )

        coords = ("centroid_x", "centroid_y", "centroid_z")
        if self.voxel_format is VoxelFormat.REVERSED:
            coords = tuple(reversed(coords))
        masks = (
            frame["npy_seg_path"] if "npy_seg_path" in frame.columns else [""] * len(frame)
        )
        self.records = [
            Lesion(uuid, img, mask, centroid, self.name)
            for uuid, img, mask, centroid in zip(
                frame["node_id"],
                frame["npy_img_path"],
                masks,
                frame[list(coords)].itertuples(index=False, name=None),
            )
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        row = self.records[idx]
        img, centroid = load_file(row.npy_img_path), row.centroid
        if len(self.crop_size) == 2:
            if self.voxel_format is VoxelFormat.STANDARD:
                centroid = centroid[::-1]  # reorder from (x, y, z) to (z, y, x)
            slice_ = img[int(round(centroid[0]))]  # centroid's slice
            patch = centroid_crop(slice_, centroid[1:], self.crop_size)[None]
        else:
            patch = centroid_crop(img, centroid, self.crop_size)[None]
        return self.transform(patch), row.uuid # returns (1, D, H, W)