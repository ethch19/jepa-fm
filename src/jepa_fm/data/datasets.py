import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from monai.transforms.intensity.array import RandGaussianSmooth, RandHistogramShift, ThresholdIntensity, NormalizeIntensity
from monai.transforms.spatial.array import RandAxisFlip, RandRotate90

from jepa_fm.data.lesions import load_batches, load_features, load_lesion_table
from jepa_fm.data.utils import (
    VoxelFormat,
    centroid_crop,
    load_file,
)
from jepa_fm.transforms import RandomZoom


class PretrainDataset(Dataset):
    """(D, H, W) when ``crop_size`` has 3 entries, (H, W) when it has 2."""

    @staticmethod
    def train_transform(crop_size: tuple[int, ...]):
        return v2.Compose(
            [
                RandomZoom(size=crop_size, scale=(0.6, 1)),
                RandAxisFlip(prob=0.5),
                # RandHistogramShift(prob=0.5),
                # RandGaussianSmooth(prob=0.5),
                ThresholdIntensity(threshold=-1024, cval=-1024),
                NormalizeIntensity(subtrahend=torch.tensor(-1024.0), divisor=torch.tensor(3072.0)),
            ]
        )

    @staticmethod
    def inf_transform():
        return v2.Compose(
            [
                ThresholdIntensity(threshold=-1024, cval=-1024),
                NormalizeIntensity(subtrahend=torch.tensor(-1024.0), divisor=torch.tensor(3072.0)),
            ]
        )

    def __init__(
        self,
        lesions_path: str | Path,
        features_path: str | Path,
        crop_size: tuple[int, ...],
        views: int = 1,
        inference: bool = False,
        voxel_format: VoxelFormat | str = VoxelFormat.REVERSED,
        batch_path: str | Path | None = None,
    ):
        self.views = views
        self.crop_size = tuple(int(round(s)) for s in crop_size)
        self.spatial_dims = len(self.crop_size)
        self.voxel_format = (
            VoxelFormat[voxel_format.upper()]
            if isinstance(voxel_format, str)
            else voxel_format
        )
        if not inference:
            self.transform = PretrainDataset.train_transform(self.crop_size)
        else:
            self.transform = PretrainDataset.inf_transform()

        self.records = load_lesion_table(lesions_path, self.voxel_format)
        self.features, self.uuids = load_features(features_path)
        lesion_uuids = [row.uuid for row in self.records]
        if self.uuids != lesion_uuids:
            example = next(
                (
                    f"{features!r} where the lesion table has {lesion!r}"
                    for features, lesion in zip(self.uuids, lesion_uuids)
                    if features != lesion
                ),
                f"{len(self.uuids)} feature rows vs {len(lesion_uuids)} lesions",
            )
            raise ValueError(f"features and lesions disagree on uuid order: {example}")

        self.batch_path = batch_path
        self.batches: list[list[int]] | None = None
        self.kinds: list[str] | None = None
        self.min_delta_rms: float | None = None
        if batch_path is not None:
            self.batches, self.kinds, self.min_delta_rms = load_batches(
                batch_path, {uuid: i for i, uuid in enumerate(lesion_uuids)}
            )

    def __len__(self):
        return len(self.records)

    def _patch(self, img: np.ndarray, centroid: tuple[float, ...]) -> np.ndarray:
        if self.spatial_dims == 2:
            if self.voxel_format is VoxelFormat.STANDARD:
                centroid = centroid[::-1]  # reorder from (x, y, z) to (z, y, x)
            slice_ = img[int(round(centroid[0]))]  # centroid's slice
            return centroid_crop(slice_, centroid[1:], self.crop_size)[None] # 1, D, H, W
        return centroid_crop(img, centroid, self.crop_size)[None] # 1, D, H, W

    def __getitem__(self, idx: int):
        """Returns (V, *crop_size) of the same tumour crop, then its row-aligned features"""
        row = self.records[idx]
        img = load_file(row.npy_img_path)

        patch = self._patch(img, row.centroid)
        views = [
            self.transform(patch).reshape(self.crop_size) for _ in range(self.views)
        ]

        return torch.stack(views), row.uuid, row.dataset, torch.from_numpy(
            self.features[idx]
        )
