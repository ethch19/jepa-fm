import numpy as np
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2
from monai.transforms.intensity.array import RandGaussianSmooth, RandHistogramShift, ThresholdIntensity, NormalizeIntensity
from monai.transforms.spatial.array import RandAxisFlip
import pyarrow.parquet as pq

from jepa_fm.data.lesions import (
    _is_radiomics_cache,
    load_lesions,
)
from jepa_fm.data.utils import (
    PairOrder,
    PairType,
    VoxelFormat,
    SplitType,
    centroid_crop,
    load_file,
)
from jepa_fm.losses.utils import pair_indices
from jepa_fm.transforms import RandomZoom


class PretrainDataset(Dataset):
    """(D, H, W) when ``crop_size`` has 3 entries, (H, W) when it has 2."""

    @staticmethod
    def transform(crop_size: tuple[int, ...]):
        return v2.Compose(
            [
                RandomZoom(size=crop_size, scale=(0.6, 1)),
                RandAxisFlip(prob=0.5),
                RandHistogramShift(prob=0.5),
                RandGaussianSmooth(prob=0.5),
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
        split: SplitType,
        meta_dir: str,
        crop_size: tuple[int, ...],
        views: int = 1,
        inference: bool = False,
        voxel_format: VoxelFormat = VoxelFormat.REVERSED,
        pairs: PairType | str | None = None,
        order: PairOrder | str = PairOrder.COMBINATION,
    ):
        self.split = split
        self.meta_dir = Path(meta_dir)
        self.views = views
        self.pairs = None if pairs is None else PairType(pairs)
        self.order = PairOrder(order)
        self.crop_size = tuple(int(round(s)) for s in crop_size)
        self.spatial_dims = len(self.crop_size)
        self.voxel_format = (
            VoxelFormat[voxel_format.upper()]
            if isinstance(voxel_format, str)
            else voxel_format
        )
        if not inference:
            self.transform = PretrainDataset.transform(self.crop_size)
        else:
            self.transform = PretrainDataset.inf_transform()

        self.records = load_lesions(self.meta_dir, split, self.voxel_format)
        self.features, self.row_of = self._load_radiomics()

    def __len__(self):
        return len(self.records)

    def _load_radiomics(self):
        caches = sorted(
            path
            for path in self.meta_dir.rglob("*.parquet")
            if _is_radiomics_cache(path)
        )
        if not caches:
            return None, {}

        frames: dict[Path, pd.DataFrame] = {}
        feature_columns: list[str] | None = None
        for cache_path in caches:
            table = pq.read_table(cache_path)
            frame = table.to_pandas().set_index("uuid")
            repeated = frame.index.duplicated()
            if repeated.any():
                raise RuntimeError(
                    f"radiomics cache {cache_path.name}: duplicated uuid "
                    f"{frame.index[repeated][0]!r}"
                )
            if feature_columns is None:
                feature_columns = list(frame.columns)
            elif list(frame.columns) != feature_columns:
                raise RuntimeError(
                    f"radiomics caches {caches[0].name} and {cache_path.name} "
                    f"disagree on feature columns ({len(feature_columns)} vs "
                    f"{len(frame.columns)}): extract every dataset in one "
                    "jepa-precompute-radiomics run so they share one feature space"
                )
            frames[cache_path] = frame

        origin: dict[str, Path] = {}
        for cache_path, frame in frames.items():
            for uuid in frame.index:
                if str(uuid) in origin:
                    raise RuntimeError(
                        f"uuid {str(uuid)!r} is in both {origin[str(uuid)].name} "
                        f"and {cache_path.name}"
                    )
                origin[str(uuid)] = cache_path

        missing = [row for row in self.records if str(row.uuid) not in origin]
        if len(missing) == len(self.records):
            names = ", ".join(path.name for path in caches)
            raise RuntimeError(
                f"radiomics caches {names} match none of the {len(self.records)} "
                "records: wrong cache or wrong meta_path"
            )
        if missing:
            names = ", ".join(path.name for path in caches)
            print(
                f"{names}: dropped {len(missing)} of {len(self.records)} records "
                f"with no radiomics row, first {missing[0].uuid!r}"
            )
            self.records = [row for row in self.records if str(row.uuid) in origin]

        frame = pd.concat(frames.values())

        # z-scaling
        std = frame.std(axis=0, ddof=0)
        constant = list(frame.columns[~np.isfinite(std) | (std <= 0)])
        if constant:
            raise RuntimeError(f"radiomics features are constant: {constant[:5]}")
        frame = (frame - frame.mean(axis=0)) / std
        row_of = {str(uuid): i for i, uuid in enumerate(frame.index)}
        return frame.to_numpy(dtype=np.float32, copy=True), row_of

    def _patch(self, img: np.ndarray, centroid: tuple[float, ...]) -> np.ndarray:
        if self.spatial_dims == 2:
            if self.voxel_format is VoxelFormat.STANDARD:
                centroid = centroid[::-1]  # reorder from (x, y, z) to (z, y, x)
            slice_ = img[int(round(centroid[0]))]  # centroid's slice
            return centroid_crop(slice_, centroid[1:], self.crop_size)[None]
        return centroid_crop(img, centroid, self.crop_size)

    def pairs_of(self, lesion_ids) -> tuple[torch.Tensor, torch.Tensor]:
        """The batch's (a, b) into B * views, exactly as the loss terms index them"""
        if self.pairs:
            return pair_indices(len(lesion_ids), self.views, self.pairs, self.order)
        raise ValueError(f"PairType not defined in {lesion_ids}")

    def __getitem__(self, idx: int):
        """Returns (V, *crop_size) of the same tumour crop, then the lesion index"""
        row = self.records[idx]
        img = load_file(row.npy_img_path)

        patch = self._patch(img, row.centroid)
        tsfm = self.transform(self.crop_size)
        views = [
            tsfm(patch).reshape(self.crop_size) for _ in range(self.views)
        ]

        if self.features is None:
            features = torch.zeros(0)
        else:
            features = torch.from_numpy(self.features[self.row_of[row.uuid]])

        item = torch.stack(views), row.uuid, row.dataset, features
        return (*item, idx) if self.pairs is not None else item
