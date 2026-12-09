import json
import numpy as np
from enum import StrEnum, auto
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

PARQUET_META_KEY = b"jepa_radiomics"
FEATURES_KEY = b"jepa_features"
LESION_KEY = b"jepa_lesions"
PAIRS_KEY = b"jepa_pairs"
BATCHES_KEY = b"jepa_batches"


def read_schema_meta(path: str | Path, key: bytes) -> dict:
    """json.loads of a parquet file's schema metadata; ValueError if the key is absent"""
    metadata = pq.read_schema(path).metadata or {}
    if key not in metadata:
        raise ValueError(f"{Path(path).name}: no {key!r} schema metadata")
    return json.loads(metadata[key])


def record_batch_meta(batches: "pd.DataFrame", **params) -> "pa.Table":
    return pa.Table.from_pandas(batches, preserve_index=False).replace_schema_metadata(
        {BATCHES_KEY: json.dumps({**params, "n_batches": len(batches)}).encode()}
    )


def read_batch_meta(path: str | Path) -> dict:
    return read_schema_meta(path, BATCHES_KEY)


def check_batches_match_config(
    batches_meta: dict, lesions_per_batch: int, views: int
) -> None:
    """A batch list built at another size or view count, or one that never
    recorded either, must not be trainable"""
    configured = {"lesions_per_batch": lesions_per_batch, "views": views}
    for key, value in configured.items():
        if (stored := batches_meta.get(key)) != value:
            raise ValueError(
                f"batches were built with {key}={stored}, "
                f"the config has {key}={value}"
            )


class SplitType(StrEnum):
    TRAIN = auto()
    VAL = auto()
    TEST = auto()


class VoxelFormat(StrEnum):
    STANDARD = auto()
    REVERSED = auto()

    def coords(self) -> tuple[str, str, str]:
        cols = ("centroid_x", "centroid_y", "centroid_z")
        return cols if self is VoxelFormat.STANDARD else cols[::-1]


class PairType(StrEnum):
    ALL = auto()
    SAME_LESION = auto()
    DIFF_LESION = auto()


class PairOrder(StrEnum):
    """Whether each pair is produced once or in both directions."""

    COMBINATION = auto()  # one pair per pair of images
    PERMUTATION = auto()  # (a, b) and (b, a)


def load_col_file(file_path: Path, cols=None) -> pd.DataFrame:
    match file_path.suffix:
        case ".csv":
            tabular = pd.read_csv(file_path)
        case ".parquet":
            if cols:
                tabular = pd.read_parquet(file_path, columns=cols)
            else:
                raise RuntimeError(
                    f"No column provided for parquet file: {file_path.name}"
                )
        case _:
            raise RuntimeError(f"Did not match any suffix for {file_path.name}")
    return tabular


def centroid_crop(
    vol: np.ndarray,
    centre: tuple[float, ...],
    crop_size: tuple[int, ...],
    fill: float = 0,
) -> np.ndarray:
    if len(centre) != vol.ndim or len(crop_size) != vol.ndim:
        raise ValueError(
            f"centre {centre} and crop_size {crop_size} need {vol.ndim} entries for shape {vol.shape}"
        )
    start = [
        int(round(centre_d)) - size_d // 2
        for centre_d, size_d in zip(centre, crop_size)
    ]
    padding = [
        (max(0, -start_d), max(0, start_d + size_d - acc_size))
        for start_d, size_d, acc_size in zip(start, crop_size, vol.shape)
    ]
    if any(any(p) for p in padding):
        vol = np.pad(vol, padding, mode="constant", constant_values=fill)
        start = [
            start_d + padding_start
            for start_d, (padding_start, _) in zip(start, padding)
        ]
    return vol[
        tuple(
            slice(start_d, start_d + size_d)
            for start_d, size_d in zip(start, crop_size)
        )
    ]


def load_file(file_path: str) -> np.ndarray:
    img_path = Path(file_path)
    if img_path.is_file():
        if img_path.name.endswith("npy"):
            vol_img = np.load(img_path, mmap_mode="r")
        else:
            raise RuntimeError(f"Non .npy found calling _load_file: {img_path}")
        return vol_img
    else:
        raise RuntimeError(f"File not found at: {img_path}")
