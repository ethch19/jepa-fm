from collections.abc import Sequence
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from jepa_fm.data.utils import (
    FEATURES_KEY,
    LESION_KEY,
    PARQUET_META_KEY,
    SplitType,
    VoxelFormat,
    load_col_file,
    read_batch_meta,
    read_schema_meta,
)

_EXTENSIONS = [".csv", ".parquet"]


def _is_radiomics_cache(file: Path) -> bool:
    if file.suffix != ".parquet":
        return False
    return PARQUET_META_KEY in (pq.read_schema(file).metadata or {})


class Lesion(NamedTuple):
    uuid: str
    npy_img_path: str
    npy_mask_path: str
    centroid: tuple[float, float, float]
    dataset: str  # stem of the metadata file


def load_lesions(
    meta_dir: str | Path,
    split: SplitType,
    voxel_format: VoxelFormat,
) -> list[Lesion]:
    meta_dir = Path(meta_dir)
    data_dfs = []
    for file in meta_dir.rglob("*"):
        if file.is_file() and file.suffix in _EXTENSIONS:
            if _is_radiomics_cache(file):
                continue
            if (
                file.suffix == ".parquet"
                and "node_id" not in pq.read_schema(file).names
            ):
                continue  # e.g. pairs.parquet beside the metadata: not a lesion table
            tabular = load_col_file(
                file,
                cols=[
                    "node_id",
                    "scan_id",
                    "cohort",
                    "npy_img_path",
                    "npy_seg_path",
                    "centroid_x",
                    "centroid_y",
                    "centroid_z",
                ],
            )

            npy_only = tabular["npy_img_path"].str.endswith(".npy", na=False) & tabular[
                "npy_seg_path"
            ].str.endswith(".npy", na=False)

            if not npy_only.all():
                print(f"{file}: dropped {(~npy_only).sum()} rows")

            data_dfs.append(
                tabular.loc[npy_only & (tabular["cohort"] == split)].assign(
                    dataset=file.stem
                )
            )

    samples = pd.concat(data_dfs, ignore_index=True) if data_dfs else pd.DataFrame()

    if samples.empty:
        raise RuntimeError(f"No files found under {meta_dir} with {_EXTENSIONS}")

    duplicated = samples["node_id"].duplicated()
    if duplicated.any():
        raise RuntimeError(
            f"{int(duplicated.sum())} duplicate node_id(s) under {meta_dir}, "
            f"first {samples.loc[duplicated, 'node_id'].iloc[0]!r}"
        )

    samples = samples.sort_values(by="node_id", ascending=True).reset_index(drop=True)

    match voxel_format:
        case VoxelFormat.STANDARD:
            records = [
                Lesion(
                    row.node_id,
                    row.npy_img_path,
                    row.npy_seg_path,
                    (row.centroid_x, row.centroid_y, row.centroid_z),
                    row.dataset,
                )
                for row in samples.itertuples(index=False)
            ]
        case VoxelFormat.REVERSED:
            records = [
                Lesion(
                    row.node_id,
                    row.npy_img_path,
                    row.npy_seg_path,
                    (row.centroid_z, row.centroid_y, row.centroid_x),
                    row.dataset,
                )
                for row in samples.itertuples(index=False)
            ]
        case _:
            raise RuntimeError("voxel_format not specified when initialising dataset")

    return records


def write_lesion_table(
    lesions: Sequence[Lesion],
    uuids: Sequence[str],
    path: str | Path,
    voxel_format: VoxelFormat = VoxelFormat.REVERSED,
) -> int:
    """One row per extract, in `uuids` order; centroids stay (x, y, z)"""
    by_uuid = {str(row.uuid): row for row in lesions}
    missing = [str(uuid) for uuid in uuids if str(uuid) not in by_uuid]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(uuids)} uuid(s) have no lesion record, "
            f"first {missing[0]!r}"
        )

    rows = [by_uuid[str(uuid)] for uuid in uuids]
    frame = pd.DataFrame(
        {
            "uuid": [row.uuid for row in rows],
            "dataset": [row.dataset for row in rows],
            "npy_img_path": [row.npy_img_path for row in rows],
            "npy_seg_path": [row.npy_mask_path for row in rows],
            "centroid_x": [row.centroid[0] for row in rows],
            "centroid_y": [row.centroid[1] for row in rows],
            "centroid_z": [row.centroid[2] for row in rows],
        }
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(
        {LESION_KEY: json.dumps({"voxel_format": voxel_format.value}).encode()}
    )
    pq.write_table(table, path, compression="zstd")
    return len(frame)


def load_lesion_table(
    path: str | Path, voxel_format: VoxelFormat | None = None
) -> list[Lesion]:
    path = Path(path)
    voxel_format = voxel_format or VoxelFormat(
        read_schema_meta(path, LESION_KEY)["voxel_format"]
    )
    coords = voxel_format.coords()
    cols = ["uuid", "dataset", "npy_img_path", "npy_seg_path", *coords]
    present = set(pq.read_schema(path).names)
    if missing := [col for col in cols if col not in present]:
        raise ValueError(f"{path.name}: missing lesion column(s) {missing}")
    table = pq.read_table(path, columns=cols)

    return [
        Lesion(
            row["uuid"],
            row["npy_img_path"],
            row["npy_seg_path"],
            tuple(row[col] for col in coords),
            row["dataset"],
        )
        for row in table.to_pylist()
    ]


def load_features(path: str | Path) -> tuple[np.ndarray, list[str]]:
    read_schema_meta(path, FEATURES_KEY)  # ValueError: not a features file
    frame = pq.read_table(path).to_pandas()
    if frame.columns[0] != "uuid":
        raise ValueError(
            f"{Path(path).name}: first column is {frame.columns[0]!r}, not 'uuid'"
        )
    return frame.drop(columns="uuid").to_numpy(np.float32), frame["uuid"].tolist()


def load_batches(
    path: str | Path, row_of: dict[str, int]
) -> tuple[list[list[int]], list[str] | None, float]:
    table = pq.read_table(path)
    batches: list[list[int]] = []
    for uuids in table["lesions"].to_pylist():
        if missing := [uuid for uuid in uuids if uuid not in row_of]:
            raise ValueError(
                f"{Path(path).name}: batch uuid {missing[0]!r} has no lesion row"
            )
        batches.append([row_of[uuid] for uuid in uuids])
    kinds = table["kind"].to_pylist() if "kind" in table.column_names else None
    return batches, kinds, float(read_batch_meta(path)["min_delta_rms"])
