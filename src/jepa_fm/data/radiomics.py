import argparse
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from jepa_fm.data.lesions import (
    PARQUET_META_KEY,
    Lesion,
    load_lesions,
    write_lesion_table,
)
from jepa_fm.data.utils import SplitType, VoxelFormat, load_file

DEFAULT_PARAMS = Path(__file__).parents[3] / "config" / "radiomics.yaml"


def params_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RadiomicsExtractor:
    def __init__(
        self,
        params_path: str | Path | None = None,
        bin_width: float | None = None,
    ):
        from radiomics import featureextractor, setVerbosity
        import SimpleITK

        setVerbosity(logging.ERROR)
        self.params_path = Path(params_path or DEFAULT_PARAMS)
        self.bin_width = bin_width
        self.feature_names: list[str] | None = None
        self._sitk = SimpleITK
        self.extractor = featureextractor.RadiomicsFeatureExtractor(
            str(self.params_path),
            **({} if bin_width is None else {"binWidth": bin_width}),
        )

    def __call__(self, volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
        array = np.asarray(mask)
        if array.max(initial=0) > 1:
            raise ValueError(
                f"mask must be binary (0/1), found values up to {array.max()}"
            )
        result = self.extractor.execute(
            self._sitk.GetImageFromArray(np.asarray(volume, dtype=np.float32)),
            self._sitk.GetImageFromArray(array.astype(np.uint8)),
        )
        names = [k for k in sorted(result) if not k.startswith("diagnostics")]
        if self.feature_names is None:
            self.feature_names = names
        values = [np.real(result[name]) for name in names]
        return np.array(values, dtype=np.float32)


def get_optimal_jobs() -> int:
    return max(1, int((os.cpu_count() or 1) * 0.70))


_EXTRACTOR: RadiomicsExtractor | None = None


def _extractor() -> RadiomicsExtractor:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = RadiomicsExtractor()
    return _EXTRACTOR


def _component_label(uuid: str) -> int:
    return int(uuid.rsplit("_c", 1)[1]) + 1


def _component_mask(mask: np.ndarray, label: int) -> np.ndarray:
    import SimpleITK

    labelled = SimpleITK.RelabelComponent(
        SimpleITK.ConnectedComponent(
            SimpleITK.Cast(
                SimpleITK.GetImageFromArray(np.asarray(mask, dtype=np.uint8)),
                SimpleITK.sitkUInt8,
            )
        ),
        sortByObjectSize=True,
    )
    return SimpleITK.GetArrayFromImage(labelled) == label


def _extract(
    record: Lesion, min_voxels: int
) -> tuple[str, list[str], np.ndarray] | None:
    image = load_file(record.npy_img_path)
    component = _component_mask(
        load_file(record.npy_mask_path), _component_label(record.uuid)
    )
    points = np.argwhere(component)
    extent = (np.ptp(points, axis=0) + 1) if len(points) else np.zeros(3)
    # pyradiomics requires ROI to span >1 voxel on at least 2 axes
    if len(points) < min_voxels or np.count_nonzero(extent > 1) < 2:
        return None
    extractor = _extractor()
    try:
        values = extractor(image, component)
    except Exception as err:
        raise RuntimeError(f"{record.uuid}: radiomics failed") from err
    assert extractor.feature_names is not None
    return record.uuid, extractor.feature_names, values


def _drop_all_nan(
    features: np.ndarray, names: list[str]
) -> tuple[np.ndarray, list[str]]:
    keep = np.isfinite(features).any(axis=0)
    if keep.all():
        return features, names
    dropped = [name for name, kept in zip(names, keep, strict=True) if not kept]
    shown = ", ".join(dropped[:5]) + (" ..." if len(dropped) > 5 else "")
    print(f"dropping {len(dropped)} all-NaN features: {shown}")
    return features[:, keep], [name for name, kept in zip(names, keep) if kept]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--meta-path", required=True, help="directory of csv/parquet metadata"
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="parquet path, may live inside --meta-path; the loader skips "
        "files carrying the radiomics metadata",
    )
    parser.add_argument(
        "--lesions-out",
        type=Path,
        default=None,
        help="cleaned lesion table, default <out>_lesions.parquet",
    )
    parser.add_argument(
        "--voxel-format",
        default=VoxelFormat.REVERSED.value,
        choices=[v.value for v in VoxelFormat],
        help="axis order of the .npy volumes, recorded in the lesion table",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help=f"multi-processes. default {get_optimal_jobs()}",
    )
    parser.add_argument("--limit", type=int, help="first N records only")
    parser.add_argument(
        "--min-voxels",
        type=int,
        default=10,
        help="drop components smaller than this; below it pyradiomics returns all-NaN "
        "textures (74 of DeepLesion's 2,377 components are under 10 voxels)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    workers = args.workers if args.workers is not None else get_optimal_jobs()
    if workers < 1:
        raise SystemExit(f"--workers must be 1 or more, got {workers}")
    out = args.out.with_suffix(".parquet")
    lesions_out = args.lesions_out or out.with_name(f"{out.stem}_lesions.parquet")
    voxel_format = VoxelFormat(args.voxel_format)
    records = load_lesions(args.meta_path, SplitType.TRAIN, VoxelFormat.STANDARD)[
        : args.limit
    ]
    tasks = records
    extract = partial(_extract, min_voxels=args.min_voxels)

    started = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(
                tqdm(pool.map(extract, tasks), total=len(tasks), unit="lesion")
            )
    else:
        results = [extract(task) for task in tqdm(tasks, unit="lesion")]
    elapsed = time.perf_counter() - started

    dropped = [r for r in results if r is None]
    survived = [
        record for record, result in zip(records, results) if result is not None
    ]
    results = [r for r in results if r is not None]
    if not results:
        raise SystemExit(
            f"no component reached --min-voxels {args.min_voxels} in {len(records)} "
            f"records; lower it or check the masks"
        )

    names = results[0][1]
    for uuid, row_names, _ in results:
        if row_names != names:
            raise RuntimeError(f"{uuid}: feature names differ from the first row")
    features = np.stack([values for _, _, values in results]).astype(np.float32)
    uuids = np.asarray([uuid for uuid, _, _ in results])
    n_extracted = int(features.shape[1])

    features, names = _drop_all_nan(features, names)
    n_raw = int(features.shape[1])
    keep = np.isfinite(features).all(axis=0)
    features = features[:, keep]
    names = [name for name, kept in zip(names, keep, strict=True) if kept]
    selection = [
        {
            "stage": "non_finite",
            "removed": n_raw - len(names),
            "remaining": len(names),
        }
    ]

    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {"uuid": uuids, **{name: features[:, i] for i, name in enumerate(names)}}
    )
    from radiomics import __version__ as radiomics_version

    meta = {
        "params_path": str(DEFAULT_PARAMS),
        "params_sha256": params_hash(DEFAULT_PARAMS),
        "split": SplitType.TRAIN.value,
        "region": "component",
        "label": "_c<k> in node_id -> pyradiomics label k+1",
        "min_voxels": args.min_voxels,
        "n_records": len(records),
        "n_dropped": len(dropped),
        "n_features_raw": n_raw,
        "n_features": int(features.shape[1]),
        "library": {"pyradiomics": radiomics_version},
        "selection": {
            "n_in": n_extracted,
            "n_out": int(features.shape[1]),
            "stages": selection,
        },
    }
    table = table.replace_schema_metadata({PARQUET_META_KEY: json.dumps(meta).encode()})
    pq.write_table(table, out, compression="zstd")
    n_lesions = write_lesion_table(survived, uuids, lesions_out, voxel_format)

    print(
        f"{len(results)} lesions x {features.shape[1]} features in {elapsed:.1f}s "
        f"({elapsed / max(1, len(results)):.2f}s/lesion, {workers} workers)"
    )
    if dropped:
        print(
            f"dropped {len(dropped)} of {len(records)} component(s): under {args.min_voxels} "
            f"voxels or flat in 2 axes"
        )
    print(
        f"features {n_extracted} -> {features.shape[1]}: "
        + ", ".join(f"{s['stage']} -{s['removed']}" for s in selection)
    )
    print(f"wrote {lesions_out} ({n_lesions} lesions, {voxel_format.value})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
