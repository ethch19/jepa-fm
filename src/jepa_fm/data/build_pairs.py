import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from jepa_fm.data.datasets import PretrainDataset
from jepa_fm.data.utils import SplitType
from jepa_fm.losses.radiomics_filter import pairwise_rms_z

REPO = Path(__file__).parents[3]


def build_pair_table(features: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """One row per unordered (combination) pair with `rms_z`. a = context, b = target"""
    if len(meta) != len(features):
        raise ValueError(
            f"need one row per lesion: {len(meta)} meta rows, {len(features)} features"
        )

    d = pairwise_rms_z(torch.from_numpy(np.ascontiguousarray(features)))
    a, b = (idx.numpy() for idx in torch.triu_indices(len(meta), len(meta), offset=1))
    cohort = np.asarray(meta["dataset"], dtype=object)
    return pd.DataFrame(
        {
            "a": a.astype(np.int32),
            "b": b.astype(np.int32),
            "rms_z": d[a, b].numpy().astype(np.float32),
            "cohort_a": pd.Categorical(cohort[a]),
            "cohort_b": pd.Categorical(cohort[b]),
        }
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="train")
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument(
        "--out", type=Path, default=REPO / "data" / "pairs.parquet"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)

    dataset = PretrainDataset(
        SplitType.TRAIN,
        cfg.data.meta_path,
        cfg.data.crop_size,
        views=1,
        voxel_format=cfg.data.voxel_format,
    )
    if dataset.features is None:
        raise SystemExit(
            "no radiomics caches found under --meta-path: run jepa-precompute-radiomics first"
        )
    meta = pd.DataFrame(
        [{"uuid": row.uuid, "dataset": row.dataset} for row in dataset.records]
    )
    features = dataset.features[[dataset.row_of[str(u)] for u in meta["uuid"]]]

    table = build_pair_table(features, meta)
    quantiles = np.arange(0, 101, 5)
    print(f"{len(meta)} lesions, {len(table)} pairs")
    print(pd.Series(np.percentile(table["rms_z"], quantiles), index=quantiles).round(3))
    print(f"exact zeros: {(table['rms_z'] == 0.0).sum()}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pandas(table, preserve_index=False),
        args.out,
        compression="zstd",
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
