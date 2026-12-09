import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from jepa_fm.data.lesions import load_lesion_table
from jepa_fm.data.utils import (
    FEATURES_KEY,
    PAIRS_KEY,
    PARQUET_META_KEY,
    read_schema_meta,
)

REPO = Path(__file__).parents[3]


def pairwise_rms_z(features: torch.Tensor) -> torch.Tensor:
    """Pairwise RMS distance between rows of (n, F) features, scaled by square root of F"""
    n_bad = int((~torch.isfinite(features)).sum())
    if n_bad:
        raise ValueError(f"features contain {n_bad} non-finite entries (NaN or inf)")

    x = features.float()
    f = x.shape[-1]

    sq = (x * x).sum(-1)
    d2 = (sq[:, None] + sq[None, :] - 2 * x @ x.T).clamp_min_(0)
    d2.sqrt_().div_(f**0.5)
    d2.fill_diagonal_(0)
    return d2


def z_scaler(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column mean and std"""
    mean = features.mean(axis=0)
    std = features.std(axis=0, ddof=0)
    constant = np.flatnonzero(~np.isfinite(std) | (std <= 0))
    if constant.size:
        raise RuntimeError(
            f"{constant.size} radiomics feature column(s) are constant, "
            f"first {constant[:5].tolist()}"
        )
    return mean, std


def floor_from_quantile(rms: np.ndarray, percentile: float) -> float:
    return float(
        torch.quantile(torch.as_tensor(rms, dtype=torch.float32), percentile / 100)
    )


def _pair_rms(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(a, b, rms_z) in COMBINATION order"""
    d = pairwise_rms_z(torch.from_numpy(np.ascontiguousarray(features)))
    a, b = (idx.numpy() for idx in torch.triu_indices(len(d), len(d), offset=1))
    return a, b, d[a, b].numpy().astype(np.float32)


def pair_table(
    a: np.ndarray, b: np.ndarray, rms_z: np.ndarray, floor: float
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "a": a.astype(np.int32),
            "b": b.astype(np.int32),
            "rms_z": rms_z,
            "class": pd.Categorical(
                np.where(rms_z >= floor, "diff", "similar"),
                categories=["similar", "diff"],
            ),
        }
    )


def build_pair_table(features: np.ndarray, floor: float) -> pd.DataFrame:
    return pair_table(*_pair_rms(features), floor)


def _load_features(radiomics: Path, uuids: list[str]) -> tuple[np.ndarray, dict]:
    """The (n, F) matrix in uuid order, plus the cache's own metadata"""
    meta = read_schema_meta(radiomics, PARQUET_META_KEY)  # raises if it is no cache
    present = pq.read_schema(radiomics).names
    if "uuid" not in present:
        raise ValueError(f"{radiomics.name}: no uuid column")
    columns = [col for col in present if col != "uuid"]
    table = pq.read_table(radiomics, columns=["uuid", *columns])

    table_uuids = table.column("uuid").to_pylist()
    if len(table_uuids) != len(uuids):
        raise ValueError(
            f"{radiomics.name} and the lesion table disagree on lesion count: "
            f"{len(table_uuids)} vs {len(uuids)}"
        )
    if table_uuids != uuids:
        first = next(i for i, (x, y) in enumerate(zip(table_uuids, uuids)) if x != y)
        raise ValueError(
            f"{radiomics.name} and the lesion table disagree on uuid order at row "
            f"{first}: {table_uuids[first]!r} vs {uuids[first]!r}"
        )
    features = table.select(columns).to_pandas().to_numpy(dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError(
            f"{radiomics.name}: {int((~np.isfinite(features)).sum())} non-finite "
            "feature entries"
        )
    return features, meta


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesions", type=Path, required=True)
    parser.add_argument("--radiomics", type=Path, required=True)
    parser.add_argument("--features-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-delta-rms-percentile", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    lesions = load_lesion_table(args.lesions)
    uuids = [str(row.uuid) for row in lesions]
    features, cache_meta = _load_features(args.radiomics, uuids)

    mean, std = z_scaler(features)
    scaled = (features - mean) / std

    columns = [col for col in pq.read_schema(args.radiomics).names if col != "uuid"]
    features_table = pa.Table.from_pandas(
        pd.concat(
            [
                pd.DataFrame({"uuid": uuids}),
                pd.DataFrame(scaled, columns=columns),
            ],
            axis=1,
        ),
        preserve_index=False,
    )

    a, b, rms = _pair_rms(scaled)
    floor = floor_from_quantile(rms, args.min_delta_rms_percentile)
    table = pair_table(a, b, rms, floor)

    quantiles = np.arange(0, 101, 5)
    print(f"{len(uuids)} lesions, {len(table)} pairs")
    print(pd.Series(np.percentile(table["rms_z"], quantiles), index=quantiles).round(3))
    print(f"exact zeros: {(table['rms_z'] == 0.0).sum()}")
    print(
        f"floor {floor:.4f} (p{args.min_delta_rms_percentile}): "
        f"{table['class'].eq('similar').mean():.2%} similar"
    )

    features_table = features_table.replace_schema_metadata(
        {
            FEATURES_KEY: json.dumps(
                {
                    "n_features": int(features.shape[1]),
                    "n_lesions": int(features.shape[0]),
                    "min_delta_rms": floor,
                    "params_sha256": cache_meta.get("params_sha256"),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                }
            ).encode()
        }
    )
    args.features_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(features_table, args.features_out, compression="zstd")

    pairs_table = pa.Table.from_pandas(
        table, preserve_index=False
    ).replace_schema_metadata(
        {
            PAIRS_KEY: json.dumps(
                {
                    "floor": floor,
                    "percentile": args.min_delta_rms_percentile,
                    "n_lesions": int(features.shape[0]),
                    "n_features": int(features.shape[1]),
                    "n_zero": int((rms == 0.0).sum()),
                }
            ).encode()
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pairs_table, args.out, compression="zstd")
    print(f"wrote {args.features_out}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
