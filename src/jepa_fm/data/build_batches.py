import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from jepa_fm.data.lesions import load_lesion_table
from jepa_fm.data.utils import PAIRS_KEY, read_schema_meta, record_batch_meta

# fewest lesions worth a batch; below this the packing descent gives up
MIN_SIZE = 4


def _similar_matrix(pairs: pd.DataFrame, n_lesions: int) -> np.ndarray:
    """Dense symmetric n x n of `class == "similar"`"""
    if "class" not in pairs.columns:
        raise ValueError(
            "pairs table has no 'class' column: rebuild it with jepa-build-pairs, which writes the p10 floor verdict"
        )
    similar = np.zeros((n_lesions, n_lesions), dtype=bool)
    similar[pairs["a"].to_numpy(), pairs["b"].to_numpy()] = pairs["class"] == "similar"
    return similar | similar.T


def _greedy(
    similar: np.ndarray,
    used: np.ndarray,
    size: int,
    n_want: int,
    want_similar: bool,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Cliques of `similar` (want_similar) or independent sets of it, greedy in rng order"""
    used = used.copy()
    tried = np.zeros(len(used), dtype=bool)  # failed seeds: not consumed, not retried
    batches: list[list[int]] = []
    while len(batches) < n_want:
        free = np.flatnonzero(~used)
        if len(free) < size:
            break
        seeds = free[~tried[free]]
        if seeds.size == 0:
            break
        seed = int(rng.choice(seeds))
        not_picked = (similar[seed] if want_similar else ~similar[seed]) & ~used
        not_picked[seed] = False
        candidates = rng.permutation(np.flatnonzero(not_picked))
        batch = [seed]
        for cand in candidates:
            if len(batch) == size:
                break
            if all(similar[cand, member] == want_similar for member in batch):
                batch.append(int(cand))
        if len(batch) == size:
            used[batch] = True
            batches.append(batch)
        else:
            # fed back to main pool for another batch to pick
            tried[seed] = True
    return batches


def _pack(
    similar: np.ndarray,
    size: int,
    n_kind: int,
    seed: int,
    restarts: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """plain mse first, then predicted"""
    best = ([], [])
    best_score = (-1, -1)
    for restart in range(restarts):
        rng = np.random.default_rng(seed + restart)
        used = np.zeros(len(similar), dtype=bool)
        mse = _greedy(similar, used, size, n_kind, True, rng)
        for batch in mse:
            used[batch] = True
        predicted = _greedy(similar, used, size, n_kind, False, rng)
        score = (min(len(mse), len(predicted)), len(mse) + len(predicted))
        if score > best_score:
            best, best_score = (mse, predicted), score
    return best


def _batch_labels(similar: np.ndarray, batch: Sequence[int]) -> tuple[int, int]:
    """Cross-pair counts; the matrix is symmetric, so count one triangle only"""
    block = similar[np.ix_(batch, batch)]
    upper = np.triu_indices(len(batch), k=1)
    n_similar = int(block[upper].sum())
    return n_similar, len(upper[0]) - n_similar


def _batch_frame(
    batches: list[list[int]],
    kinds: list[str] | None,
    similar: np.ndarray,
) -> pd.DataFrame:
    counts = [_batch_labels(similar, batch) for batch in batches]
    frame = pd.DataFrame(
        {
            "batch": np.arange(len(batches), dtype=np.int32),
            "lesions": [list(map(int, batch)) for batch in batches],
            "n_similar": np.array([c[0] for c in counts], dtype=np.int32),
            "n_diff": np.array([c[1] for c in counts], dtype=np.int32),
        }
    )
    if kinds is not None:
        frame["kind"] = pd.Categorical(kinds, categories=["mse", "predicted"])
    return frame


def build_batches(
    pairs: pd.DataFrame,
    n_lesions: int,
    lesions_per_batch: int = 14,
    seed: int = 123,
    policy: str = "random",
    restarts: int = 4,
) -> pd.DataFrame:
    """Which lesions share a batch, and each batch's kind under `pure`/`interleave`

    `interleave` makes `kind` a property of the batch's pair set: every lesion is served
    once alone (`mse`, only within-lesion pairs exist) and once inside its group of
    `lesions_per_batch` (`predicted`, only cross-lesion pairs exist).
    """
    if lesions_per_batch < 2:
        raise ValueError(
            f"lesions_per_batch must be 2 or more, got {lesions_per_batch}"
        )
    n_batches = n_lesions // lesions_per_batch
    if n_batches < 2:
        raise ValueError(
            f"{n_lesions} lesions at {lesions_per_batch} per batch give {n_batches} "
            "batch(es): need at least 2"
        )
    similar = _similar_matrix(pairs, n_lesions)

    if policy == "random":
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_lesions)
        batches = [
            order[i * lesions_per_batch : (i + 1) * lesions_per_batch].tolist()
            for i in range(n_batches)
        ]
        return _batch_frame(batches, None, similar)

    if policy == "interleave":
        rng = np.random.default_rng(seed)
        order = rng.permutation(n_lesions).tolist()
        batches, kinds = [], []
        for start in range(0, n_lesions, lesions_per_batch):
            group = order[start : start + lesions_per_batch]
            for lesion in group:
                batches.append([lesion])  # alone: only same-lesion pairs exist
                kinds.append("mse")
            if len(group) > 1:
                batches.append(group)  # together: only cross-lesion pairs exist
                kinds.append("predicted")
        return _batch_frame(batches, kinds, similar)

    if policy != "pure":
        raise ValueError(
            f"policy must be 'random', 'pure' or 'interleave', got {policy!r}"
        )
    if not similar.any():
        raise ValueError(
            "no similar pair exists, so no mse batch can be packed: the class column "
            "has no below-floor pair"
        )

    size = lesions_per_batch

    def pack_at() -> tuple[list[list[int]], list[list[int]], int]:
        # the target is re-derived from `size`: a smaller batch fits more of them
        want = (n_lesions // size) // 2
        mse, predicted = _pack(similar, size, want, seed, restarts)
        return mse, predicted, want - min(len(mse), len(predicted))

    mse, predicted, short = pack_at()
    while short > 2 and size - 1 >= MIN_SIZE:
        # a kind that is badly short is worth a smaller batch; 1-2 short is not
        size -= 1
        mse, predicted, short = pack_at()
    if short > 2:
        raise ValueError(
            f"pure packing came {short} batches short at every size from "
            f"{lesions_per_batch} down to {MIN_SIZE}; got {len(mse)} mse and "
            f"{len(predicted)} predicted: a lower --min-delta-rms-percentile "
            f"makes more similar pairs"
        )
    if short:
        print(f"pure packing is {short} batch(es) short of {lesions_per_batch}/batch")

    # alternate, then run out the longer kind: every packed batch is kept
    batches, kinds = [], []
    for i in range(max(len(mse), len(predicted))):
        if i < len(mse):
            batches.append(mse[i])
            kinds.append("mse")
        if i < len(predicted):
            batches.append(predicted[i])
            kinds.append("predicted")
    frame = _batch_frame(batches, kinds, similar)
    frame["purity"] = np.float32(1.0)  # every pair in a pure batch carries its kind
    return frame


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--lesions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lesions-per-batch", type=int, default=14)
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--policy", choices=["random", "pure", "interleave"], default="random"
    )
    parser.add_argument("--restarts", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    meta = read_schema_meta(args.pairs, PAIRS_KEY)
    pairs = pq.read_table(args.pairs, columns=["a", "b", "rms_z", "class"]).to_pandas()
    uuids = [str(row.uuid) for row in load_lesion_table(args.lesions)]

    floor = float(np.quantile(pairs["rms_z"].to_numpy(), meta["percentile"] / 100.0))
    if not np.isclose(floor, meta["floor"], rtol=1e-5, atol=1e-6):
        raise ValueError(
            f"{args.pairs.name}: rms_z quantile at p{meta['percentile']} is "
            f"{floor:.6f} but the metadata records floor {meta['floor']:.6f}"
        )
    if meta["n_lesions"] != len(uuids):
        raise ValueError(
            f"{args.pairs.name} was built for {meta['n_lesions']} lesions but "
            f"{args.lesions.name} holds {len(uuids)}"
        )

    batches = build_batches(
        pairs,
        len(uuids),
        lesions_per_batch=args.lesions_per_batch,
        seed=args.seed,
        policy=args.policy,
        restarts=args.restarts,
    )
    positions = batches["lesions"].map(lambda batch: [uuids[i] for i in batch])
    batches = batches.assign(lesions=positions)

    n_placed = int(batches["lesions"].map(len).sum())
    covered = {lesion for batch in batches["lesions"] for lesion in batch}
    print(f"{len(batches)} batches of {n_placed / len(batches):.1f} lesion placements")
    print(
        f"n_similar {batches['n_similar'].mean():.1f} / n_diff "
        f"{batches['n_diff'].mean():.1f} per batch"
    )
    if "kind" in batches:
        print(batches["kind"].value_counts().to_string())
    print(f"n_uncovered {len(uuids) - len(covered)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table = record_batch_meta(
        batches,
        policy=args.policy,
        min_delta_rms=meta["floor"],
        percentile=meta["percentile"],
        lesions_per_batch=args.lesions_per_batch,
        views=args.views,
        seed=args.seed,
        n_lesions=len(uuids),
        n_similar=int(batches["n_similar"].sum()),
        n_diff=int(batches["n_diff"].sum()),
        n_uncovered=len(uuids) - len(covered),
        n_mse=int((batches["kind"] == "mse").sum()) if "kind" in batches else 0,
        n_predicted=int((batches["kind"] == "predicted").sum())
        if "kind" in batches
        else 0,
        n_short=args.lesions_per_batch - int(batches["lesions"].map(len).max()),
    )
    pq.write_table(table, args.out, compression="zstd")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
