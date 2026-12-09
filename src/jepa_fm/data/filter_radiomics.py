import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import pandas as pd

MASK_OF_SUFFIX: dict[str, str] = {"1": "tumour", "2": "parenchymal", "3": "annular"}

_MASK_SUFFIX = re.compile(r"[_.]Mask[_.]([123])$")
_MASK_WORD = re.compile(r"mask[\s_.]*([123])$")

_FEATURE_COLUMNS = ("feature", "feature_name")
_MASK_COLUMNS = ("mask", "mask_type")


class FeatureRequest(NamedTuple):
    raw: str
    name: str
    mask: str | None
    rank: int


class Resolution(NamedTuple):
    kept: list[str]
    unmatched: list[FeatureRequest]
    skipped_by_mask: list[FeatureRequest]
    checked: int  # rows that survived the mask filter before the top-n cap


def normalise_feature_name(name: str) -> tuple[str, str | None]:
    """Drop a trailing ``_Mask_<k>`` / ``.Mask.<k>`` suffix.
    Replace every ``.`` with ``-``"""
    mask = None
    suffix = _MASK_SUFFIX.search(name)
    if suffix:
        mask = MASK_OF_SUFFIX[suffix.group(1)]
        name = name[: suffix.start()]

    return name.replace(".", "-"), mask


def _mask_type(value: str | int | float | None) -> str | None:
    if bool(pd.isna(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if text in MASK_OF_SUFFIX:
        return MASK_OF_SUFFIX[text]
    code = _MASK_WORD.search(text.lower())
    if code:
        return MASK_OF_SUFFIX[code.group(1)]
    return text.lower() or None


def read_feature_list(path: Path) -> list[FeatureRequest]:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    column = next((col for col in _FEATURE_COLUMNS if col in frame.columns), None)
    if column is None:
        raise SystemExit(
            f"{path.name}: no feature column, expected 'feature' or 'feature_name'; "
            f"found {sorted(frame.columns)}"
        )

    ranks = frame["rank"] if "rank" in frame.columns else range(len(frame))
    mask_column = next((col for col in _MASK_COLUMNS if col in frame.columns), None)
    masks = frame[mask_column] if mask_column is not None else [None] * len(frame)

    requests = []
    for rank, raw, mask in zip(ranks, frame[column], masks):
        name, suffix_mask = normalise_feature_name(str(raw).strip())
        requests.append(
            FeatureRequest(
                raw=str(raw),
                name=name,
                mask=suffix_mask or _mask_type(mask),
                rank=int(rank),
            )
        )
    return sorted(requests, key=lambda request: request.rank)


def resolve(
    requests: Sequence[FeatureRequest],
    columns: Sequence[str],
    mask: str,
    n: int | None = None,
) -> Resolution:
    requested = [request for request in requests if request.mask == mask]
    if not requested:
        masks = sorted({request.mask for request in requests if request.mask})
        raise SystemExit(f"no rows with mask {mask!r}; the feature list has {masks}")

    repeats = [name for name, count in Counter(r.name for r in requested).items() if count > 1]
    if repeats:
        raise SystemExit(f"feature list repeats {', '.join(repeats)}")

    available = set(columns)
    unmatched = [request for request in requested if request.name not in available]
    matched = [request.name for request in requested if request.name in available]
    return Resolution(
        kept=matched[:n],
        unmatched=unmatched,
        skipped_by_mask=[request for request in requests if request.mask != mask],
        checked=len(requested),
    )
