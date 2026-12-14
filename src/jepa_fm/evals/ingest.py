from pathlib import Path
from typing import cast

import pandas as pd

from jepa_fm.data.downstream import prepare_frame
from jepa_fm.evals.tasks import DatasetSpec, Endpoint

MATCH_COLUMN = "_match_id"


def load_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".csv", ".csv.gz")):
        # the parquet keeps patient_id as text, a csv of digit-only ids would come
        # back as int64 and the join would refuse str against int64
        frame = pd.read_csv(path, dtype={"patient_id": "object"})
    elif name.endswith(".parquet"):
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"{path}: unsupported table format, use csv, csv.gz or parquet")
    if "node_id" not in frame.columns and "uuid" in frame.columns:
        frame["node_id"] = frame["uuid"]
    return frame


def check_join(
    frame: pd.DataFrame, labels: pd.DataFrame, spec: DatasetSpec
) -> tuple[str, str]:
    join = spec.join
    if join is None:
        raise ValueError(f"{spec.name}: a labels file needs a join key")
    meta_key, label_key = join
    for table, key in ((frame, meta_key), (labels, label_key)):
        if key not in table.columns:
            raise ValueError(f"{spec.name}: join column {key!r} is not in the table")
    if labels[label_key].duplicated().any():
        raise ValueError(
            f"{spec.name}: join key {label_key!r} must be unique in the labels file"
        )
    if bool(labels[label_key].isna().any() or frame[meta_key].isna().any()):
        raise ValueError(f"{spec.name}: join key {join!r} has null values")
    if shared := (set(frame.columns) & set(labels.columns)) - set(join):
        raise ValueError(
            f"{spec.name}: column(s) {sorted(shared)} are in both files; "
            f"rename one of them or join on it"
        )
    return join


def match_key(values: pd.Series) -> pd.Series:
    """Canonical join key: text, with zero padding dropped from digit-only ids.

    The parquet keeps the ids the metadata writes, a csv of digit-only ids comes
    back as int64 and loses any padding, so only the matching is normalised and the
    frame keeps the metadata-side value.
    """
    text = values.astype(str).str.strip()
    return text.str.replace(r"^0+(?=\d)", "", regex=True)


def group_column(spec: DatasetSpec, frame: pd.DataFrame) -> str:
    if "group" in frame.columns:
        return "group"
    if spec.group is not None and spec.group in frame.columns:
        return spec.group
    if spec.join:
        return spec.join[0]
    if "node_id" in frame.columns:
        return "node_id"
    raise ValueError(f"{spec.name}: no group column in the meta file")


def labelled_rows(frame: pd.DataFrame, endpoint: Endpoint) -> pd.Series:
    """Rows the endpoint has a label for: one combined table has holes per endpoint."""
    return frame.reindex(columns=list(endpoint.target_columns)).notna().all(axis=1)


def build_frame(spec: DatasetSpec, endpoint: Endpoint) -> pd.DataFrame:
    meta = load_table(spec.meta_file)
    frame = prepare_frame(meta, spec.name)
    if spec.labels_file is not None:
        labels = load_table(spec.labels_file)
        meta_key, label_key = check_join(frame, labels, spec)
        meta_keys = match_key(cast(pd.Series, frame[meta_key]))
        label_keys = match_key(cast(pd.Series, labels[label_key]))
        unmatched = int((~label_keys.isin(set(meta_keys))).sum())
        dropped = int((~meta_keys.isin(set(label_keys))).sum())
        print(f"{spec.name}: dropped {dropped} image rows with no label row")
        print(f"{spec.name}: {unmatched} label rows have no image row")
        labels = labels.assign(**{MATCH_COLUMN: label_keys})
        if label_key == meta_key:  # keep the metadata-side id, not the label copy
            labels = labels.drop(columns=label_key)
        frame = (
            frame.assign(**{MATCH_COLUMN: meta_keys})
            .merge(labels, on=MATCH_COLUMN, how="inner")
            .drop(columns=MATCH_COLUMN)
        )

    if spec.labels_file is not None:
        frame = frame.loc[labelled_rows(frame, endpoint)]

    encoded = endpoint.encode(frame)
    missing = [col for col in endpoint.target_columns if col not in encoded.columns]
    if missing:
        raise ValueError(f"{spec.name}: endpoint produced no column(s) {missing}")
    groups = group_column(spec, encoded)
    if bool(encoded[groups].isna().any()):
        raise ValueError(f"{spec.name}: group column {groups!r} has null values")
    encoded["dataset"] = spec.name
    encoded["group"] = encoded[groups].astype(str)
    return encoded
