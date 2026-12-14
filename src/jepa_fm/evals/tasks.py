from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import math
from numbers import Number
from pathlib import Path
from typing import ClassVar, SupportsFloat, cast

import pandas as pd
from omegaconf import OmegaConf


class EndpointKind(StrEnum):
    BINARY = "binary"
    MULTICLASS = "multiclass"
    SURVIVAL = "survival"


class TimeUnit(StrEnum):
    DAYS = "days"
    MONTHS = "months"
    YEARS = "years"


def canonical_label(value: object) -> str | float:
    null = value is None or value is pd.NA or value is pd.NaT
    if null or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"label value {value!r} is null")
    if isinstance(value, Number):
        return float(cast("SupportsFloat", value))
    return str(value).strip()


class Endpoint(ABC):
    """Config/Schema parsed from task yaml. Not used directly by models"""
    kind: ClassVar[EndpointKind]

    @property
    @abstractmethod
    def target_columns(self) -> tuple[str, ...]:
        """Columns to encode, aka endpoints"""

    @property
    @abstractmethod
    def n_classes(self) -> int:
        """Number of classes"""

    @abstractmethod
    def encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Maps canonical labels into numbers"""


@dataclass(frozen=True)
class LabelEndpoint(Endpoint):
    """Categorical endpoint"""

    label_column: str
    mapping: Mapping[int, tuple[object, ...]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label_column, str) or not self.label_column:
            raise ValueError(
                f"endpoint label_column must be a column name, got {self.label_column!r}"
            )
        if self.mapping is None:
            return
        keys = set(self.mapping)
        if keys != set(range(len(keys))):
            raise ValueError(
                f"endpoint mapping keys must be 0..{len(keys) - 1}, got {sorted(keys, key=str)}"
            )
        owner: dict[object, int] = {}
        for label, values in self.mapping.items():
            if not values:
                raise ValueError(f"endpoint mapping for label {label} is empty")
            for value in values:
                if (other := owner.setdefault(value, label)) != label:
                    raise ValueError(
                        f"endpoint mapping values must be disjoint: {value!r} is in "
                        f"labels {other} and {label}"
                    )

    @property
    def target_columns(self) -> tuple[str, ...]:
        return (self.label_column,)

    def encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.label_column not in frame.columns:
            raise ValueError(
                f"endpoint label column {self.label_column!r} is not in the frame"
            )
        raw = cast(pd.Series, frame[self.label_column])
        if (nulls := int(raw.isna().sum())) > 0:
            raise ValueError(f"{self.label_column}: {nulls} null label value(s)")
        labels = (
            self._from_mapping(raw) if self.mapping is not None else self._from_column(raw)
        )
        encoded = frame.copy()
        encoded[self.label_column] = pd.Series(labels, index=frame.index, dtype="int64")
        return encoded

    def _from_mapping(self, raw: pd.Series) -> list[int]:
        mapping = cast("Mapping[int, tuple[object, ...]]", self.mapping)
        lookup = {
            canonical_label(value): label
            for label, values in mapping.items()
            for value in values
        }
        labels = []
        for value in raw:
            key = canonical_label(value)
            if key not in lookup:
                raise ValueError(
                    f"{self.label_column}: value {value!r} is not in the endpoint mapping"
                )
            labels.append(lookup[key])
        return labels

    def _from_column(self, raw: pd.Series) -> list[int]:
        if pd.api.types.is_bool_dtype(raw) or not pd.api.types.is_numeric_dtype(raw):
            raise ValueError(
                f"{self.label_column} must hold integer class ids without a mapping, "
                f"got dtype {raw.dtype}"
            )
        if (raw % 1 != 0).any():
            raise ValueError(f"{self.label_column}: labels must be integers")
        labels = [int(value) for value in raw]
        found = set(labels)
        if min(found) < 0:
            raise ValueError(f"{self.label_column}: labels must be >= 0, got {min(found)}")
        n_classes = max(found) + 1
        if found != set(range(n_classes)):
            raise ValueError(
                f"{self.label_column}: labels must be contiguous 0..{n_classes - 1}, "
                f"got {sorted(found)}"
            )
        if self.n_classes and n_classes != self.n_classes:
            raise ValueError(
                f"{self.label_column}: found {n_classes} class(es), "
                f"the endpoint declares {self.n_classes}"
            )
        return labels


@dataclass(frozen=True)
class BinaryEndpoint(LabelEndpoint):
    kind: ClassVar[EndpointKind] = EndpointKind.BINARY

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mapping is not None and len(self.mapping) != 2:
            raise ValueError(
                f"a binary endpoint declares exactly 2 classes, got {len(self.mapping)}"
            )

    @property
    def n_classes(self) -> int:
        return 2


@dataclass(frozen=True)
class MulticlassEndpoint(LabelEndpoint):
    kind: ClassVar[EndpointKind] = EndpointKind.MULTICLASS

    @property
    def n_classes(self) -> int:
        return len(self.mapping) if self.mapping is not None else 0


@dataclass(frozen=True)
class SurvivalEndpoint(Endpoint):
    kind: ClassVar[EndpointKind] = EndpointKind.SURVIVAL

    time_column: str
    event_column: str
    time_unit: TimeUnit = TimeUnit.DAYS

    def __post_init__(self) -> None:
        TimeUnit(self.time_unit)

    @property
    def target_columns(self) -> tuple[str, ...]:
        return (self.event_column, self.time_column)

    @property
    def n_classes(self) -> int:
        return 0 # survival has no classes

    def encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [
            column
            for column in (self.time_column, self.event_column)
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(f"survival endpoint column(s) missing from the frame: {missing}")
        time = cast(pd.Series, frame[self.time_column])
        event = cast(pd.Series, frame[self.event_column])
        for column in (time, event):
            if (nulls := int(column.isna().sum())) > 0:
                raise ValueError(f"{column.name}: {nulls} null value(s)")
        for column in (time, event):
            if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
                raise ValueError(f"{column.name} must be numeric, got dtype {column.dtype}")
        if (time <= 0).any():
            raise ValueError(
                f"{self.time_column}: survival time must be positive, found {time.min()}"
            )
        events = set(event.tolist())
        if events - {0, 1}:
            raise ValueError(
                f"{self.event_column}: event must be 0 or 1, found {sorted(events - {0, 1})}"
            )
        encoded = frame.copy()
        encoded[self.event_column] = pd.Series(
            [int(value) for value in event], index=frame.index, dtype="int64"
        )
        encoded[self.time_column] = pd.Series(
            [float(value) for value in time], index=frame.index, dtype="float64"
        )
        return encoded


ENDPOINT_KEYS: dict[EndpointKind, frozenset[str]] = {
    EndpointKind.BINARY: frozenset({"kind", "label_column", "mapping"}),
    EndpointKind.MULTICLASS: frozenset({"kind", "label_column", "mapping"}),
    EndpointKind.SURVIVAL: frozenset({"kind", "time_column", "event_column", "time_unit"}),
}

REQUIRED_ENDPOINT_KEYS: dict[EndpointKind, frozenset[str]] = {
    EndpointKind.BINARY: frozenset({"label_column"}),
    EndpointKind.MULTICLASS: frozenset({"label_column"}),
    EndpointKind.SURVIVAL: frozenset({"time_column", "event_column"}),
}


def parse_mapping(raw: object) -> dict[int, tuple[object, ...]] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"endpoint mapping must be a mapping, got {raw!r}")
    mapping: dict[int, tuple[object, ...]] = {}
    for key, values in raw.items():
        label = as_int(key, what="endpoint mapping key")
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple, set)):
            values = (values,)
        mapping[label] = tuple(values)
    return mapping


def parse_time_unit(raw: object) -> TimeUnit:
    try:
        return TimeUnit(raw)
    except ValueError:
        allowed = sorted(member.value for member in TimeUnit)
        raise ValueError(f"unknown time_unit {raw!r}; use one of {allowed}") from None


def parse_endpoint(raw: Mapping[str, object]) -> Endpoint:
    values = dict(raw)
    if "kind" not in values:
        raise ValueError("endpoint is missing key 'kind'")
    try:
        kind = EndpointKind(values["kind"])
    except ValueError:
        allowed = sorted(member.value for member in EndpointKind)
        raise ValueError(
            f"unknown endpoint kind {values['kind']!r}; use one of {allowed}"
        ) from None
    allowed_keys = ENDPOINT_KEYS[kind]
    if unknown := set(values) - allowed_keys - {"kind"}:
        raise ValueError(
            f"endpoint has unknown key(s) {sorted(unknown)}; "
            f"{kind.value} takes {sorted(allowed_keys - {'kind'})}"
        )
    if missing := REQUIRED_ENDPOINT_KEYS[kind] - set(values):
        raise ValueError(f"{kind.value} endpoint is missing key(s) {sorted(missing)}")

    if kind is EndpointKind.SURVIVAL:
        return SurvivalEndpoint(
            time_column=str(values["time_column"]),
            event_column=str(values["event_column"]),
            time_unit=parse_time_unit(values.get("time_unit", TimeUnit.DAYS)),
        )
    endpoint_class = (
        BinaryEndpoint if kind is EndpointKind.BINARY else MulticlassEndpoint
    )
    return endpoint_class(
        label_column=str(values["label_column"]),
        mapping=parse_mapping(values.get("mapping")),
    )


class DatasetRole(StrEnum):
    POOLED = "pooled" # splits further into train/val
    EXTERNAL = "external" # only used as test


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    role: DatasetRole
    meta_file: Path
    labels_file: Path | None = None
    join: tuple[str, str] | None = None
    group: str | None = None
    balance: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskSpec:
    name: str
    endpoint: Endpoint
    datasets: tuple[DatasetSpec, ...]
    val_fraction: float = 0.2
    seed: int = 123
    smd_tolerance: float = 0.1
    n_tries: int = 200
    categorical_max_levels: int = 10
    exact_strata: tuple[str, ...] = ()
    cache: bool = True

    @property
    def pooled_datasets(self) -> tuple[DatasetSpec, ...]:
        return tuple(ds for ds in self.datasets if ds.role is DatasetRole.POOLED)

    @property
    def external_datasets(self) -> tuple[DatasetSpec, ...]:
        return tuple(ds for ds in self.datasets if ds.role is DatasetRole.EXTERNAL)


DEFAULT_TASK_KEYS = frozenset(
    {
        "name",
        "endpoint",
        "datasets",
        "val_fraction",
        "seed",
        "smd_tolerance",
        "n_tries",
        "categorical_max_levels",
        "exact_strata",
        "cache",
    }
)

DEFAULT_DATASET_KEYS = frozenset(
    {"name", "role", "meta_file", "labels_file", "join", "group", "balance"}
)


def resolved_path(raw: object, base_dir: Path, *, what: str) -> Path:
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise ValueError(f"{what} not found at {path}")
    return path


def str_tuple(raw: object, *, what: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{what} must be a list of column names, got {raw!r}")
    return tuple(str(value) for value in raw)


def as_float(raw: object, *, what: str) -> float:
    if isinstance(raw, (int, float, str)):
        try:
            return float(raw)
        except ValueError:
            pass
    raise ValueError(f"{what} must be a number, got {raw!r}")


def as_int(raw: object, *, what: str) -> int:
    if isinstance(raw, (int, float, str)):
        try:
            return int(raw)
        except ValueError:
            pass
    raise ValueError(f"{what} must be an integer, got {raw!r}")


def parse_dataset(raw: object, base_dir: Path) -> DatasetSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"a dataset must be a mapping, got {raw!r}")
    values = dict(raw)
    name = str(values.get("name", ""))
    if not name:
        raise ValueError("every dataset needs a name")
    if unknown := set(values) - DEFAULT_DATASET_KEYS:
        raise ValueError(
            f"dataset {name!r} has unknown key(s) {sorted(unknown)}; "
            f"use a subset of {sorted(DEFAULT_DATASET_KEYS)}"
        )
    role = values.get("role")
    try:
        role = DatasetRole(role)
    except ValueError:
        allowed = sorted(member.value for member in DatasetRole)
        raise ValueError(
            f"dataset {name!r}: role must be one of {allowed}, got {role!r}"
        ) from None
    if "meta_file" not in values:
        raise ValueError(f"dataset {name!r} is missing key 'meta_file'")
    meta_file = resolved_path(
        values["meta_file"], base_dir, what=f"dataset {name!r}: meta_file"
    )
    labels_file = (
        resolved_path(values["labels_file"], base_dir, what=f"dataset {name!r}: labels_file")
        if values.get("labels_file")
        else None
    )
    join = str_tuple(values.get("join"), what=f"dataset {name!r}: join")
    if labels_file is not None and not join:
        raise ValueError(f"dataset {name!r}: join is required with labels_file")
    if labels_file is None and join:
        raise ValueError(f"dataset {name!r}: join is rejected without labels_file")
    if join and len(join) != 2:
        raise ValueError(
            f"dataset {name!r}: join must be [meta_column, labels_column], got {list(join)}"
        )
    group = values.get("group")
    if group is not None and not isinstance(group, str):
        raise ValueError(f"dataset {name!r}: group must be a column name, got {group!r}")
    return DatasetSpec(
        name=name,
        role=role,
        meta_file=meta_file,
        labels_file=labels_file,
        join=(join[0], join[1]) if join else None,
        group=group or (join[0] if join else "node_id"),
        balance=str_tuple(values.get("balance"), what=f"dataset {name!r}: balance"),
    )


def parse_task(raw: Mapping[str, object], name: str, base_dir: Path) -> TaskSpec:
    values = dict(raw)
    if unknown := set(values) - DEFAULT_TASK_KEYS:
        raise ValueError(
            f"task {name!r} has unknown key(s) {sorted(unknown)}; "
            f"use a subset of {sorted(DEFAULT_TASK_KEYS)}"
        )
    declared = str(values.get("name", ""))
    if declared != name:
        raise ValueError(
            f"task name {declared!r} must match the config file stem {name!r}"
        )
    if "endpoint" not in values or not isinstance(values["endpoint"], Mapping):
        raise ValueError(f"task {name!r}: endpoint must be a mapping")
    endpoint = parse_endpoint(values["endpoint"])
    raw_datasets = values.get("datasets") or []
    if isinstance(raw_datasets, (str, bytes)) or not isinstance(raw_datasets, Sequence):
        raise ValueError(f"task {name!r}: datasets must be a list")
    datasets = tuple(parse_dataset(entry, base_dir) for entry in raw_datasets)
    names = [ds.name for ds in datasets]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"task {name!r}: duplicate dataset name(s) {duplicates}")
    if not any(ds.role is DatasetRole.POOLED for ds in datasets):
        raise ValueError(
            f"task {name!r}: at least one dataset must have role 'pooled'"
        )
    val_fraction = as_float(values.get("val_fraction", 0.2), what=f"task {name!r}: val_fraction")
    if not 0 < val_fraction < 1:
        raise ValueError(f"task {name!r}: val_fraction must be in (0, 1), got {val_fraction}")
    smd_tolerance = as_float(
        values.get("smd_tolerance", 0.1), what=f"task {name!r}: smd_tolerance"
    )
    if smd_tolerance <= 0:
        raise ValueError(
            f"task {name!r}: smd_tolerance must be > 0, got {smd_tolerance}"
        )
    n_tries = as_int(values.get("n_tries", 200), what=f"task {name!r}: n_tries")
    if n_tries < 1:
        raise ValueError(f"task {name!r}: n_tries must be >= 1, got {n_tries}")
    categorical_max_levels = as_int(
        values.get("categorical_max_levels", 10),
        what=f"task {name!r}: categorical_max_levels",
    )
    if categorical_max_levels < 1:
        raise ValueError(
            f"task {name!r}: categorical_max_levels must be >= 1, got {categorical_max_levels}"
        )
    return TaskSpec(
        name=name,
        endpoint=endpoint,
        datasets=datasets,
        val_fraction=val_fraction,
        seed=as_int(values.get("seed", 123), what=f"task {name!r}: seed"),
        smd_tolerance=smd_tolerance,
        n_tries=n_tries,
        categorical_max_levels=categorical_max_levels,
        exact_strata=str_tuple(values.get("exact_strata"), what=f"task {name!r}: exact_strata"),
        cache=bool(values.get("cache", True)),
    )


def load_tasks(config_dir: Path, names: Sequence[str]) -> list[TaskSpec]:
    config_dir = Path(config_dir)
    available = sorted(path.stem for path in config_dir.glob("*.yaml"))
    tasks = []
    for name in names:
        path = config_dir / f"{name}.yaml"
        if not path.is_file():
            raise ValueError(
                f"no task file for {name!r} in {config_dir}; available: {available}"
            )
        raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: a task file must hold a mapping")
        tasks.append(parse_task(cast("Mapping[str, object]", raw), path.stem, config_dir))
    return tasks
