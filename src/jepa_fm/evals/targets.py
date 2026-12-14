from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from jepa_fm.evals.tasks import Endpoint, EndpointKind


@dataclass(frozen=True)
class Target:
    """Encoded data to be used for model training"""

    kind: EndpointKind
    y: np.ndarray | None = None
    event: np.ndarray | None = None
    time: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", EndpointKind(self.kind))
        if self.kind is EndpointKind.SURVIVAL:
            if self.y is not None or self.event is None or self.time is None:
                raise ValueError("survival target carries event and time, not a label vector")
        elif self.y is None or self.event is not None or self.time is not None:
            raise ValueError(f"{self.kind} target carries a label vector only")

    def label_vector(self) -> np.ndarray:
        """The outcome of one row: its class id, or its event indicator for survival."""
        return cast(np.ndarray, self.y if self.y is not None else self.event)

    @property
    def n_classes(self) -> int:
        return 0 if self.kind is EndpointKind.SURVIVAL else int(self.label_vector().max()) + 1

    @property
    def n_rows(self) -> int:
        return int(self.label_vector().shape[0])


def _column(frame: pd.DataFrame, name: str, kind: EndpointKind) -> np.ndarray:
    if name not in frame.columns:
        raise ValueError(f"{kind.value} target column {name!r} is not in the frame")
    return cast(pd.Series, frame[name]).to_numpy()


def target_from_frame(frame: pd.DataFrame, endpoint: Endpoint) -> Target:
    if endpoint.kind is EndpointKind.SURVIVAL:
        event = _column(frame, endpoint.target_columns[0], endpoint.kind).astype(np.int64)
        time = _column(frame, endpoint.target_columns[1], endpoint.kind).astype(np.float64)
        return Target(endpoint.kind, event=event, time=time)
    labels = _column(frame, endpoint.target_columns[0], endpoint.kind)
    return Target(endpoint.kind, labels.astype(np.int64))


def structured_survival(target: Target) -> np.ndarray:
    if target.event is None or target.time is None:
        raise ValueError(f"{target.kind} target has no event/time columns")
    structured = np.empty(target.n_rows, dtype=[("event", bool), ("time", np.float64)])
    structured["event"] = target.event.astype(bool)
    structured["time"] = target.time
    return structured


def subset(target: Target, mask: np.ndarray) -> Target:
    return Target(
        target.kind,
        target.y[mask] if target.y is not None else None,
        event=None if target.event is None else target.event[mask],
        time=None if target.time is None else target.time[mask],
    )


def _stacked(columns: Sequence[np.ndarray | None]) -> np.ndarray | None:
    if any(column is None for column in columns):
        return None
    return np.concatenate(cast("Sequence[np.ndarray]", columns))


def concat(targets: Sequence[Target]) -> Target:
    kinds = {target.kind for target in targets}
    if not kinds:
        raise ValueError("concat needs at least one target")
    if len(kinds) > 1:
        found = sorted(kind.value for kind in kinds)
        raise ValueError(f"cannot concat targets of mixed kind: {found}")
    return Target(
        kinds.pop(),
        _stacked([target.y for target in targets]),
        event=_stacked([target.event for target in targets]),
        time=_stacked([target.time for target in targets]),
    )
