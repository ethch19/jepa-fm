from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from jepa_fm.evals.splits import Assignment, draw_split, rerandomised_split
from jepa_fm.evals.tasks import Endpoint

DEFAULT_BALANCE: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchConfig:
    n_trials: int = 0
    seed: int = 123
    metric: str | None = None
    n_candidates: int = 1
    val_fraction: float = 0.2
    n_tries: int = 200
    smd_tolerance: float = 0.1
    exact_strata: tuple[str, ...] = ()
    categorical_max_levels: int = 10
    max_trials_total: int | None = None


_SEARCH_KEYS = set(SearchConfig.__dataclass_fields__)


def parse_search(value: Mapping[str, Any] | SearchConfig | None) -> SearchConfig:
    if value is None:
        return SearchConfig()
    if isinstance(value, SearchConfig):
        return value
    unknown = set(value) - _SEARCH_KEYS
    if unknown:
        raise ValueError(f"unknown search key(s) {sorted(unknown)}; use {sorted(_SEARCH_KEYS)}")
    known = {key: val for key, val in value.items() if val is not None}
    if "exact_strata" in known:
        known["exact_strata"] = tuple(known["exact_strata"])
    return SearchConfig(**known)


def parse_space(
    params: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Plain YAML values -> optuna distributions (list/dict) plus fixed scalars."""
    space: dict[str, dict[str, Any]] = {}
    fixed: dict[str, Any] = {}
    for key in sorted(params):
        value = params[key]
        if isinstance(value, Mapping):
            kind = value.get("type")
            if kind == "categorical":
                choices = list(value.get("choices", []))
                if not choices:
                    raise ValueError(f"{key}: categorical space needs non-empty choices")
                space[key] = {"type": "categorical", "choices": choices}
            elif kind in {"int", "float"}:
                if "low" not in value or "high" not in value:
                    raise ValueError(f"{key}: {kind} space needs low and high")
                spec: dict[str, Any] = {
                    "type": kind,
                    "low": value["low"],
                    "high": value["high"],
                }
                for option in ("log", "step"):
                    if value.get(option) is not None:
                        spec[option] = value[option]
                space[key] = spec
            else:
                raise ValueError(f"{key}: unknown space type {kind!r}")
        elif isinstance(value, (list, tuple)):
            choices = list(value)
            if not choices:
                raise ValueError(f"{key}: empty choice list")
            space[key] = {"type": "categorical", "choices": choices}
        else:
            fixed[key] = value
    return space, fixed


def suggest_params(
    trial: optuna.Trial, space: Mapping[str, Mapping[str, Any]], fixed: Mapping[str, Any]
) -> dict[str, Any]:
    params = dict(fixed)
    for key in sorted(space):
        spec = space[key]
        kind = spec["type"]
        if kind == "categorical":
            params[key] = trial.suggest_categorical(key, spec["choices"])
        elif kind == "int":
            params[key] = trial.suggest_int(
                key,
                int(spec["low"]),
                int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        else:
            params[key] = trial.suggest_float(
                key,
                float(spec["low"]),
                float(spec["high"]),
                step=spec.get("step"),
                log=bool(spec.get("log", False)),
            )
    return params


def candidate_splits(
    frame: pd.DataFrame,
    *,
    endpoint: Endpoint,
    cfg: SearchConfig,
    balance_columns: Sequence[str] = DEFAULT_BALANCE,
) -> list[Assignment]:
    """Deterministic list of group-safe train/val assignments for split search."""
    n_candidates = max(1, int(cfg.n_candidates))
    candidates: list[Assignment] = []
    seen: set[bytes] = set()
    attempt = 0
    while len(candidates) < n_candidates:
        if attempt > n_candidates * 20 + 20:
            raise ValueError(
                f"could only draw {len(candidates)} distinct candidate splits of {n_candidates}"
            )
        seed = cfg.seed + attempt * 7919
        attempt += 1
        if n_candidates == 1 and attempt == 1:
            assignment = rerandomised_split(
                frame,
                endpoint=endpoint,
                balance_columns=balance_columns,
                val_fraction=cfg.val_fraction,
                seed=cfg.seed,
                n_tries=cfg.n_tries,
                tolerance=cfg.smd_tolerance,
                exact_strata=cfg.exact_strata,
                categorical_max_levels=cfg.categorical_max_levels,
            )
        else:
            split = draw_split(
                frame,
                endpoint=endpoint,
                val_fraction=cfg.val_fraction,
                seed=seed,
                draw=1,
                exact_strata=cfg.exact_strata,
            )
            assignment = Assignment(split, 1)
        key = np.asarray(assignment.split, dtype="U5").tobytes()
        if (assignment.split == "val").sum() < 1 or key in seen:
            continue
        seen.add(key)
        candidates.append(assignment)
    return candidates


def tune(
    *,
    space: Mapping[str, Mapping[str, Any]],
    fixed: Mapping[str, Any],
    candidates: Sequence[Assignment],
    fit_on_split: Callable[[int, dict[str, Any]], float],
    n_trials: int,
    seed: int,
    metric: str,
    split_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Joint Optuna search over candidate split index and flattened params."""
    choices = list(range(len(candidates))) if split_indices is None else list(split_indices)
    if not choices:
        raise ValueError("tune needs at least one candidate split")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    def objective(trial: optuna.Trial) -> float:
        split_index = int(trial.suggest_categorical("split_index", choices))
        params = suggest_params(trial, space, fixed)
        try:
            return float(fit_on_split(split_index, params))
        except Exception as exc:  # noqa: BLE001 - a bad trial is recorded, not fatal
            trial.set_user_attr("error", " ".join(str(exc).split()))
            return float("-inf")

    study.optimize(objective, n_trials=max(1, int(n_trials)))
    trials = pd.DataFrame(
        [
            {
                "number": trial.number,
                "split_index": int(trial.params.get("split_index", -1)),
                "value": trial.value,
                "state": trial.state.name,
                "params": {
                    key: value
                    for key, value in trial.params.items()
                    if key != "split_index"
                },
                "error": trial.user_attrs.get("error"),
            }
            for trial in study.trials
        ]
    )
    best = study.best_trial
    best_params = {
        key: value for key, value in best.params.items() if key != "split_index"
    }
    return {
        "best_params": best_params,
        "best_split_index": int(best.params["split_index"]),
        "best_value": float(best.value),
        "trials": trials,
        "metric": metric,
        "n_trials": len(study.trials),
        "seed": seed,
    }


def write_search_meta(
    splits_dir: Path,
    task_name: str,
    search: Mapping[str, Any],
    split_frame: pd.DataFrame | None = None,
) -> Path:
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        key: value
        for key, value in search.items()
        if key not in {"trials_frame", "split"}
    }
    if "trials_frame" in search:
        payload["trials"] = search["trials_frame"].to_dict(orient="records")
    path = splits_dir / f"{task_name}.search.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    if split_frame is not None:
        split_frame.to_parquet(splits_dir / f"{task_name}.parquet", index=False)
    return path
