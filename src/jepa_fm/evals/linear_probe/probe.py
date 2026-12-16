from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from jepa_fm.evals.cohorts import Cohort, pooled
from jepa_fm.evals.evaluate import Scored, score_cohort, score_stage
from jepa_fm.evals.linear_probe.folds import fold_indices
from jepa_fm.evals.models import (
    SELECTION_METRIC,
    TARGET_KINDS,
    ModelKind,
    ProbeModel,
    make_model,
    score_metrics,
)
from jepa_fm.evals.selectors import Selector, make_selector
from jepa_fm.evals.stats import StatsConfig
from jepa_fm.evals.tasks import DatasetRole, EndpointKind, TaskSpec
from jepa_fm.evals.targets import Target, subset, target_from_frame
from jepa_fm.evals import tuning
from jepa_fm.runtime.config import EvalsConfig

_CV_ERRORS = (ValueError, TypeError, RuntimeError, ImportError, ArithmeticError)
SKIP_MODELS = "skip_models"  # reserved per-selector key, read here and not by the selectors


@dataclass
class ProbeConfig:
    cv_folds: int = 5
    var_eps: float = 1.0e-8
    max_survival_days: int = 1095
    km_split: str = "median"
    survival_max_features: int = 256
    fold_seed: int = 123
    only: list[str] = field(default_factory=list)
    max_features: int = 32
    selectors: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    survival_models: dict[str, dict[str, Any]] = field(default_factory=dict)
    search: dict[str, Any] | None = None
    stats: StatsConfig = field(default_factory=StatsConfig)


@dataclass(frozen=True)
class ProbeResult:
    frame: pd.DataFrame
    masks: pd.DataFrame
    fitted: dict[str, Selector]
    selected: tuple[str, str]
    dev: tuple[Target, np.ndarray]
    external: dict[str, tuple[Target, np.ndarray]]
    pooled: tuple[np.ndarray, Target]
    search: dict[str, Any] | None = None


def probe_config(evals: EvalsConfig) -> ProbeConfig | None:
    if not evals.enabled or evals.linear_probe is None:
        return None
    settings = dict(evals.linear_probe)
    if "stats" in settings:
        raise ValueError("stats: set the probe statistics at evals.stats, not under linear_probe")
    typed = OmegaConf.merge(OmegaConf.structured(ProbeConfig), settings)
    cfg = replace(
        cast(ProbeConfig, OmegaConf.to_object(typed)),
        stats=StatsConfig(**evals.stats),
    )
    for name, params in cfg.selectors.items():
        skipped_models(name, params)
    return cfg


def run_probe_task(
    task: TaskSpec,
    cohorts: Sequence[Cohort],
    cfg: ProbeConfig,
    models_dir: Path | None = None,
) -> ProbeResult:
    kind = task.endpoint.kind
    grid = model_pairs(cfg, kind)
    # skip_models is a probe-config key, so it never reaches the selector fits
    selectors = {
        name: {key: value for key, value in params.items() if key != SKIP_MODELS}
        for name, params in _restrict(cfg.selectors, cfg.only, 0).items()
        if name in grid
    }

    fit_x, fit_frame = pooled(cohorts, "train")
    if not len(fit_frame):
        raise ValueError(f"{task.name}: no pooled training rows to probe")
    fit_target = target_from_frame(fit_frame, task.endpoint)

    dev_x, dev_frame = _dev_rows(cohorts)
    dev_target = target_from_frame(dev_frame, task.endpoint)
    dev_labels = dev_target.label_vector()
    folds = fold_indices(dev_frame, dev_labels, cfg)
    point_stats = StatsConfig(n_boot=0, seed=cfg.stats.seed)
    search_cfg = tuning.parse_search(cfg.search)
    if search_cfg.n_trials > 0:
        return _run_search(
            task, cohorts, cfg, grid, selectors, dev_x, dev_frame, dev_target,
            search_cfg, point_stats, models_dir,
        )

    rows: list[dict[str, object]] = []
    masks: dict[tuple[str, str, int], np.ndarray] = {}
    oof = np.full(dev_target.n_rows, np.nan, dtype=np.float64)
    # selectors are deterministic given fold_seed, so fit each one once per fold and let
    # every model reuse the shared transform
    fold_fits = _fold_selectors(selectors, dev_x, dev_target, folds, cfg)
    for selector_name, models in grid.items():
        for model_name, model_params in models.items():
            for fold, (train, val) in enumerate(folds):
                reused = fold_fits[(selector_name, fold)]
                try:
                    if isinstance(reused, Exception):
                        raise reused
                    selector, keep = reused
                    model = _fit_model(
                        model_name, model_params, selector,
                        dev_x[train][:, keep], subset(dev_target, train), cfg,
                        f"[{task.name}] {selector_name}:{model_name} fold {fold}",
                    )
                except _CV_ERRORS as exc:
                    print(
                        f"[{task.name}] skipped {selector_name}:{model_name} "
                        f"fold {fold}: {_reason(exc)}"
                    )
                    continue
                width = selector.transform(dev_x[train][:, keep]).shape[1]
                masks[(selector_name, model_name, fold)] = _mask(
                    selector, keep, dev_x.shape[1], width
                )
                cohort = Cohort(
                    f"{selector_name}:{model_name}",
                    DatasetRole.POOLED,
                    cast(pd.DataFrame, dev_frame.loc[val]).reset_index(drop=True),
                    dev_x[val][:, keep],
                )
                metrics, _ = score_cohort(
                    task,
                    cohort,
                    lambda c, model=model, selector=selector: model.score(
                        selector.transform(c.features)
                    ),
                    point_stats,
                )
                oof[val] = model.score(selector.transform(dev_x[val][:, keep]))
                rows.append(
                    {
                        "task": task.name,
                        "stage": "cv",
                        "dataset": "pooled",
                        "fold": fold,
                        "selector": selector_name,
                        "model": model_name,
                        "selected": False,
                        **_reported_width(model, keep),
                        **metrics,
                    }
                )

    cv = pd.DataFrame(rows)
    if cv.empty:
        raise ValueError(
            f"{task.name}: no {kind.value} variant fits {sorted(_pairs(grid))}"
        )
    metric = SELECTION_METRIC[kind]
    means = cast(pd.Series, cv.groupby(["selector", "model"], sort=False)[metric].mean())
    selected = cast(tuple[str, str], means.idxmax())
    print(
        f"[{task.name}] selected {selected[0]}:{selected[1]} "
        f"(cv {metric} {means.loc[selected]:.3f})"
    )

    selector_name, model_name = selected
    try:
        selector, model, keep = _fit(
            selector_name, selectors[selector_name], model_name, grid[selector_name][model_name],
            fit_x, fit_target, cfg,
        )
    except _CV_ERRORS as exc:
        raise ValueError(
            f"{task.name}: the selected variant {selector_name}:{model_name} "
            f"does not fit the pooled training rows: {_reason(exc)}"
        ) from exc

    if models_dir is not None:
        from jepa_fm.evals.linear_probe.persist import save_probe_model

        save_probe_model(
            Path(models_dir) / task.name / f"{selector_name}_{model_name}.joblib",
            selector=selector,
            model=model,
            keep=keep,
            task=task.name,
            selector_name=selector_name,
            model_name=model_name,
            params={
                "selector": dict(selectors[selector_name]),
                "model": dict(grid[selector_name][model_name]),
            },
            var_eps=cfg.var_eps,
            design_columns=getattr(model, "design_columns", None),
        )
    scored: Scored = score_stage(
        task,
        cohorts,
        lambda c: model.score(selector.transform(c.features[:, keep])),
        cfg.stats,
        model=model_name,
        selector=selector_name,
        selected=True,
        extra=_reported_width(model, keep),
    )
    external = {name: pred for name, pred in scored.predictions.items() if name != "pooled"}
    if not external:
        print(f"[{task.name}] no external dataset declared; reporting cross-validation only")

    covered = ~np.isnan(oof)
    external_rows = cast(pd.DataFrame, scored.rows[scored.rows.stage == "external"])
    return ProbeResult(
        frame=pd.concat([cv, external_rows], ignore_index=True),
        masks=_mask_frame(masks),
        fitted=_fitted_selectors(selectors, fit_x, fit_target, cfg),
        selected=selected,
        dev=(subset(dev_target, covered), oof[covered]),
        external=external,
        pooled=(fit_x[:, _keep(fit_x, cfg.var_eps)], fit_target),
    )


def _baseline_params(space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministic starting point used only to rank candidate splits."""
    params: dict[str, Any] = {}
    for key in sorted(space):
        spec = space[key]
        if spec["type"] == "categorical":
            params[key] = spec["choices"][0]
        elif spec["type"] == "int":
            params[key] = int(spec["low"])
        else:
            params[key] = float(spec["low"])
    return params


def _run_search(
    task: TaskSpec,
    cohorts: Sequence[Cohort],
    cfg: ProbeConfig,
    grid: Mapping[str, Mapping[str, Mapping[str, object]]],
    selectors: Mapping[str, Mapping[str, object]],
    dev_x: np.ndarray,
    dev_frame: pd.DataFrame,
    dev_target: Target,
    search_cfg: tuning.SearchConfig,
    point_stats: StatsConfig,
    models_dir: Path | None,
) -> ProbeResult:
    from jepa_fm.evals.linear_probe.persist import save_probe_model

    kind = task.endpoint.kind
    metric = SELECTION_METRIC[kind]
    balance_columns = sorted(
        {column for spec in task.datasets for column in spec.balance}
    )
    candidates = tuning.candidate_splits(
        dev_frame,
        endpoint=task.endpoint,
        cfg=search_cfg,
        balance_columns=balance_columns,
    )
    variants = list(_pairs(grid))
    if (
        search_cfg.max_trials_total is not None
        and search_cfg.n_trials * len(variants) > search_cfg.max_trials_total
    ):
        raise ValueError(
            f"{task.name}: {search_cfg.n_trials} trials x {len(variants)} variants exceeds "
            f"max_trials_total {search_cfg.max_trials_total}; narrow `only` or lower n_trials"
        )

    def split_params(params: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        sp = {
            key[len("selector__"):]: value
            for key, value in params.items()
            if key.startswith("selector__")
        }
        mp = {
            key[len("model__"):]: value
            for key, value in params.items()
            if key.startswith("model__")
        }
        return sp, mp

    rows: list[dict[str, object]] = []
    variant_results: dict[tuple[str, str], dict[str, Any]] = {}
    for selector_name, models in grid.items():
        for model_name, model_params in models.items():
            flat = {f"selector__{k}": v for k, v in selectors[selector_name].items()}
            flat.update({f"model__{k}": v for k, v in model_params.items()})
            space, fixed = tuning.parse_space(flat)
            baseline = {**fixed, **_baseline_params(space)}

            def fit_on_split(
                split_index: int,
                params: dict[str, Any],
                selector_name: str = selector_name,
                model_name: str = model_name,
            ) -> float:
                sp, mp = split_params(params)
                mask = candidates[split_index].split
                tr, va = mask == "train", mask == "val"
                if not tr.any() or not va.any():
                    raise ValueError("candidate split has an empty side")
                selector, keep = _fit_selector(
                    selector_name, sp, dev_x[tr], subset(dev_target, tr), cfg
                )
                model = _fit_model(
                    model_name, mp, selector, dev_x[tr][:, keep],
                    subset(dev_target, tr), cfg,
                    f"[{task.name}] search {selector_name}:{model_name}",
                )
                score = model.score(selector.transform(dev_x[va][:, keep]))
                return float(score_metrics(subset(dev_target, va), score)[metric])

            # Pass 1: rank every candidate split with baseline params on the val metric.
            split_scores: list[float] = []
            for split_index in range(len(candidates)):
                try:
                    split_scores.append(fit_on_split(split_index, baseline))
                except Exception:  # noqa: BLE001 - a failed split is ranked last
                    split_scores.append(float("-inf"))
            finite = np.isfinite(split_scores)
            if not finite.any():
                raise ValueError(
                    f"{task.name}: every candidate split failed for {selector_name}:{model_name}"
                )
            ranked_index = int(np.nanargmax(np.asarray(split_scores, dtype=np.float64)))

            # Pass 2: tune hyperparameters only on the chosen split.
            result = tuning.tune(
                space=space,
                fixed=fixed,
                candidates=candidates,
                fit_on_split=fit_on_split,
                n_trials=search_cfg.n_trials,
                seed=search_cfg.seed,
                metric=search_cfg.metric or metric,
                split_indices=[ranked_index],
            )
            result["split_scores"] = split_scores
            result["ranked_split_index"] = ranked_index
            variant_results[(selector_name, model_name)] = result
            best_sp, best_mp = split_params(
                {**fixed, **result["best_params"]}
            )
            best_mask = candidates[result["best_split_index"]].split
            tr, va = best_mask == "train", best_mask == "val"
            selector, keep = _fit_selector(
                selector_name, best_sp, dev_x[tr], subset(dev_target, tr), cfg
            )
            model = _fit_model(
                model_name, best_mp, selector, dev_x[tr][:, keep],
                subset(dev_target, tr), cfg,
                f"[{task.name}] search {selector_name}:{model_name} best",
            )
            val_cohort = Cohort(
                f"{selector_name}:{model_name}",
                DatasetRole.POOLED,
                dev_frame.loc[va].reset_index(drop=True),
                dev_x[va][:, keep],
            )
            metrics, _ = score_cohort(
                task,
                val_cohort,
                lambda c, model=model, selector=selector: model.score(
                    selector.transform(c.features)
                ),
                point_stats,
            )
            rows.append(
                {
                    "task": task.name,
                    "stage": "search",
                    "dataset": "pooled",
                    "fold": 0,
                    "selector": selector_name,
                    "model": model_name,
                    "selected": False,
                    "split_index": result["best_split_index"],
                    **_reported_width(model, keep),
                    **metrics,
                }
            )

    cv = pd.DataFrame(rows)
    if cv.empty or not np.isfinite(cv[metric]).any():
        raise ValueError(f"{task.name}: no {kind.value} search variant produced a metric")
    winner_index = int(np.nanargmax(cv[metric].to_numpy(dtype=np.float64)))
    selector_name, model_name = variants[winner_index]
    selected = (str(selector_name), str(model_name))
    winner = variant_results[selected]
    best_sp, best_mp = split_params(
        {
            **{f"selector__{k}": v for k, v in selectors[selector_name].items()},
            **{f"model__{k}": v for k, v in grid[selector_name][model_name].items()},
            **winner["best_params"],
        }
    )
    chosen_split = candidates[winner["best_split_index"]].split
    updated = _apply_split(cohorts, chosen_split)
    fit_x, fit_frame = pooled(updated, "train")
    fit_target = target_from_frame(fit_frame, task.endpoint)
    selector, model, keep = _fit(
        selector_name, best_sp, model_name, best_mp, fit_x, fit_target, cfg
    )
    cv.loc[winner_index, "selected"] = True
    print(
        f"[{task.name}] selected {selector_name}:{model_name} "
        f"(search {metric} {winner['best_value']:.3f}, split {winner['best_split_index']})"
    )
    if models_dir is not None:
        save_probe_model(
            Path(models_dir) / task.name / f"{selector_name}_{model_name}.joblib",
            selector=selector,
            model=model,
            keep=keep,
            task=task.name,
            selector_name=selector_name,
            model_name=model_name,
            params={
                "selector": best_sp,
                "model": best_mp,
                "split_index": winner["best_split_index"],
            },
            var_eps=cfg.var_eps,
            design_columns=getattr(model, "design_columns", None),
            split={
                "index": winner["best_split_index"],
                "n_train": int((chosen_split == "train").sum()),
                "n_val": int((chosen_split == "val").sum()),
            },
        )
    scored: Scored = score_stage(
        task,
        updated,
        lambda c: model.score(selector.transform(c.features[:, keep])),
        cfg.stats,
        model=model_name,
        selector=selector_name,
        selected=True,
        extra=_reported_width(model, keep),
    )
    external = {name: pred for name, pred in scored.predictions.items() if name != "pooled"}
    va_mask = chosen_split == "val"
    val_target = subset(dev_target, va_mask)
    val_score = model.score(selector.transform(dev_x[va_mask][:, keep]))
    winning_mask = _mask(selector, keep, dev_x.shape[1], val_score.shape[1] if val_score.ndim > 1 else 1)
    masks = pd.DataFrame(
        [winning_mask],
        index=pd.MultiIndex.from_tuples([(selector_name, model_name, 0)], names=["selector", "model", "fold"]),
        columns=[f"f{i}" for i in range(winning_mask.size)],
    )
    split_frame = dev_frame[["dataset", "node_id"]].copy()
    split_frame["split"] = chosen_split
    external_rows = cast(pd.DataFrame, scored.rows[scored.rows.stage == "external"])
    search_meta = {
        "task": task.name,
        "metric": metric,
        "n_trials": winner["n_trials"],
        "seed": winner["seed"],
        "chosen_variant": list(selected),
        "chosen_index": winner["best_split_index"],
        "best_params": winner["best_params"],
        "n_candidates": len(candidates),
        "variants": {
            f"{s}:{m}": {
                "value": float(v["best_value"]),
                "split_index": int(v["best_split_index"]),
                "ranked_split_index": int(v["ranked_split_index"]),
                "best_params": v["best_params"],
                "split_scores": v["split_scores"],
            }
            for (s, m), v in variant_results.items()
        },
        "trials_frame": winner["trials"],
        "split": split_frame,
    }
    return ProbeResult(
        frame=pd.concat([cv, external_rows], ignore_index=True),
        masks=masks,
        fitted=_fitted_selectors(selectors, fit_x, fit_target, cfg),
        selected=selected,
        dev=(val_target, val_score),
        external=external,
        pooled=(fit_x[:, _keep(fit_x, cfg.var_eps)], fit_target),
        search=search_meta,
    )


def _apply_split(cohorts: Sequence[Cohort], split: np.ndarray) -> list[Cohort]:
    updated: list[Cohort] = []
    cursor = 0
    for cohort in cohorts:
        if cohort.role is not DatasetRole.POOLED:
            updated.append(cohort)
            continue
        n_rows = len(cohort.frame)
        frame = cohort.frame.copy()
        frame["split"] = split[cursor : cursor + n_rows]
        cursor += n_rows
        updated.append(Cohort(cohort.name, cohort.role, frame, cohort.features))
    return updated


def skipped_models(selector_name: str, params: Mapping[str, object]) -> frozenset[str]:
    """The reserved skip_models entry of one selector; unknown model names are a config error"""
    raw = params.get(SKIP_MODELS) or ()
    if isinstance(raw, str) or not isinstance(raw, Sequence):
        raise ValueError(
            f"selector {selector_name}: skip_models must list model names, got {raw!r}"
        )
    known = [model.value for model in ModelKind]
    for name in raw:
        if str(name) not in known:
            raise ValueError(
                f"selector {selector_name}: skip_models names unknown model {name!r}; "
                f"models are {known}"
            )
    return frozenset(str(name) for name in raw)


def model_pairs(
    cfg: ProbeConfig, kind: EndpointKind
) -> dict[str, dict[str, Mapping[str, object]]]:
    """(selector, model) pairs to run, honouring each selector's skip_models"""
    if not cfg.selectors:
        raise ValueError("no selectors declared in the probe config")
    _check_only(cfg, kind)
    declared = cfg.survival_models if kind is EndpointKind.SURVIVAL else cfg.models
    map_name = "survival_models" if kind is EndpointKind.SURVIVAL else "models"
    if not declared:
        raise ValueError(f"no {map_name} declared in the probe config")
    models = _models_for(kind, _restrict(declared, cfg.only, 1), map_name)
    grid: dict[str, dict[str, Mapping[str, object]]] = {}
    for name, params in _restrict(cfg.selectors, cfg.only, 0).items():
        skipped = skipped_models(name, params)
        kept = {model: values for model, values in models.items() if model not in skipped}
        if kept:
            grid[name] = kept
    if not grid:
        raise ValueError(
            f"every selector skips every {kind.value} model {list(models)}"
        )
    return grid


def _pairs(grid: Mapping[str, Mapping[str, object]]) -> list[tuple[str, str]]:
    return [(selector, model) for selector, models in grid.items() for model in models]


def _dev_rows(cohorts: Sequence[Cohort]) -> tuple[np.ndarray, pd.DataFrame]:
    dev = [cohort for cohort in cohorts if cohort.role is DatasetRole.POOLED]
    if not dev:
        raise ValueError("no pooled cohort to cross-validate")
    return (
        np.concatenate([cohort.features for cohort in dev]),
        pd.concat([cohort.frame for cohort in dev], ignore_index=True),
    )


def _keep(x: np.ndarray, var_eps: float) -> np.ndarray:
    return np.asarray(np.nanvar(x, axis=0) > var_eps, dtype=bool)


def _fit(
    selector_name: str,
    selector_params: Mapping[str, object],
    model_name: str,
    model_params: Mapping[str, object],
    x: np.ndarray,
    target: Target,
    cfg: ProbeConfig,
) -> tuple[Selector, ProbeModel, np.ndarray]:
    selector, keep = _fit_selector(selector_name, selector_params, x, target, cfg)
    model = _fit_model(
        model_name, model_params, selector, x[:, keep], target, cfg,
        f"{selector_name}:{model_name} pooled",
    )
    return selector, model, keep


def _fold_selectors(
    selectors: Mapping[str, Mapping[str, object]],
    x: np.ndarray,
    target: Target,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    cfg: ProbeConfig,
) -> dict[tuple[str, int], tuple[Selector, np.ndarray] | Exception]:
    """Fit each selector once per fold, keeping failures for the models that reuse it"""
    fits: dict[tuple[str, int], tuple[Selector, np.ndarray] | Exception] = {}
    for fold, (train, _) in enumerate(folds):
        for name, params in selectors.items():
            try:
                fits[(name, fold)] = _fit_selector(
                    name, params, x[train], subset(target, train), cfg
                )
            except _CV_ERRORS as exc:
                fits[(name, fold)] = exc
    return fits


def _fit_selector(
    selector_name: str,
    selector_params: Mapping[str, object],
    x: np.ndarray,
    target: Target,
    cfg: ProbeConfig,
) -> tuple[Selector, np.ndarray]:
    keep = _keep(x, cfg.var_eps)
    if not keep.any():
        raise ValueError("every column is constant on the fitting rows")
    columns = x[:, keep]
    selector = make_selector(selector_name, selector_params, cfg.fold_seed, cfg.max_features)
    selector.fit(columns, target)
    return selector, keep


def _fit_model(
    model_name: str,
    model_params: Mapping[str, object],
    selector: Selector,
    x: np.ndarray,
    target: Target,
    cfg: ProbeConfig,
    label: str,
) -> ProbeModel:
    model = make_model(model_name, model_params, cfg.fold_seed)
    design = selector.transform(x)
    # cox is O(d^3) per Newton step, so a 2816-wide design costs minutes instead of seconds
    if target.kind is EndpointKind.SURVIVAL and design.shape[1] > cfg.survival_max_features:
        columns = _variance_cap(design, cfg.survival_max_features)
        print(f"{label}: capped {design.shape[1]} -> {columns.size} columns")
        design = design[:, columns]
        model.design_columns = columns  # persisted so reload reproduces the trained design
    model.fit(design, target)
    return model


def _reported_width(model: ProbeModel, keep: np.ndarray) -> dict[str, int]:
    """`n_features` is the width the model consumed; a reduced design keeps its input width"""
    consumed = getattr(model, "n_features_", None)
    if consumed is None:
        return {"n_features": int(keep.sum())}
    return {"n_features": int(consumed), "n_features_input": int(keep.sum())}


def _variance_cap(design: np.ndarray, limit: int) -> np.ndarray:
    """Indices of the `limit` widest-variance columns, ties going to the lower index"""
    if limit < 1:
        raise ValueError(f"variance cap needs limit >= 1, got {limit}")
    # nanvar, so one missing value does not rank a column last; an overflow must not rank first
    variance = np.nan_to_num(
        np.nanvar(design, axis=0), nan=-np.inf, posinf=np.inf, neginf=-np.inf
    )
    return np.sort(np.argsort(-variance, kind="stable")[:limit])


def _mask(selector: Selector, keep: np.ndarray, n_input: int, width: int) -> np.ndarray:
    mask = np.zeros(n_input, dtype=bool)
    support = selector.support()
    if support is None:
        mask[np.flatnonzero(keep)[:width]] = True
    else:
        mask[np.flatnonzero(keep)] = support
    return mask


def _mask_frame(masks: Mapping[tuple[str, str, int], np.ndarray]) -> pd.DataFrame:
    keys = list(masks)
    width = next(iter(masks.values())).size
    return pd.DataFrame(
        list(masks.values()),
        index=pd.MultiIndex.from_tuples(keys, names=["selector", "model", "fold"]),
        columns=[f"f{i}" for i in range(width)],
    )


def _fitted_selectors(
    selectors: Mapping[str, Mapping[str, object]],
    x: np.ndarray,
    target: Target,
    cfg: ProbeConfig,
) -> dict[str, Selector]:
    fitted: dict[str, Selector] = {}
    for name, params in selectors.items():
        try:
            selector = make_selector(name, params, cfg.fold_seed, cfg.max_features)
            selector.fit(x[:, _keep(x, cfg.var_eps)], target)
        except _CV_ERRORS as exc:
            print(f"[{target.kind}] selector {name} is unavailable: {_reason(exc)}")
            continue
        fitted[name] = selector
    return fitted


def _reason(exc: Exception) -> str:
    """sklearn explains a NaN matrix in a paragraph; a skip report stays one log line"""
    return " ".join(str(exc).split())


def _restrict(
    declared: Mapping[str, Mapping[str, object]],
    only: Sequence[str] | None,
    part: int,
) -> dict[str, Mapping[str, object]]:
    if not only:
        return dict(declared)
    wanted = {entry.split(":")[part] for entry in only if len(entry.split(":")) > part}
    if not wanted:
        return dict(declared)
    return {name: params for name, params in declared.items() if name in wanted}


def _check_only(cfg: ProbeConfig, kind: EndpointKind) -> None:
    declared = cfg.survival_models if kind is EndpointKind.SURVIVAL else cfg.models
    for entry in cfg.only or ():
        selector, _, model = entry.partition(":")
        if selector not in cfg.selectors:
            raise ValueError(
                f"{entry!r}: unknown selector {selector!r}; declared {list(cfg.selectors)}"
            )
        if kind not in make_selector(selector).supports:
            raise ValueError(f"{entry!r}: {selector} does not support a {kind.value} endpoint")
        if model and model not in declared:
            raise ValueError(
                f"{entry!r}: unknown model {model!r}; declared {list(declared)}"
            )


def _models_for(
    kind: EndpointKind, declared: Mapping[str, Mapping[str, object]], name: str
) -> dict[str, Mapping[str, object]]:
    for model_name in declared:
        ModelKind(model_name)
    compatible = {
        model_name: params
        for model_name, params in declared.items()
        if kind in TARGET_KINDS[ModelKind(model_name)]
    }
    if compatible:
        return compatible
    raise ValueError(
        f"no model in {name}={list(declared)} fits a {kind.value} endpoint; "
        f"use one of {[m.value for m in ModelKind if kind in TARGET_KINDS[m]]}"
    )
