from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import hydra
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from jepa_fm.evals.cohorts import Cohort, load_cohorts, pooled
from jepa_fm.evals.evaluate import Scored, score_cohort, score_stage
from jepa_fm.evals.models import (
    SELECTION_METRIC,
    TARGET_KINDS,
    ModelKind,
    ProbeModel,
    make_model,
)
from jepa_fm.evals.selectors import Selector, make_selector
from jepa_fm.evals.stats import StatsConfig
from jepa_fm.evals.tasks import DatasetRole, EndpointKind, TaskSpec
from jepa_fm.evals.targets import Target, subset, target_from_frame
from jepa_fm.runtime.config import EvalsConfig

_CV_ERRORS = (ValueError, TypeError, RuntimeError, ImportError)
REPO = Path(__file__).parents[3]


@dataclass
class ProbeConfig:
    cv_folds: int = 5
    var_eps: float = 1.0e-8
    max_survival_days: int = 1095
    fold_seed: int = 123
    only: list[str] = field(default_factory=list)
    max_features: int = 32
    selectors: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    survival_models: dict[str, dict[str, Any]] = field(default_factory=dict)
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


def probe_config(evals: EvalsConfig) -> ProbeConfig | None:
    if not evals.enabled or evals.linear_probe is None:
        return None
    settings = dict(evals.linear_probe)
    if "stats" in settings:
        raise ValueError("stats: set the probe statistics at evals.stats, not under linear_probe")
    typed = OmegaConf.merge(OmegaConf.structured(ProbeConfig), settings)
    return replace(
        cast(ProbeConfig, OmegaConf.to_object(typed)),
        stats=StatsConfig(**evals.stats),
    )


def fold_indices(
    frame: pd.DataFrame, labels: np.ndarray, cfg: ProbeConfig
) -> list[tuple[np.ndarray, np.ndarray]]:
    n_rows = len(frame)
    if cfg.cv_folds <= 1:
        split = frame["split"].to_numpy()
        return [(np.flatnonzero(split == "train"), np.flatnonzero(split == "val"))]
    n_folds = min(cfg.cv_folds, n_rows)
    if "group" in frame.columns:
        splitter: StratifiedGroupKFold | StratifiedKFold = StratifiedGroupKFold(
            n_splits=n_folds, shuffle=True, random_state=cfg.fold_seed
        )
        return list(splitter.split(np.zeros(n_rows), labels, frame["group"].to_numpy()))
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg.fold_seed)
    return list(splitter.split(np.zeros(n_rows), labels))


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculates mean per group after CV, per task, dataset, selector and model"""
    skip = {"fold", "selected", "n_rows", "n_features", "n_pos", "n_neg"}
    metrics = [c for c in frame.select_dtypes("number").columns if c not in skip]
    keys = ["task", "dataset", "selector", "model"]
    grouped = frame.groupby(keys, sort=False)[metrics]
    # groupby returns Series|scalar in the stubs for an aggregating call; ours is 2-D
    means = cast(pd.DataFrame, grouped.mean())
    spread = cast(pd.DataFrame, grouped.std(ddof=0)).add_suffix("_sd")
    return means.join(spread).reset_index()


def run_probe_task(
    task: TaskSpec, cohorts: Sequence[Cohort], cfg: ProbeConfig
) -> ProbeResult:
    if not cfg.selectors:
        raise ValueError("no selectors declared in the probe config")
    kind = task.endpoint.kind
    _check_only(cfg, kind)
    selectors = _restrict(cfg.selectors, cfg.only, 0)
    declared = cfg.survival_models if kind is EndpointKind.SURVIVAL else cfg.models
    map_name = "survival_models" if kind is EndpointKind.SURVIVAL else "models"
    if not declared:
        raise ValueError(f"no {map_name} declared in the probe config")
    models = _models_for(kind, _restrict(declared, cfg.only, 1), map_name)

    fit_x, fit_frame = pooled(cohorts, "train")
    if not len(fit_frame):
        raise ValueError(f"{task.name}: no pooled training rows to probe")
    fit_target = target_from_frame(fit_frame, task.endpoint)

    dev_x, dev_frame = _dev_rows(cohorts)
    dev_target = target_from_frame(dev_frame, task.endpoint)
    dev_labels = dev_target.label_vector()
    folds = fold_indices(dev_frame, dev_labels, cfg)
    point_stats = StatsConfig(n_boot=0, seed=cfg.stats.seed)

    rows: list[dict[str, object]] = []
    masks: dict[tuple[str, str, int], np.ndarray] = {}
    oof = np.full(dev_target.n_rows, np.nan, dtype=np.float64)
    for selector_name, selector_params in selectors.items():
        for model_name, model_params in models.items():
            for fold, (train, val) in enumerate(folds):
                try:
                    selector, model, keep = _fit(
                        selector_name, selector_params, model_name, model_params,
                        dev_x[train], subset(dev_target, train), cfg,
                    )
                except _CV_ERRORS as exc:
                    print(f"[{task.name}] skipped {selector_name}:{model_name} fold {fold}: {exc}")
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
                        "n_features": int(keep.sum()),
                        **metrics,
                    }
                )

    cv = pd.DataFrame(rows)
    if cv.empty:
        raise ValueError(
            f"{task.name}: no {kind.value} variant fits selectors {list(selectors)} "
            f"and models {list(models)}"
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
            selector_name, selectors[selector_name], model_name, models[model_name],
            fit_x, fit_target, cfg,
        )
    except _CV_ERRORS as exc:
        raise ValueError(
            f"{task.name}: the selected variant {selector_name}:{model_name} "
            f"does not fit the pooled training rows: {exc}"
        ) from exc

    scored: Scored = score_stage(
        task,
        cohorts,
        lambda c: model.score(selector.transform(c.features[:, keep])),
        cfg.stats,
        model=model_name,
        selector=selector_name,
        selected=True,
        extra={"n_features": int(keep.sum())},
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
    keep = _keep(x, cfg.var_eps)
    if not keep.any():
        raise ValueError("every column is constant on the fitting rows")
    columns = x[:, keep]
    selector = make_selector(selector_name, selector_params, cfg.fold_seed, cfg.max_features)
    selector.fit(columns, target)
    model = make_model(model_name, model_params, cfg.fold_seed)
    model.fit(selector.transform(columns), target)
    return selector, model, keep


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
            print(f"[{target.kind}] selector {name} is unavailable: {exc}")
            continue
        fitted[name] = selector
    return fitted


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


def _probe_and_report(
    tasks: Sequence[TaskSpec],
    cache_dir: Path,
    split_dir: Path,
    ckpt: Path,
    probe: ProbeConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from jepa_fm.evals.report import report_dir, report_task, write_results

    out_dir = report_dir(cache_dir)
    frames: list[pd.DataFrame] = []
    winners: list[pd.DataFrame] = []
    for task in tasks:
        try:
            cohorts = load_cohorts(task, cache_dir, ckpt, split_dir=split_dir)
        except RuntimeError as exc:
            raise ValueError(
                f"no cached features for {task.name}; run jepa-eval first"
            ) from exc
        frame, winner = report_task(
            run_probe_task(task, cohorts, probe),
            task.name,
            out_dir,
            probe.max_survival_days,
        )
        frames.append(frame.assign(ckpt=str(ckpt)))
        winners.append(winner)
    results = pd.concat(frames, ignore_index=True)
    best = pd.concat(winners, ignore_index=True)
    write_results(results, out_dir, "probe_results")
    write_results(best, out_dir, "best")
    return results, best


@hydra.main(version_base=None, config_path=str(REPO / "config" / "evals"), config_name="eval")
def main(cfg: DictConfig) -> None:
    from jepa_fm.evals.report import eval_run, log_results, report_dir
    from jepa_fm.evals.runner import _cache_dir, _resolved, evals_config, load_evals_tasks

    load_dotenv(REPO / ".env")
    evals = evals_config(cfg)
    probe = probe_config(evals)
    if probe is None:
        raise ValueError("the config declares no linear_probe block to run")
    tasks = load_evals_tasks(evals)
    if not tasks:
        raise ValueError(f"no task file in {evals.config_dir}")

    ckpt = Path(cfg.ckpt).expanduser().resolve()
    if not ckpt.is_file():
        raise ValueError(f"ckpt must be a checkpoint file, got {ckpt}")
    cache_dir = _cache_dir(evals)
    split_dir = (
        _resolved(evals.split_dir) if evals.split_dir else report_dir(cache_dir) / "splits"
    )
    results, best = _probe_and_report(tasks, cache_dir, split_dir, ckpt, probe)
    print(best.to_string(index=False))
    with eval_run(evals.mlflow_experiment, f"probe-{ckpt.stem}"):
        log_results(results, report_dir(cache_dir))


if __name__ == "__main__":
    main()
