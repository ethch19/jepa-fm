from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from jepa_fm.evals.km import at_risk, censor_at, hazard_ratio, km_curve, plot_km, risk_groups
from jepa_fm.evals.linear_probe import ProbeResult, aggregate
from jepa_fm.evals.models import SELECTION_METRIC
from jepa_fm.evals.selectors import lasso_path
from jepa_fm.evals.tasks import EndpointKind
from jepa_fm.evals.targets import Target, structured_survival
from jepa_fm.runtime.lejepa import mirror_mlflow_env

TOP_FEATURES = 40
_PATH_SUFFIXES = ("_ci_low", "_ci_high")
MODEL_EXTENSIONS = frozenset({".joblib", ".pt", ".pkl"})


def report_dir(cache_dir: Path) -> Path:
    return Path(cache_dir).parent / "eval"


def local_models_dir(cache_dir: Path) -> Path:
    """Fitted models stay out of the eval report dir so they never reach MLflow."""
    return Path(cache_dir).parent / "models"


def splits_dir(cache_dir: Path) -> Path:
    return report_dir(cache_dir) / "splits"


def checkpoint_dir(cache_dir: Path, ckpt: Path) -> Path:
    # the stem alone repeats across runs (epoch_0099.pt), so key on the run dir too
    return report_dir(cache_dir) / Path(ckpt).parent.name / Path(ckpt).stem


@contextmanager
def eval_run(experiment: str, run_name: str, nested: bool = False) -> Generator[None]:
    if not nested:
        mirror_mlflow_env()
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "mlruns"))
        mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, nested=nested):
        yield


def write_results(frame: pd.DataFrame, out_dir: Path, name: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    return path


def eval_sets(frame: pd.DataFrame) -> list[str]:
    external = frame.loc[frame["stage"] == "external", "dataset"]
    return ["cv", *dict.fromkeys(str(name) for name in external)]


def metric_of(columns: Mapping[str, object] | pd.Index) -> str:
    for metric in dict.fromkeys(SELECTION_METRIC.values()):
        if metric in columns:
            return metric
    remaining = [str(c) for c in columns if str(c).startswith(("auc", "c_index", "accuracy", "f1"))]
    if not remaining:
        raise ValueError(f"no metric column in {list(columns)}")
    return remaining[0]


def select_best(agg: pd.DataFrame) -> pd.DataFrame:
    metric = metric_of(agg.columns)
    spread = f"{metric}_sd"
    rows: list[dict[str, object]] = []
    for task, cells in agg.groupby("task", sort=False):
        cv = cells[cells["dataset"] == "pooled"]
        if cv.empty:
            continue
        keys = ["_score", spread] if spread in cv.columns else ["_score"]
        ascending = [False, True] if len(keys) > 1 else [False]
        ranked = cv.assign(_score=cv[metric].fillna(-np.inf)).sort_values(
            keys, ascending=ascending, kind="stable"
        )
        best = ranked.iloc[0]
        row: dict[str, object] = {
            "task": task,
            "selector": best["selector"],
            "model": best["model"],
            metric: best[metric],
            **({spread: best[spread]} if spread in cv.columns else {}),
        }
        external = cells[
            (cells["dataset"] != "pooled")
            & (cells["selector"] == best["selector"])
            & (cells["model"] == best["model"])
        ]
        for _, cell in external.iterrows():
            name = str(cell["dataset"])
            row[name] = cell[metric]
            for suffix in _PATH_SUFFIXES:
                column = f"{metric}{suffix}"
                if column in cell.index and pd.notna(cell[column]):
                    row[f"{name}{suffix}"] = cell[column]
        rows.append(row)
    return pd.DataFrame(rows)


def report_task(
    result: ProbeResult,
    task: str,
    out_dir: Path,
    max_days: int,
    km_split: str = "median",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg = aggregate(result.frame)
    for eval_set in eval_sets(result.frame):
        plot_grid(agg, task, eval_set, Path(out_dir) / f"grid_{task}_{eval_set}.png")
    plot_selectors(result, task, out_dir)
    plot_km_sets(task, {"cv": result.dev, **result.external}, out_dir, max_days, km_split=km_split)
    return result.frame, select_best(agg)


def plot_grid(agg: pd.DataFrame, task: str, eval_set: str, path: Path) -> Path:
    dataset = "pooled" if eval_set == "cv" else eval_set
    cells = agg[(agg["task"] == task) & (agg["dataset"] == dataset)]
    if cells.empty:
        raise ValueError(f"{task}: no {eval_set} rows to plot")
    metric = metric_of(cells.columns)
    grid = cells.pivot(index="model", columns="selector", values=metric)
    spread = (
        cells.pivot(index="model", columns="selector", values=f"{metric}_sd")
        if f"{metric}_sd" in cells.columns
        else None
    )
    values = grid.to_numpy(dtype=np.float64)
    dpi_width = max(6.0, 0.75 * grid.shape[1] + 2.0)
    dpi_height = max(3.2, 0.55 * grid.shape[0] + 1.6)
    figure, axes = plt.subplots(figsize=(dpi_width, dpi_height))
    finite = values[np.isfinite(values)]
    image = axes.imshow(
        np.ma.masked_invalid(values),
        cmap="viridis",
        aspect="auto",
        vmin=float(finite.min()) if finite.size else None,
        vmax=float(finite.max()) if finite.size else None,
    )
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            value = values[row, column]
            if not np.isfinite(value):
                axes.text(column, row, "n/a", ha="center", va="center", fontsize=7)
                continue
            text = f"{value:.3f}"
            if eval_set == "cv" and spread is not None:
                text += "\n" + rf"$\pm${spread.to_numpy()[row, column]:.3f}"
            axes.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                fontsize=7,
                bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"},
            )
    if finite.size:
        row, column = np.unravel_index(np.nanargmax(values), values.shape)
        axes.add_patch(
            Rectangle(
                (column - 0.5, row - 0.5), 1.0, 1.0, fill=False, lw=2.0, edgecolor="black"
            )
        )
    axes.set_xticks(range(grid.shape[1]), [str(c) for c in grid.columns], rotation=45, ha="right")
    axes.set_yticks(range(grid.shape[0]), [str(i) for i in grid.index])
    axes.set_xlabel("selector")
    axes.set_ylabel("model")
    axes.set_title(f"{task}: {metric} on {eval_set}")
    figure.colorbar(image, ax=axes, label=metric)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    return path


def plot_selectors(result: ProbeResult, task: str, out_dir: Path) -> list[Path]:
    features_dir = Path(out_dir) / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    paths = [_stability(result.masks, task, features_dir / f"{task}_selector_stability.png")]
    if "pca" in result.fitted:
        paths.append(_scree(result.fitted["pca"], task, features_dir / f"{task}_pca_scree.png"))
    else:
        print(f"{task}: no pca selector in the grid, skipping scree")
    paths.extend(_paths(result, task, features_dir))
    if "boruta" in result.fitted:
        paths.append(_boruta(result.fitted["boruta"], task, features_dir / f"{task}_boruta.png"))
    else:
        print(f"{task}: no boruta selector in the grid, skipping importance")
    if "rfe" in result.fitted:
        paths.append(_rfe(result.fitted["rfe"], task, features_dir / f"{task}_rfe_ranking.png"))
    else:
        print(f"{task}: no rfe selector in the grid, skipping ranking")
    return paths


def plot_km_sets(
    task: str,
    predictions: Mapping[str, tuple[Target, np.ndarray]],
    out_dir: Path,
    max_days: int,
    km_split: str = "median",
) -> list[Path]:
    paths: list[Path] = []
    for eval_set, (target, score) in predictions.items():
        if EndpointKind(target.kind) is not EndpointKind.SURVIVAL:
            return []
        structured = structured_survival(target)
        event, time = censor_at(structured["event"], structured["time"], max_days)
        groups = risk_groups(score, method=km_split, event=event, time=time)
        hazard = hazard_ratio(event, time, groups == "high")
        ticks = np.linspace(0.0, float(max_days), 6)[1:]
        curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        counts: dict[str, np.ndarray] = {}
        for name in ("low", "high"):
            mask = groups == name
            curves[name] = km_curve(event[mask], time[mask], max_days)
            counts[name] = at_risk(time[mask], ticks)
        paths.append(
            plot_km(
                curves,
                hazard,
                float(max_days),
                f"{task}: {eval_set}",
                Path(out_dir) / f"km_{task}_{eval_set}.png",
                ticks,
                counts,
            )
        )
    return paths


def log_results(frame: pd.DataFrame, artifact_dir: Path | None = None) -> None:
    mlflow.log_table(frame, artifact_file="eval/probe_results.json")
    mlflow.log_metrics(_selected_metrics(frame))
    if artifact_dir is not None:
        root = Path(artifact_dir)
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix in MODEL_EXTENSIONS:
                continue
            relative = path.relative_to(root)
            artifact_path = "eval"
            if relative.parent != Path("."):
                artifact_path += f"/{relative.parent.as_posix()}"
            mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_endpoint(task: str, frame: pd.DataFrame, out_dir: Path) -> None:
    """Log a finished endpoint into the active checkpoint run, so a crash keeps it"""
    if mlflow.active_run() is None:
        raise RuntimeError("log_endpoint needs an active checkpoint run")
    mlflow.log_metrics(_selected_metrics(frame))
    _log_task_artifacts(task, out_dir)


def _log_task_artifacts(task: str, out_dir: Path) -> None:
    root = Path(out_dir)
    prefixes = (f"grid_{task}_", f"km_{task}_", f"{task}_", f"{task}.")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not path.name.startswith(prefixes):
            continue
        if path.suffix in MODEL_EXTENSIONS:
            continue
        relative = path.relative_to(root)
        artifact_path = f"eval/{task}"
        if relative.parent != Path("."):
            artifact_path += f"/{relative.parent.as_posix()}"
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_or_warn(task: str, log: Callable[[], None]) -> None:
    """An mlflow outage must not abort a sweep or discard finished endpoints"""
    try:
        log()
    except Exception as err:  # noqa: BLE001 - any tracking failure keeps the local results
        print(f"mlflow logging failed for {task}: {err}; local results kept")


BOOKKEEPING = frozenset({"fold", "n_features", "n_features_input", "n_neg", "n_pos", "n_rows"})


def _selected_metrics(frame: pd.DataFrame) -> dict[str, float]:
    if "selected" not in frame.columns:
        return {}
    metrics: dict[str, float] = {}
    for _, row in frame[frame["selected"] == True].iterrows():  # noqa: E712
        for column, value in row.items():
            if column in BOOKKEEPING:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                continue
            if math.isfinite(float(value)):
                metrics[f"{row['task']}.{row['dataset']}.{column}"] = float(value)
    return metrics


def _stability(masks: pd.DataFrame, task: str, path: Path) -> Path:
    frequency = masks.groupby(level="selector").mean().T
    frequency = frequency.loc[frequency.mean(axis=1).sort_values(ascending=False).index[:TOP_FEATURES]]
    values = frequency.to_numpy(dtype=np.float64)
    figure, axes = plt.subplots(
        figsize=(max(4.5, 0.8 * frequency.shape[1] + 2.0), max(3.0, 0.16 * len(frequency) + 1.5))
    )
    image = axes.imshow(values, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    axes.set_yticks(range(len(frequency)), [str(i) for i in frequency.index])
    axes.set_xticks(
        range(frequency.shape[1]), [str(c) for c in frequency.columns], rotation=45, ha="right"
    )
    axes.set_xlabel("selector")
    axes.set_ylabel("feature")
    axes.set_title(f"{task}: kept in the fraction of folds")
    figure.colorbar(image, ax=axes, label="kept fraction")
    return _save(figure, path)


def _scree(selector: object, task: str, path: Path) -> Path:
    model = selector._model
    ratio = np.asarray(model.explained_variance_ratio_, dtype=np.float64)
    cumulative = np.cumsum(ratio)
    figure, axes = plt.subplots(figsize=(6.5, 4.0))
    axes.bar(np.arange(1, ratio.size + 1), ratio, label="explained variance")
    axes.set_xlabel("component")
    axes.set_ylabel("explained variance ratio")
    twin = axes.twinx()
    twin.plot(np.arange(1, ratio.size + 1), cumulative, color="black", marker="o", label="cumulative")
    twin.set_ylim(0.0, 1.02)
    twin.set_ylabel("cumulative")
    axes.set_title(f"{task}: pca scree ({ratio.size} components, cumulative {cumulative[-1]:.2f})")
    return _save(figure, path)


def _paths(result: ProbeResult, task: str, features_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for kind, ratio_default in (("lasso", 1.0), ("elasticnet", 0.5)):
        if kind not in result.fitted:
            print(f"{task}: no {kind} selector in the grid, skipping path")
            continue
        params = result.fitted[kind].params
        ratio = float(params.get("l1_ratio", ratio_default))
        x, target = result.pooled
        alphas, coefs = lasso_path(x, target, ratio)
        figure, axes = plt.subplots(figsize=(6.5, 4.0))
        axes.plot(np.log10(alphas), coefs, lw=0.8)
        strength = params.get("C", 0.5)
        if EndpointKind(target.kind) is not EndpointKind.SURVIVAL and isinstance(
            strength, (int, float)
        ):
            axes.axvline(
                np.log10(1.0 / float(strength)),
                color="black",
                linestyle="--",
                label=f"C={strength}",
            )
            axes.legend(loc="upper left")
        axes.set_xlabel("log10(alpha)")
        axes.set_ylabel("coefficient")
        axes.set_title(f"{task}: {kind} path (l1_ratio={ratio})")
        paths.append(_save(figure, features_dir / f"{task}_{kind}_path.png"))
    return paths


def _boruta(selector: object, task: str, path: Path) -> Path:
    model = selector._model
    history = np.atleast_2d(np.asarray(model.importance_history_, dtype=np.float64))
    importance = history.mean(axis=0)
    order = np.argsort(importance)[::-1][:TOP_FEATURES]
    kept = np.asarray(model.support_, dtype=bool)[order]
    figure, axes = plt.subplots(figsize=(max(6.0, 0.2 * len(order) + 2.0), 4.0))
    axes.bar(
        np.arange(len(order)),
        importance[order],
        color=["tab:blue" if flag else "lightgrey" for flag in kept],
    )
    axes.set_xticks(np.arange(len(order)), [str(i) for i in order], rotation=90, fontsize=6)
    axes.set_xlabel("feature")
    axes.set_ylabel("mean importance")
    axes.set_title(f"{task}: boruta importance (blue = kept)")
    return _save(figure, path)


def _rfe(selector: object, task: str, path: Path) -> Path:
    ranking = np.asarray(selector._model.ranking_)
    values, counts = np.unique(ranking, return_counts=True)
    figure, axes = plt.subplots(figsize=(max(5.0, 0.5 * values.size + 2.0), 3.8))
    axes.bar(values, counts)
    axes.set_xticks(values, ["kept" if value == 1 else str(int(value)) for value in values])
    axes.set_xlabel("elimination round")
    axes.set_ylabel("features")
    axes.set_title(f"{task}: rfe ranking")
    return _save(figure, path)


def _save(figure: plt.Figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    return path
