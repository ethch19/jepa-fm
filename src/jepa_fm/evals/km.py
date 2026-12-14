from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox
from sksurv.compare import compare_survival
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.nonparametric import kaplan_meier_estimator


@dataclass(frozen=True)
class HazardRatio:
    hr: float
    ci_low: float
    ci_high: float
    p_value: float


def _structured(event: np.ndarray, time: np.ndarray) -> np.ndarray:
    labels = np.empty(len(time), dtype=[("event", bool), ("time", np.float64)])
    labels["event"] = np.asarray(event, dtype=bool)
    labels["time"] = np.asarray(time, dtype=np.float64)
    return labels


def _cox_hr(labels: np.ndarray, high: np.ndarray) -> float:
    design = np.asarray(high, dtype=np.float64).reshape(-1, 1)
    model = CoxPHSurvivalAnalysis(ties="efron").fit(design, labels)
    return float(np.exp(np.asarray(model.coef_)[0]))


def risk_groups(score: np.ndarray) -> np.ndarray:
    values = np.asarray(score, dtype=np.float64)
    return np.where(values > np.median(values), "high", "low")


def hazard_ratio(
    event: np.ndarray,
    time: np.ndarray,
    high: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> HazardRatio:
    labels = _structured(event, time)
    group = np.asarray(high, dtype=bool)
    point = _cox_hr(labels, group)
    rng = np.random.default_rng(seed)
    replicates: list[float] = []
    for _ in range(n_boot):
        index = rng.integers(0, len(group), len(group))
        try:
            replicates.append(_cox_hr(labels[index], group[index]))
        except (ValueError, ArithmeticError):
            continue
    if replicates:
        ci_low, ci_high = np.percentile(replicates, [2.5, 97.5])
    else:
        ci_low = ci_high = float("nan")
    p_value = float(compare_survival(labels, group)[1])
    return HazardRatio(
        hr=point, ci_low=float(ci_low), ci_high=float(ci_high), p_value=p_value
    )


def km_curve(
    event: np.ndarray, time: np.ndarray, max_days: float
) -> tuple[np.ndarray, np.ndarray]:
    estimate = kaplan_meier_estimator(
        np.asarray(event, dtype=bool), np.asarray(time, dtype=np.float64)
    )
    est_time, est_surv = estimate[0], estimate[1]
    keep = est_time <= max_days
    curve_t = np.concatenate(([0.0], est_time[keep]))
    curve_s = np.concatenate(([1.0], est_surv[keep]))
    return curve_t, curve_s


def at_risk(time: np.ndarray, ticks: Sequence[float]) -> np.ndarray:
    values = np.asarray(time, dtype=np.float64)
    return np.asarray([int(np.sum(values >= tick)) for tick in ticks])


def plot_km(
    groups: Mapping[str, tuple[np.ndarray, np.ndarray]],
    hazard: HazardRatio | None,
    max_days: float,
    title: str,
    path: Path,
    ticks: Sequence[float],
    n_risk: Mapping[str, Sequence[int]],
) -> Path:
    figure, axes = plt.subplots(figsize=(6.5, 4.8))
    for name, (curve_t, curve_s) in groups.items():
        axes.step(curve_t, curve_s, where="post", label=name)
    axes.set_xlim(0.0, max_days)
    axes.set_ylim(0.0, 1.05)
    axes.set_xlabel("days")
    axes.set_ylabel("survival probability")
    axes.legend(loc="upper right")
    axes.set_title(_title_with_hazard(title, hazard))
    axes.table(
        cellText=[[str(count) for count in n_risk[name]] for name in groups],
        rowLabels=[name for name in groups],
        colLabels=[f"{tick:.0f}" for tick in ticks],
        loc="bottom",
        bbox=Bbox.from_bounds(0.0, -0.42, 1.0, 0.22),
    )
    figure.subplots_adjust(bottom=0.34)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    return path


def _title_with_hazard(title: str, hazard: HazardRatio | None) -> str:
    if hazard is None:
        return title
    return (
        f"{title}\nHR {hazard.hr:.2f} "
        f"(95% CI {hazard.ci_low:.2f}-{hazard.ci_high:.2f}), "
        f"log-rank p={hazard.p_value:.3g}"
    )
