import functools
import math
from collections.abc import Sequence

import mlflow
import psutil
import pynvml
import torch


class MetricLog:
    def __init__(self, flush_every: int = 50, max_pending: int = 200):
        self.flush_every = flush_every
        self.max_pending = max_pending
        self.pending: dict[int, dict[str, float]] = {}
        self.history: dict[str, dict[int, float]] = {}

    def log(self, metrics: dict[str, float], step: int) -> None:
        self.pending.setdefault(step, {}).update(metrics)
        for key, value in metrics.items():
            self.history.setdefault(key, {})[step] = value
        if len(self.pending) > self.max_pending:  # mlflow server is down
            for stale in sorted(self.pending)[: len(self.pending) - self.max_pending]:
                del self.pending[stale]
        if len(self.pending) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        try:
            for step in sorted(self.pending):
                mlflow.log_metrics(self.pending[step], step=step)
        except Exception as exc:
            print(f"mlflow flush failed, {len(self.pending)} points kept: {exc}")
            return
        self.pending.clear()


def mean_metrics(samples: Sequence[dict[str, float]]) -> dict[str, float]:
    """Per-key mean, each key divided by the samples that actually hold it."""
    if not samples:
        return {}
    values: dict[str, list[float]] = {}
    for sample in samples:
        for key, value in sample.items():
            values.setdefault(key, []).append(value)
    return {key: sum(points) / len(points) for key, points in values.items()}


@functools.lru_cache(maxsize=1)
def _nvml(device_index: int):
    try:
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetHandleByIndex(device_index)
    except pynvml.NVMLError:
        return None


def system_metrics(device: torch.device) -> dict[str, float]:
    values: dict[str, float] = {
        "system/system_memory_usage_gigabytes": psutil.virtual_memory().used / 1e9,
        "system/cpu_utilization_percentage": float(psutil.cpu_percent()),
    }
    if device.type != "cuda":
        return values
    index = device.index or 0
    free, total = torch.cuda.mem_get_info(device)
    values[f"system/gpu_{index}_memory_usage_gigabytes"] = (total - free) / 1e9
    # distinguishes tensor memory from allocator reservation when diagnosing growth
    values[f"system/gpu_{index}_allocated_gigabytes"] = (
        torch.cuda.memory_allocated(device) / 1e9
    )
    values[f"system/gpu_{index}_reserved_gigabytes"] = (
        torch.cuda.memory_reserved(device) / 1e9
    )
    values[f"system/gpu_{index}_peak_reserved_gigabytes"] = (
        torch.cuda.max_memory_reserved(device) / 1e9
    )
    # high-water mark since process start, not since the last log
    values[f"system/gpu_{index}_peak_allocated_gigabytes"] = (
        torch.cuda.max_memory_allocated(device) / 1e9
    )
    handle = _nvml(index)
    if handle is None:
        return values
    try:
        values[f"system/gpu_{index}_utilization_percentage"] = float(
            pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
        )
        # no canonical mlflow name: it logs memory, utilisation and power only
        values[f"system/gpu_{index}_temperature_celsius"] = float(
            pynvml.nvmlDeviceGetTemperature(handle, 0)
        )
        values[f"system/gpu_{index}_power_usage_watts"] = (
            pynvml.nvmlDeviceGetPowerUsage(handle) / 1000
        )
    except pynvml.NVMLError:
        pass  # e.g. temperature or power is unsupported on this device
    return values


def log_metric_figures(
    history: dict[str, dict[int, float]], xlabels: dict[str, str] | None = None
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skipping metric figures")
        return []

    groups: dict[str, dict[str, dict[int, float]]] = {}
    for key, points in history.items():
        prefix, _, name = key.partition("/")
        groups.setdefault(prefix, {})[name or prefix] = points

    logged: list[str] = []
    for group, series in sorted(groups.items()):
        rows = math.ceil(len(series) / 2)
        fig, axes = plt.subplots(rows, 2, figsize=(10, 2.8 * rows), squeeze=False)
        for ax, (name, points) in zip(axes.flat, sorted(series.items())):
            steps = sorted(points)
            ax.plot(steps, [points[step] for step in steps], linewidth=1.4)
            ax.set_title(name, fontsize=9)
            ax.set_xlabel((xlabels or {}).get(group, "step"), fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(series) :]:
            ax.axis("off")
        if group != "probe":
            fig.suptitle(group, fontsize=11)
        fig.tight_layout()

        artifact = f"figures/{group}.png"
        mlflow.log_figure(fig, artifact)
        plt.close(fig)
        logged.append(artifact)
    return logged
