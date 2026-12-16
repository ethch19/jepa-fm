from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from jepa_fm.evals.models import ProbeModel
from jepa_fm.evals.selectors import Selector


def save_probe_model(
    path: Path,
    *,
    selector: Selector,
    model: ProbeModel,
    keep: np.ndarray,
    task: str,
    selector_name: str,
    model_name: str,
    params: dict[str, Any] | None = None,
    var_eps: float | None = None,
    design_columns: np.ndarray | None = None,
    split: dict[str, Any] | None = None,
) -> Path:
    """Save a fitted probe bundle plus a JSON sidecar with its provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": task,
        "stage": "linear_probe",
        "selector": selector_name,
        "model": model_name,
        "params": params or {},
        "var_eps": var_eps,
        "n_input_features": int(len(keep)),
        "n_kept_features": int(np.sum(keep)),
        "design_columns": design_columns is not None,
        "split": split,
    }
    joblib.dump(
        {
            "selector": selector,
            "model": model,
            "keep": keep,
            "design_columns": design_columns,
            "metadata": metadata,
        },
        path,
    )
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, default=str))
    return path


def load_probe_model(
    path: Path,
) -> tuple[Selector, ProbeModel, np.ndarray, dict[str, Any]]:
    """Load a saved probe bundle; metadata comes from the JSON sidecar."""
    path = Path(path)
    bundle = joblib.load(path)
    metadata = json.loads(path.with_suffix(".json").read_text())
    return bundle["selector"], bundle["model"], np.asarray(bundle["keep"]), metadata
