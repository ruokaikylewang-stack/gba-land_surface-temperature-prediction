"""Test-set evaluation, touched exactly once per run. Includes persistence
and climatology baselines so a model's RMSE/R2 can be judged against
something simpler than itself, not just reported in isolation.
"""
from __future__ import annotations

import numpy as np

from ..training.metrics import Metrics, compute_metrics


def baseline_persistence(lst_window: np.ndarray) -> np.ndarray:
    """Predict next month's LST as "the same as last observed month"."""
    return lst_window[..., -1]


def baseline_climatology(lst_window: np.ndarray) -> np.ndarray:
    """Predict next month's LST as the window's own mean."""
    return lst_window.mean(axis=-1)


def evaluate_with_baselines(
    y_true: np.ndarray, y_pred: np.ndarray, lst_window: np.ndarray | None = None
) -> dict[str, Metrics]:
    results = {"model": compute_metrics(y_true, y_pred)}
    if lst_window is not None:
        results["persistence"] = compute_metrics(y_true, baseline_persistence(lst_window))
        results["climatology"] = compute_metrics(y_true, baseline_climatology(lst_window))
    return results
