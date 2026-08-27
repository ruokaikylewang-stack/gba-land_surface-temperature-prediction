"""Appends (or updates) one row per run in outputs/tables/model_comparison.csv
-- the single artifact that makes cross-model comparison possible: every
model, same split, same metrics, one table.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone

from ..config import PROJECT_ROOT
from ..training.metrics import Metrics

RESULTS_PATH = PROJECT_ROOT / "outputs" / "tables" / "model_comparison.csv"

FIELDS = [
    "run_name", "architecture", "feature_mode", "n_train", "n_val", "n_test",
    "rmse", "mae", "r2", "bias", "mape", "checkpoint", "updated_at",
]


def append_result(
    run_name: str,
    architecture: str,
    feature_mode: str,
    n_train: int,
    n_val: int,
    n_test: int,
    metrics: Metrics,
    checkpoint: str,
) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict] = {}
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows[row["run_name"]] = row

    rows[run_name] = {
        "run_name": run_name,
        "architecture": architecture,
        "feature_mode": feature_mode,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "rmse": f"{metrics.rmse:.6f}",
        "mae": f"{metrics.mae:.6f}",
        "r2": f"{metrics.r2:.6f}",
        "bias": f"{metrics.bias:.6f}",
        "mape": f"{metrics.mape:.4f}",
        "checkpoint": checkpoint,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows.values(), key=lambda r: r["run_name"]):
            writer.writerow(row)
