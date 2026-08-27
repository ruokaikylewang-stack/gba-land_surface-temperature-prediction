"""Post-hoc error breakdown by land-use type and calendar month.

Added so the "误差分析" section of the model evaluation report ("模型在哪些类型
的样本上最容易出错？") has real numbers instead of being a documented gap. Reuses
the row ordering ``flatten_land``/``land_pixel_indices`` already establish
(sample-major blocks of land pixels, land pixels in ``np.where(landmask)``
row-major order) so labels line up with any of the three training paths'
flattened ``y_true``/``y_pred`` without needing model-specific plumbing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DataConfig

LANDUSE_CHANNELS = (11, 12, 13, 14, 15, 16)
LANDUSE_NAMES = ["耕地", "林地", "草地", "水域", "民用地", "未利用"]

# Meteorological (not astronomical) seasons -- matches the "冬季最低/夏季最高"
# framing already used in the 标签分布 section, and is the convention that
# lines up with GBA's subtropical climate.
MONTH_TO_SEASON = {12: "冬季", 1: "冬季", 2: "冬季", 3: "春季", 4: "春季", 5: "春季",
                    6: "夏季", 7: "夏季", 8: "夏季", 9: "秋季", 10: "秋季", 11: "秋季"}
SEASON_ORDER = ["春季", "夏季", "秋季", "冬季"]


def land_use_labels(data_cfg: DataConfig, landmask: np.ndarray, n_samples: int) -> np.ndarray:
    """One land-use class index (0-5) per flattened row. Land-use is time
    invariant, so a single timestep's channels are enough; memory-mapped
    since we only touch a (H, W, 6) slice of a multi-GB array."""
    feats = np.load(data_cfg.resolve("normalized_feature_path"), mmap_mode="r")
    land_rows, land_cols = np.where(landmask)
    onehot = np.asarray(feats[0][land_rows, land_cols][:, LANDUSE_CHANNELS])
    label_per_pixel = onehot.argmax(axis=-1)
    return np.tile(label_per_pixel, n_samples)


def month_labels(time_arr: np.ndarray, month_range: range, n_land: int) -> np.ndarray:
    """One calendar month (1-12) per flattened row, matching the
    sample-major block structure (repeat, not tile)."""
    months = time_arr[np.asarray(list(month_range)), 1].astype(int)
    return np.repeat(months, n_land)


def _breakdown(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray, names: dict[int, str] | None) -> pd.DataFrame:
    err = y_pred - y_true
    rows = []
    for g in np.unique(labels):
        m = labels == g
        name = names.get(int(g), str(g)) if names else str(g)
        rows.append({
            "group": name,
            "n": int(m.sum()),
            "rmse": float(np.sqrt(np.mean(err[m] ** 2))),
            "mae": float(np.mean(np.abs(err[m]))),
            "bias": float(np.mean(err[m])),
        })
    return pd.DataFrame(rows).sort_values("rmse", ascending=False).reset_index(drop=True)


def error_breakdown_by_landuse(y_true: np.ndarray, y_pred: np.ndarray, data_cfg: DataConfig, landmask: np.ndarray, n_samples: int) -> pd.DataFrame:
    labels = land_use_labels(data_cfg, landmask, n_samples)
    return _breakdown(y_true, y_pred, labels, dict(enumerate(LANDUSE_NAMES)))


def error_breakdown_by_month(y_true: np.ndarray, y_pred: np.ndarray, time_arr: np.ndarray, month_range: range, n_land: int) -> pd.DataFrame:
    labels = month_labels(time_arr, month_range, n_land)
    df = _breakdown(y_true, y_pred, labels, None)
    df["group"] = df["group"].astype(int)
    return df.sort_values("group").reset_index(drop=True)


def error_breakdown_by_season(y_true: np.ndarray, y_pred: np.ndarray, time_arr: np.ndarray, month_range: range, n_land: int) -> pd.DataFrame:
    month = month_labels(time_arr, month_range, n_land)
    labels = np.vectorize(MONTH_TO_SEASON.get)(month)
    df = _breakdown(y_true, y_pred, labels, None)
    return df.set_index("group").loc[SEASON_ORDER].reset_index()


def save_error_breakdowns(y_true: np.ndarray, y_pred: np.ndarray, data_cfg: DataConfig, landmask: np.ndarray, n_samples: int, month_range: range, run_name: str, tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    time_arr = np.load(data_cfg.resolve("time_path"))
    n_land = int(landmask.sum())

    by_landuse = error_breakdown_by_landuse(y_true, y_pred, data_cfg, landmask, n_samples)
    by_landuse.to_csv(tables_dir / f"error_by_landuse_{run_name}.csv", index=False, encoding="utf-8-sig")

    by_month = error_breakdown_by_month(y_true, y_pred, time_arr, month_range, n_land)
    by_month.to_csv(tables_dir / f"error_by_month_{run_name}.csv", index=False, encoding="utf-8-sig")

    by_season = error_breakdown_by_season(y_true, y_pred, time_arr, month_range, n_land)
    by_season.to_csv(tables_dir / f"error_by_season_{run_name}.csv", index=False, encoding="utf-8-sig")
