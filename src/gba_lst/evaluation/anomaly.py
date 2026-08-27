"""Heat anomaly detection: residual-based 3-sigma thresholding, persistence
tracking, and spatial autocorrelation.

Implements PRD §4.4.1 (检测算法) + §4.4.2 (时空分布特征分析), see
`docs/算法需求文档(PRD).md`. §4.4.3 (成因分析) and §4.4.4 (典型案例分析) are not
implemented here.

Threshold convention: a single **global** scalar (mean + 3*std over every
land-pixel, every test-month residual), not a per-pixel threshold -- the PRD
text ("阈值=残差均值+3×残差标准差") doesn't qualify "残差" as per-pixel, and a
global threshold is the standard reading of "the 3-sigma rule". One side
effect worth knowing about: land-use types with a systematic bias (e.g. a
model that runs warm over built-up land) will show up with a different
anomaly rate under a global threshold purely because of that bias, not
because they're more volatile -- that's a real confound to flag in any
downstream cause analysis (PRD §4.4.3), not a bug here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .error_analysis import MONTH_TO_SEASON, SEASON_ORDER


def global_threshold(residual: np.ndarray, n_sigma: float = 3.0) -> float:
    """residual: any-shape array of (actual - predicted); NaNs (ocean / no-data
    pixels) are ignored. Returns mean + n_sigma*std over the remaining values
    (PRD §4.4.1 specifies n_sigma=3; a smaller n_sigma is a looser, more
    exploratory threshold -- see scripts/detect_anomalies.py --n-sigma)."""
    valid = residual[~np.isnan(residual)]
    return float(valid.mean() + n_sigma * valid.std())


def detect_raw_anomalies(residual_grid: np.ndarray, threshold: float) -> np.ndarray:
    """residual_grid: (T, H, W), NaN outside land. Returns bool (T, H, W) --
    False wherever residual is NaN or <= threshold."""
    return np.where(np.isnan(residual_grid), False, residual_grid > threshold)


def track_persistent_anomalies(raw_mask: np.ndarray, min_run: int = 3) -> np.ndarray:
    """Per-pixel: keep only anomaly months that are part of a run of
    >= min_run consecutive True months along axis 0 (time) -- PRD's "对连续3
    个月以上出现的热异常进行标记和追踪". Isolated shorter runs are dropped.

    Vectorized via a sliding-window sum (cumsum trick) over the whole (T, H*W)
    array at once, rather than a per-pixel Python loop -- H*W is ~148k here,
    a naive per-column loop would be the slow part of the whole script.
    """
    T = raw_mask.shape[0]
    flat = raw_mask.reshape(T, -1).astype(np.int32)
    csum = np.vstack([np.zeros((1, flat.shape[1]), dtype=np.int32), np.cumsum(flat, axis=0)])
    window_sum = csum[min_run:] - csum[:-min_run]  # (T-min_run+1, N): sum of flat[s:s+min_run]
    full_window = window_sum == min_run
    tracked = np.zeros_like(flat, dtype=bool)
    for s in range(full_window.shape[0]):
        hit = full_window[s]
        if hit.any():
            tracked[s : s + min_run] |= hit
    return tracked.reshape(raw_mask.shape)


def rook_adjacency(landmask: np.ndarray) -> sparse.csr_matrix:
    """Sparse (n_land, n_land) rook-adjacency (4-connectivity) matrix over
    land pixels, ordered to match ``np.where(landmask)`` -- the same
    land-pixel ordering ``flatten_land``/``land_pixel_indices`` use
    everywhere else in this codebase."""
    H, W = landmask.shape
    idx_grid = -np.ones((H, W), dtype=np.int64)
    rows, cols = np.where(landmask)
    idx_grid[rows, cols] = np.arange(len(rows))
    n = len(rows)
    src_parts, dst_parts = [], []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = rows + dr, cols + dc
        in_bounds = (nr >= 0) & (nr < H) & (nc >= 0) & (nc < W)
        neighbor_idx = np.full(n, -1, dtype=np.int64)
        neighbor_idx[in_bounds] = idx_grid[nr[in_bounds], nc[in_bounds]]
        has_edge = neighbor_idx >= 0
        src_parts.append(np.arange(n)[has_edge])
        dst_parts.append(neighbor_idx[has_edge])
    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    data = np.ones(len(src), dtype=np.float64)
    return sparse.csr_matrix((data, (src, dst)), shape=(n, n))


def morans_i(values: np.ndarray, adjacency: sparse.csr_matrix) -> float:
    """Global Moran's I for ``values`` (1D, one entry per land pixel, same
    order as ``adjacency``'s rows/cols). NaN if ``values`` has zero variance
    (e.g. a month with no anomalies at all -- there's no spatial pattern to
    measure) or the adjacency matrix has no edges."""
    x = values.astype(np.float64)
    n = len(x)
    dev = x - x.mean()
    denom = float((dev**2).sum())
    w_sum = adjacency.sum()
    if denom == 0.0 or w_sum == 0:
        return float("nan")
    numer = float(dev @ (adjacency @ dev))
    return (n / w_sum) * (numer / denom)


def monthly_stats(
    raw_mask: np.ndarray,
    tracked_mask: np.ndarray,
    land_rows: np.ndarray,
    land_cols: np.ndarray,
    adjacency: sparse.csr_matrix,
    time_arr: np.ndarray,
    test_month_range: range,
) -> pd.DataFrame:
    """One row per test month: year, month, season, raw/tracked anomaly pixel
    counts (== area in km^2 at this dataset's 1km grid resolution), and that
    month's Moran's I computed on the raw anomaly indicator over land pixels."""
    months = time_arr[np.asarray(list(test_month_range))]
    rows = []
    for t in range(raw_mask.shape[0]):
        year, month = int(months[t, 0]), int(months[t, 1])
        raw_vals = raw_mask[t, land_rows, land_cols].astype(np.float64)
        rows.append({
            "year": year,
            "month": month,
            "season": MONTH_TO_SEASON[month],
            "raw_anomaly_pixels": int(raw_mask[t].sum()),
            "tracked_anomaly_pixels": int(tracked_mask[t].sum()),
            "morans_i_raw": morans_i(raw_vals, adjacency),
        })
    return pd.DataFrame(rows)


def aggregate_by_year(monthly: pd.DataFrame) -> pd.DataFrame:
    return monthly.groupby("year", as_index=False).agg(
        raw_anomaly_pixel_months=("raw_anomaly_pixels", "sum"),
        tracked_anomaly_pixel_months=("tracked_anomaly_pixels", "sum"),
        mean_morans_i=("morans_i_raw", "mean"),
    )


def aggregate_by_season(monthly: pd.DataFrame) -> pd.DataFrame:
    out = monthly.groupby("season", as_index=False).agg(
        raw_anomaly_pixel_months=("raw_anomaly_pixels", "sum"),
        tracked_anomaly_pixel_months=("tracked_anomaly_pixels", "sum"),
        mean_morans_i=("morans_i_raw", "mean"),
    )
    return out.set_index("season").loc[[s for s in SEASON_ORDER if s in out["season"].values]].reset_index()
