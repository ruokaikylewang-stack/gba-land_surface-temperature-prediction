"""Stage 8: per-(year, month) LST climatology and growth-rate features.

Ports notebooks/数据处理&特征提取/更正后同月均值，变化率等.ipynb, which itself was a
from-scratch rewrite of notebooks/数据处理&特征提取/LST数据分析&特征提取.ipynb (not
ported here at all -- its growth-rate calculation regressed each pixel's
season/year mean against *all* 25 years regardless of which year a given
sample was predicting, i.e. every training sample's "growth rate" feature
was computed partly from years after its own target month. This module
only ever uses years strictly before the target year for growth rates.

It also fixes a leakage bug that survived into the rewrite: the "same-month
climatology" mean/std was built from ``prev_files(year, month)``, which
(via ``range(1, int(month) + 1)``) included the current year's *own* target
month file in the average it was standing in for -- so
``climatology_mean_std(2003, "06")``, used as a feature to help predict
2003-06's LST, was computed partly *from* 2003-06's own already-known value.
For an early year this is a large fraction of the average (e.g. 1/4 of the
weight for 2003) and is a direct, if diluted, label leak. Here the same-month
average only ever looks at years strictly before the target year, matching
the (already correct) growth-rate functions below.

Growth rates use a vectorized closed-form OLS slope instead of one
``np.polyfit`` call per pixel per year -- the original's per-pixel double
loop meant roughly 3.5M scalar regressions for the annual rate alone (24
target years x 334x445 pixels) and ~13.7M for the seasonal rate (23 years x 4
seasons x 334x445 pixels).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio

from .paths import SEASON_MONTHS

logger = logging.getLogger(__name__)


def _ols_slope(years: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """Per-pixel slope of a linear fit of `stack` (n_years, H, W) against
    `years` (n_years,) -- equivalent to ``np.polyfit(years, stack[:, i, j], 1)[0]``
    for every (i, j) at once."""
    x_centered = years - years.mean()
    denom = float(np.sum(x_centered**2))
    y_mean = stack.mean(axis=0)
    numer = np.tensordot(x_centered, stack - y_mean, axes=(0, 0))
    return numer / denom


def _year_mean(final_dir: Path, year: int) -> np.ndarray:
    files = sorted(final_dir.glob(f"{year}_*.tif"))
    stack = [rasterio.open(f).read(1) for f in files]
    return np.nanmean(np.stack(stack, axis=0), axis=0)


def _season_mean(final_dir: Path, year: int, season: int) -> np.ndarray:
    stack = []
    for month in SEASON_MONTHS[season]:
        path = final_dir / f"{year}_{month}.tif"
        if path.exists():
            with rasterio.open(path) as src:
                stack.append(src.read(1))
    return np.nanmean(np.stack(stack, axis=0), axis=0)


def climatology_mean_std(final_dir: Path, year: int, month: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std of this calendar month's LST over years strictly before `year`."""
    files = [final_dir / f"{y}_{month}.tif" for y in range(2000, year)]
    files = [f for f in files if f.exists()]
    stack = np.stack([rasterio.open(f).read(1) for f in files], axis=0)
    return np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)


def yearly_growth_rate(final_dir: Path, year: int, grid_shape: tuple[int, int]) -> np.ndarray:
    """Slope of yearly-mean LST regressed on years strictly before `year`."""
    if year <= 2001:
        return np.full(grid_shape, np.nan)
    years = np.arange(2000, year)
    stack = np.stack([_year_mean(final_dir, y) for y in years], axis=0)
    return _ols_slope(years.astype(np.float64), stack)


def seasonal_growth_rate(final_dir: Path, year: int, season: int, grid_shape: tuple[int, int]) -> np.ndarray:
    """Slope of season-mean LST regressed on years strictly before `year`."""
    if year <= 2001:
        return np.full(grid_shape, np.nan)
    years = np.arange(2000, year)
    stack = np.stack([_season_mean(final_dir, y, season) for y in years], axis=0)
    return _ols_slope(years.astype(np.float64), stack)


def write_climatology_products(
    final_dir: Path,
    monthly_mean_dir: Path,
    monthly_std_dir: Path,
    yearly_growth_dir: Path,
    seasonal_growth_dir: Path,
    reference_profile: dict,
    monthly_years: range = range(2001, 2025),
    seasonal_years: range = range(2002, 2025),
) -> None:
    for d in (monthly_mean_dir, monthly_std_dir, yearly_growth_dir, seasonal_growth_dir):
        d.mkdir(parents=True, exist_ok=True)
    grid_shape = (reference_profile["height"], reference_profile["width"])

    for year in monthly_years:
        for month in (f"{m:02d}" for m in range(1, 13)):
            mean, std = climatology_mean_std(final_dir, year, month)
            with rasterio.open(monthly_mean_dir / f"{year}_{month}.tif", "w", **reference_profile) as dst:
                dst.write(mean, 1)
            with rasterio.open(monthly_std_dir / f"{year}_{month}.tif", "w", **reference_profile) as dst:
                dst.write(std, 1)
        logger.info("wrote monthly climatology for %d", year)

    for year in monthly_years:
        rate = yearly_growth_rate(final_dir, year, grid_shape)
        with rasterio.open(yearly_growth_dir / f"{year}.tif", "w", **reference_profile) as dst:
            dst.write(rate, 1)

    from .paths import SEASON_NAMES

    for year in seasonal_years:
        for season, name in SEASON_NAMES.items():
            rate = seasonal_growth_rate(final_dir, year, season, grid_shape)
            with rasterio.open(seasonal_growth_dir / f"{year}{name}.tif", "w", **reference_profile) as dst:
                dst.write(rate, 1)
        logger.info("wrote seasonal growth rate for %d", year)
