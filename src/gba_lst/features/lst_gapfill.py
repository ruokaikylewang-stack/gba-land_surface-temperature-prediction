"""Stage 7: fill missing LST pixels, cleanly-missing and severely-missing.

Ports notebooks/数据处理&特征提取/LST缺失率统计&插值.ipynb and
notebooks/数据处理&特征提取/LST缺失率报告&弱保留处理.ipynb into one module, since the
second notebook picks up exactly where the first leaves off.

Three tiers, by land-pixel missing rate (see project README / docs/LST数据报告.md):
  - <5%:  nearest-neighbor fill
  - 5-20%: per-pixel linear interpolation across the time series, then
    nearest-neighbor fill whatever's still missing at the series edges
  - >=20%: too much of the month is missing to trust interpolation. Instead,
    walk backward year-by-year to the nearest earlier same month that's
    already filled, and extrapolate forward using that season's growth rate
    (see ``bootstrap_seasonal_growth_rate``): filled = baseline + gap_years *
    growth_rate. This growth-rate estimate is a coarse, single global map per
    season (not the leakage-free per-year climatology in climatology.py) --
    it's only ever used to patch a small number of severely-missing raw
    pixels, not as a model input feature, so a rougher approximation is an
    acceptable, deliberate tradeoff here (this mirrors the original design).

Two fixes from the original notebooks:
  - The old codebase only ever looked exactly one year back, so when two
    consecutive same-months were both severely missing (2014-05 and
    2015-05), it couldn't chain through and needed a hand-written one-off
    cell that looked back to 2013 and multiplied the growth rate by 2. That
    two-year math was correct, just not generalized -- ``fill_severe_missing``
    below walks back as many years as it takes for any month/year pair.
  - Nothing in the original notebooks ever copied the "cleanly" filled months
    (this module's first two tiers) from their interim output folder into
    ``LST_FILLED_DIR``, which is the folder every downstream stage reads
    from -- ``copy_clean_months_to_final`` makes that step explicit instead
    of relying on an undocumented manual copy.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from .nn_fill import nn_fill
from .paths import SEASON_MONTHS, SEASON_NAMES

logger = logging.getLogger(__name__)


def missing_percentage(data: np.ndarray, landmask: np.ndarray) -> float:
    total = np.sum(landmask)
    missing = np.sum(landmask & np.isnan(data))
    return float(missing / total)


def _linear_interp_series(series: np.ndarray) -> np.ndarray:
    """Interpolate NaNs strictly between the first and last valid entry;
    NaNs before/after that range are left untouched (nothing to interpolate
    from)."""
    result = series.copy()
    x = np.arange(len(series))
    valid = ~np.isnan(series)
    if np.sum(valid) < 2:
        return result
    first, last = x[valid][0], x[valid][-1]
    to_fill = np.isnan(series) & (x > first) & (x < last)
    result[to_fill] = np.interp(x[to_fill], x[valid], series[valid])
    return result


def classify_and_fill_clean_months(
    lst_cropped_dir: Path, output_dir: Path, landmask: np.ndarray
) -> pd.DataFrame:
    """Process every raw cropped LST month: nearest-neighbor fill (<5%
    missing) or per-pixel linear-interpolate-then-fill (5-20% missing) months
    get written to ``output_dir``; months >=20% missing are recorded as
    invalid and left for ``fill_severe_missing``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(lst_cropped_dir.glob("*.tif"))

    raw_stack = []
    for file in files:
        with rasterio.open(file) as src:
            raw_stack.append(src.read(1))
    raw_stack = np.stack(raw_stack, axis=2)  # (H, W, n_months)

    land_rows, land_cols = np.where(landmask)
    interp_stack = raw_stack.copy()
    for r, c in zip(land_rows, land_cols):
        interp_stack[r, c] = _linear_interp_series(raw_stack[r, c])

    rows = []
    for k, file in enumerate(files):
        year_month = file.stem[-7:]
        data = raw_stack[:, :, k]
        pct = missing_percentage(data, landmask)

        if pct < 0.05:
            filled, method, valid = nn_fill(data, landmask), "临近插值法", True
        elif pct < 0.2:
            filled, method, valid = nn_fill(interp_stack[:, :, k], landmask), "时空插值法", True
        else:
            filled, method, valid = None, "无效数据", False

        if valid:
            with rasterio.open(file) as src:
                profile = src.profile
            with rasterio.open(output_dir / f"{year_month}.tif", "w", **profile) as dst:
                dst.write(filled, 1)

        rows.append(
            {
                "年月": year_month,
                "缺失像元数": int(np.sum(landmask & np.isnan(data))),
                "缺失率": f"{pct * 100}%",
                "处理方式": method,
                "是否有效": valid,
            }
        )
    return pd.DataFrame(rows)


def copy_clean_months_to_final(clean_dir: Path, final_dir: Path) -> None:
    """Copy every month filled by ``classify_and_fill_clean_months`` into
    ``LST_FILLED_DIR``, the folder every downstream stage reads from.
    Severely-missing months are filled directly into ``final_dir`` by
    ``fill_severe_missing`` instead."""
    import shutil

    final_dir.mkdir(parents=True, exist_ok=True)
    for file in sorted(clean_dir.glob("*.tif")):
        shutil.copy2(file, final_dir / file.name)


def bootstrap_seasonal_growth_rate(final_dir: Path, years: range = range(2000, 2025)) -> dict[int, np.ndarray]:
    """A single, coarse per-season growth-rate map (slope of season-mean LST
    regressed on year, using whichever years are already available in
    ``final_dir``). Used only to extrapolate severely-missing raw months in
    ``fill_severe_missing`` -- see module docstring for why this doesn't need
    to be as strict about look-ahead as the ML climatology features."""

    def season_mean(year: int, season: int) -> np.ndarray:
        stack = []
        for month in SEASON_MONTHS[season]:
            path = final_dir / f"{year}_{month}.tif"
            if path.exists():
                with rasterio.open(path) as src:
                    stack.append(src.read(1))
        return np.nanmean(np.stack(stack, axis=0), axis=0)

    growth_rate = {}
    for season in (1, 2, 3, 4):
        season_stack = np.stack([season_mean(year, season) for year in years], axis=0)
        rows, cols = season_stack.shape[1:]
        rate = np.full((rows, cols), np.nan)
        for i in range(rows):
            for j in range(cols):
                values = season_stack[:, i, j]
                valid = ~np.isnan(values)
                if np.sum(valid) >= 2:
                    rate[i, j] = np.polyfit(np.array(list(years))[valid], values[valid], 1)[0]
        growth_rate[season] = rate
    return growth_rate


def _season_for_month(month: str) -> int:
    for season, months in SEASON_MONTHS.items():
        if month in months:
            return season
    raise ValueError(f"invalid month {month!r}")


def fill_severe_missing(
    lst_cropped_dir: Path,
    final_dir: Path,
    landmask: np.ndarray,
    growth_rate: dict[int, np.ndarray],
    years: range = range(2000, 2025),
    max_lookback_years: int = 20,
) -> None:
    """Fill the >=20%-missing months left over from ``classify_and_fill_clean_months``
    by walking backward to the nearest already-filled same month and
    extrapolating with that season's growth rate."""
    with rasterio.open(next(iter(lst_cropped_dir.glob("*.tif")))) as ref:
        profile = ref.profile

    for year in years:
        for month in (f"{m:02d}" for m in range(1, 13)):
            out_path = final_dir / f"{year}_{month}.tif"
            if out_path.exists():
                continue

            raw_path = lst_cropped_dir / f"LST_AllDay_{year}_{month}.tif"
            if not raw_path.exists():
                continue

            baseline_path = None
            gap = 0
            for gap in range(1, max_lookback_years + 1):
                candidate = final_dir / f"{year - gap}_{month}.tif"
                if candidate.exists():
                    baseline_path = candidate
                    break
            if baseline_path is None:
                logger.warning("no filled baseline found for %s_%s within %d years, skipping", year, month, max_lookback_years)
                continue

            with rasterio.open(raw_path) as src:
                data = src.read(1)
            with rasterio.open(baseline_path) as src:
                baseline = src.read(1)
            rate = growth_rate[_season_for_month(month)]

            missing = landmask & np.isnan(data)
            data[missing] = baseline[missing] + gap * rate[missing]

            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)
            logger.info("filled severely-missing %s_%s from %d-year-earlier baseline", year, month, gap)
