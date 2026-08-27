"""Stage 9: assemble the 30-channel per-pixel feature grid + LST target for
every (year, month), and stack them into feature_list.npy / lst_list.npy /
time_list.npy.

Ports notebooks/数据处理&特征提取/构建数据集.ipynb cells 0-8 -- the only part of
that notebook (or of notebooks/数据处理&特征提取/滑动窗口.ipynb) still in use.
Everything past that (``滑动窗口采样``, its abandoned generator duplicate, and
the on-disk ``data/processed/window/*.pkl`` batches ``滑动窗口.ipynb`` produced)
built windowed training samples on disk; the current training pipeline
(``src/gba_lst/data/windowing.py``) builds those windows in memory from these
three arrays at train time instead, so none of that on-disk windowing is
ported here -- ``data/processed/window/`` is dead output of a superseded
approach and can be deleted.

notebooks/数据处理&特征提取/特征分析.ipynb defines its own, different
``特征数据集()`` (25 channels, no aspect sin/cos split, land-use as a single
value instead of one-hot) for exploratory correlation/mutual-info analysis.
That schema predates the one below and was never updated after aspect
sin/cos + land-use one-hot were introduced -- this module's 30-channel
layout is the one that actually produced the on-disk ``feature_list.npy``
(verified against its real shape, ``(276, 334, 445, 30)``).

One known-odd channel, preserved as-is: channel 9 applies ``cos(radians(x))``
to the terrain relief raster (an elevation *difference* in meters, not an
angle) -- almost certainly a copy-paste leftover from the aspect line just
above it, which legitimately needs sin/cos since aspect *is* an angle. This
is left unchanged because ``feature_list.npy`` already exists and the models
under ``models/`` were trained against it; silently changing the feature
math here would make the pipeline output disagree with those checkpoints.
Flagged for a human decision, not fixed.
"""
from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import rasterio

from .paths import (
    DEM_CROPPED_TIF, LON_TIF, LAT_TIF, LUCC_CROPPED_TIF, RELIEF_TIF, SLOPE_TIF, ASPECT_TIF, TWI_TIF, SEASON_NAMES,
)

logger = logging.getLogger(__name__)

N_FEATURE_CHANNELS = 30

FEATURE_CHANNEL_NAMES = [
    "年编码", "月编码", "季节编码", "经度", "纬度", "海拔", "坡度", "坡向_sin", "坡向_cos", "地形起伏度",
    "湿度指数", "土地类型_耕地", "土地类型_林地", "土地类型_草地", "土地类型_水域", "土地类型_民用", "土地类型_未利用",
    "过去1个月LST", "过去3个月LST", "过去6个月LST", "过去12个月LST",
    "过去一年LST均值", "过去一年LST标准差", "过去一年LST最大值", "过去一年LST最小值", "过去一年LST中位数",
    "多年同月LST均值", "多年同月LST标准差", "LST逐年变化率", "LST季节变化率",
]
assert len(FEATURE_CHANNEL_NAMES) == N_FEATURE_CHANNELS

# Channels that are already bounded/categorical and should NOT be z-score
# standardized in standardize.py (kept here so the index list can never drift
# out of sync with the channel layout above).
NON_NORMALIZED_CHANNELS = [0, 1, 2, 11, 12, 13, 14, 15, 16]

# The 22-channel "full_feature" input every full_feature model config uses
# (grid or pixel: fusion_st_afn_full/gru_full/lstm_full/convlstm_full),
# plus that timestep's own raw LST appended last by the callers in
# data/datasets.py. Drops the short/mid-term LST-history and past-year-stats
# channels (17-25) -- redundant with the raw 12-month LST window these models
# already attend over -- keeping time/space/terrain/land-use (0-16) and the
# climatology/growth-rate channels (26-29).
FULL_FEATURE_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 26, 27, 28, 29]

# 2026-08-18: alternative to FULL_FEATURE_CHANNELS that keeps all 30
# engineered channels, i.e. does NOT drop 17-25. classical_arrays
# (linear_regression/random_forest/xgboost, see scripts/train.py) has always
# used the unfiltered io.load_normalized_features(...) directly -- the full
# 30 channels, no subsetting -- while every full_feature deep model has only
# ever seen the 22-channel FULL_FEATURE_CHANNELS subset. That's not a neutral
# choice for classical models specifically: they never see a windowed raw-LST
# sequence at all (classical_arrays has no windowing -- one row is one target
# month's feature snapshot), so channels 17-25 (past-1/3/6/12-month LST,
# past-year mean/std/max/min/median) are classical models' ONLY channel for
# recent LST history, not a redundant nice-to-have the way they are for a
# sequence model that already attends over the raw window. And even for
# sequence models, "redundant in principle" assumes the model can reconstruct
# max/min/median from the raw sequence via its recurrent/attention weights --
# order statistics are a known weak spot for smooth gated architectures
# (unlike a mean, which falls out naturally from averaging). Opt in per
# config via `all_feature_channels: true` (see config.py) to test whether
# that asymmetry, not just model capacity, explains part of why full_feature
# deep models have trailed linear_regression/xgboost.
ALL_FEATURE_CHANNELS = list(range(N_FEATURE_CHANNELS))

# 2026-08-18: middle ground between FULL_FEATURE_CHANNELS (22ch) and
# ALL_FEATURE_CHANNELS (31ch). ALL_FEATURE_CHANNELS was tried first
# (fusion_st_afn_full_v2_allfeat.yaml) and came back WORSE than
# FULL_FEATURE_CHANNELS's own v2 result (r2=0.8546 vs 0.8831) -- so bringing
# every dropped channel back is net negative, not net positive. This set
# restores only channels 17-21 (past-1/3/6/12-month LST + past-year mean --
# lag values and a mean, both "smooth" quantities a gated/attention
# architecture can plausibly reconstruct or at least not be confused by)
# while keeping channels 22-25 dropped (past-year std/max/min/median -- the
# order statistics flagged above as the more likely source of the
# all-channels regression, being harder to learn implicitly and more prone
# to acting as noise/distraction for a model that can already attend over
# the raw window). Opt in via `include_lst_history_channels: true` (see
# config.py) -- mutually exclusive in effect with all_feature_channels
# (that one wins if both are set, see scripts/train.py).
FULL_FEATURE_CHANNELS_WITH_LST_HISTORY = list(range(0, 22)) + [26, 27, 28, 29]

# 2026-08-19: data-driven pruning of ALL_FEATURE_CHANNELS (all 30), using a
# Pearson-correlation + mutual-info-regression pass against the actual
# target LST, run on the CURRENT 30-channel schema (300 sampled land pixels
# x 192 train months, train-split only -- see scratchpad
# feature_correlation_mi.py from that session; not checked into the repo,
# rerun if this needs reproducing). This supersedes an older, similar
# analysis in the now-deleted notebooks/数据处理&特征提取/特征分析.ipynb,
# which used a different 24-channel schema (no aspect sin/cos split,
# land-use as a single categorical value) whose indices don't correspond to
# this module's 30-channel one -- that older analysis's conclusions were
# never actually written down (docs/特征报告.txt is a 0-byte file) or acted
# on, so this is the first channel set actually derived from it.
#
# Drops 7 channels, each for one of two reasons:
#   - lowest mutual information with target LST, by a wide margin (an order
#     of magnitude below the rest): 22 (past-year LST std, mi=0.035),
#     28 (LST year-over-year growth rate, mi=0.043),
#     24 (past-year LST min, mi=0.050)
#   - part of a highly-correlated (Pearson |r|>0.9) pair where the other
#     member has higher mutual information, i.e. redundant AND weaker:
#     20 (past-12-month LST, r=0.96 with 26, mi=1.03 vs 26's 1.33),
#     25 (past-year LST median, r=0.91 with 21, mi=0.11 vs 21's 0.14)
#   - aspect sin/cos (7, 8, mi=0.09-0.11) -- low mi, no standout
#     multicollinearity, but consistently near the bottom
# Explicitly NOT dropped despite comparably low mi (0.12-0.14, same cluster
# as several kept channels, no correlated-pair justification the way 20/25
# have): 9 (terrain relief), 0/3/4 (year code/lon/lat) -- singling out one
# of a same-scoring cluster without a structural reason (redundancy) isn't
# well-supported by this analysis; lon/lat specifically are also a live,
# separate hypothesis (per-pixel "identity" features enabling memorization)
# that deserves its own isolated test rather than being bundled in here.
MI_PRUNED_FEATURE_CHANNELS = [c for c in range(N_FEATURE_CHANNELS) if c not in (7, 8, 20, 22, 24, 25, 28)]

# 2026-08-19: intersection of FULL_FEATURE_CHANNELS (22ch) and
# MI_PRUNED_FEATURE_CHANNELS (24ch). FULL_FEATURE_CHANNELS is NOT a subset
# of MI_PRUNED_FEATURE_CHANNELS or vice versa -- FULL_FEATURE_CHANNELS
# already excludes channels 17-25 outright (so 20/22/24/25 are moot for this
# comparison), but it still includes 3 channels MI_PRUNED_FEATURE_CHANNELS's
# analysis flagged as weak on their own merits: 7/8 (aspect sin/cos, the
# lowest-mi channels MI_PRUNED_FEATURE_CHANNELS drops that FULL_FEATURE_
# CHANNELS didn't already exclude) and 28 (LST year-over-year growth rate,
# one of the 3 lowest-mi channels overall). This set is exactly
# FULL_FEATURE_CHANNELS with those 3 removed -- 18 channels -- i.e. "does
# trimming the weakest channels off the already-decent 22-channel baseline
# help further", isolated from every other variable (LST-history
# restoration, full 30-channel restoration) tested in the other variants.
FULL_FEATURE_CHANNELS_MI_TRIMMED = sorted(set(FULL_FEATURE_CHANNELS) & set(MI_PRUNED_FEATURE_CHANNELS))

_MONTH_TO_SEASON = {1: 4, 2: 4, 12: 4, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


def year_code(year: str) -> float:
    return float(int(year) - 2000)


def month_code(month: str) -> float:
    return float(np.sin(2 * np.pi * int(month) / 12))


def season_code(month: str) -> float:
    return float(np.sin(2 * np.pi * _MONTH_TO_SEASON[int(month)] / 12))


def months_before(n: int, year: str, month: str) -> tuple[str, str]:
    y, m = int(year), int(month) - n
    while m <= 0:
        m += 12
        y -= 1
    return str(y), f"{m:02d}"


@dataclasses.dataclass
class StaticRasters:
    """Rasters that don't change month-to-month -- loaded once instead of
    once per (year, month), unlike the original notebook which reopened
    每个 static .tif from disk on every one of its 276 iterations."""

    lon: np.ndarray
    lat: np.ndarray
    dem: np.ndarray
    slope: np.ndarray
    aspect: np.ndarray
    relief: np.ndarray
    twi: np.ndarray
    lucc: np.ndarray

    @classmethod
    def load(cls) -> "StaticRasters":
        def read(path: Path) -> np.ndarray:
            with rasterio.open(path) as src:
                return src.read(1)

        return cls(
            lon=read(LON_TIF), lat=read(LAT_TIF), dem=read(DEM_CROPPED_TIF),
            slope=read(SLOPE_TIF), aspect=read(ASPECT_TIF), relief=read(RELIEF_TIF),
            twi=read(TWI_TIF), lucc=read(LUCC_CROPPED_TIF),
        )


def _read_lst_or_nan(final_dir: Path, year: str, month: str, grid_shape: tuple[int, int]) -> np.ndarray:
    path = final_dir / f"{year}_{month}.tif"
    if not path.exists():
        return np.full(grid_shape, np.nan)
    with rasterio.open(path) as src:
        return src.read(1)


def _past_year_lst_stack(final_dir: Path, year: str, month: str, grid_shape: tuple[int, int]) -> np.ndarray:
    stack = []
    for n in range(1, 13):
        py, pm = months_before(n, year, month)
        stack.append(_read_lst_or_nan(final_dir, py, pm, grid_shape))
    return np.stack(stack, axis=0)  # (12, H, W)


def build_feature_grid(
    year: str,
    month: str,
    static: StaticRasters,
    final_dir: Path,
    monthly_mean_dir: Path,
    monthly_std_dir: Path,
    yearly_growth_dir: Path,
    seasonal_growth_dir: Path,
) -> np.ndarray:
    """Returns (31, H, W): channels 0-29 are the model input features
    (``FEATURE_CHANNEL_NAMES``), channel 30 is this month's actual LST
    (the prediction target -- stored separately as lst_list.npy, not part of
    feature_list.npy)."""
    grid_shape = static.lon.shape
    feature = np.zeros((N_FEATURE_CHANNELS + 1, *grid_shape))

    feature[0].fill(year_code(year))
    feature[1].fill(month_code(month))
    feature[2].fill(season_code(month))
    feature[3] = static.lon
    feature[4] = static.lat
    feature[5] = static.dem
    feature[6] = static.slope
    feature[7] = np.sin(np.radians(static.aspect))
    feature[8] = np.cos(np.radians(static.aspect))
    feature[9] = np.cos(np.radians(static.relief))  # see module docstring
    feature[10] = static.twi
    for cls in range(1, 7):
        feature[10 + cls] = (static.lucc == cls).astype(np.float32)

    for idx, n in ((17, 1), (18, 3), (19, 6), (20, 12)):
        py, pm = months_before(n, year, month)
        feature[idx] = _read_lst_or_nan(final_dir, py, pm, grid_shape)

    past_year = _past_year_lst_stack(final_dir, year, month, grid_shape)
    feature[21] = np.nanmean(past_year, axis=0)
    feature[22] = np.nanstd(past_year, axis=0)
    feature[23] = np.nanmax(past_year, axis=0)
    feature[24] = np.nanmin(past_year, axis=0)
    feature[25] = np.nanmedian(past_year, axis=0)

    with rasterio.open(monthly_mean_dir / f"{year}_{month}.tif") as src:
        feature[26] = src.read(1)
    with rasterio.open(monthly_std_dir / f"{year}_{month}.tif") as src:
        feature[27] = src.read(1)
    with rasterio.open(yearly_growth_dir / f"{year}.tif") as src:
        feature[28] = src.read(1)
    season_name = SEASON_NAMES[_MONTH_TO_SEASON[int(month)]]
    with rasterio.open(seasonal_growth_dir / f"{year}{season_name}.tif") as src:
        feature[29] = src.read(1)

    feature[30] = _read_lst_or_nan(final_dir, year, month, grid_shape)
    return feature


def build_time_series(
    year_range: range,
    month_range: range,
    static: StaticRasters,
    final_dir: Path,
    monthly_mean_dir: Path,
    monthly_std_dir: Path,
    yearly_growth_dir: Path,
    seasonal_growth_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[int, int]]]:
    """Returns (lst_list, feature_list, time_list): lst_list[i] is (H, W),
    feature_list[i] is (H, W, 30) [channel-last, ready to np.stack straight
    into the on-disk array shape], time_list[i] is (year, month)."""
    lst_list, feature_list, time_list = [], [], []
    for year in year_range:
        for month in month_range:
            grid = build_feature_grid(
                str(year), f"{month:02d}", static, final_dir,
                monthly_mean_dir, monthly_std_dir, yearly_growth_dir, seasonal_growth_dir,
            )
            lst_list.append(grid[N_FEATURE_CHANNELS])
            feature_list.append(grid[:N_FEATURE_CHANNELS].transpose(1, 2, 0))
            time_list.append((year, month))
            logger.info("built feature grid for %d-%02d", year, month)
    return lst_list, feature_list, time_list
