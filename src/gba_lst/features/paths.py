"""Single source of truth for every raw/interim/processed path the feature
pipeline reads or writes.

Every notebook in the old codebase spelled these paths out by hand
(``Project_Root/"data"/"processed"/"..."``), so a rename in one notebook
silently broke every downstream notebook that still used the old name (this
is how notebooks/数据处理&特征提取/DEM特征提取：湿度指数.ipynb ended up writing to
``processed/湿度指数.tif`` while reading back from
``processed/DEM特征/湿度指数.tif``). Importing from here instead means a rename
only has to happen in one place.
"""
from __future__ import annotations

from ..config import PROJECT_ROOT

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS_TABLES = PROJECT_ROOT / "outputs" / "tables"

# --- raw inputs (not version-controlled -- see project README) -------------
RAW_LST_DIR = DATA_RAW / "LST全天逐月（2000-2024）"
RAW_LUCC_ADF = DATA_RAW / "土地利用_土地覆盖" / "2020年" / "2020年" / "ld2020" / "hdr.adf"
RAW_DEM_ADF = DATA_RAW / "高程DEM" / "dem_1km" / "dem_1km" / "dem_1km" / "hdr.adf"

# --- interim (intermediate rasters, not the final per-pixel features) ------
LST_CROPPED_DIR = DATA_INTERIM / "LST裁剪大湾区"
LANDMASK_PATH = DATA_INTERIM / "landmask.npy"
# "cleanly" filled months only (<20% missing) -- see features.lst_gapfill.
# Severely-missing months are filled straight into LST_FILLED_DIR instead,
# since they need the (later-computed) growth-rate features as an input.
LST_GAPFILLED_CLEAN_DIR = DATA_INTERIM / "插值后LST（缺失月份）"
DEM_METRIC_TIF = DATA_INTERIM / "裁剪后DEM_米制.tif"
SLOPE_METRIC_TIF = DATA_INTERIM / "坡度_米制.tif"
ASPECT_METRIC_TIF = DATA_INTERIM / "坡向_米制.tif"
RELIEF_METRIC_TIF = DATA_INTERIM / "地形起伏度_米制.tif"
DEM_FILLED_TIF = DATA_INTERIM / "DEM_填洼.tif"  # depression-filled DEM (whitebox fill_depressions)
FLOW_ACCUM_TIF = DATA_INTERIM / "汇流累计.tif"
TWI_METRIC_TIF = DATA_INTERIM / "湿度指数_米制.tif"

# --- processed (final, EPSG:4326, 334x445 grid matching the LST rasters) ---
DEM_CROPPED_TIF = DATA_PROCESSED / "DEM裁剪大湾区.tif"
LUCC_CROPPED_TIF = DATA_PROCESSED / "土地利用裁剪大湾区.tif"
LON_TIF = DATA_PROCESSED / "经度.tif"
LAT_TIF = DATA_PROCESSED / "纬度.tif"
DEM_FEATURE_DIR = DATA_PROCESSED / "DEM特征"  # 坡度.tif / 坡向.tif / 地形起伏度.tif / 湿度指数.tif
SLOPE_TIF = DEM_FEATURE_DIR / "坡度.tif"
ASPECT_TIF = DEM_FEATURE_DIR / "坡向.tif"
RELIEF_TIF = DEM_FEATURE_DIR / "地形起伏度.tif"
TWI_TIF = DEM_FEATURE_DIR / "湿度指数.tif"

# final, gap-filled LST -- every month, every land pixel valid, ocean = NaN
LST_FILLED_DIR = DATA_PROCESSED / "插值后LST"
MONTHLY_LST_MEAN_DIR = DATA_PROCESSED / "月LST平均值"  # per (year, month): mean over years < year
MONTHLY_LST_STD_DIR = DATA_PROCESSED / "月LST标准差"
YEARLY_GROWTH_DIR = DATA_PROCESSED / "LST逐年变化率"  # per year: slope of yearly-mean LST regressed on years < year
SEASONAL_GROWTH_DIR = DATA_PROCESSED / "LST季节变化率"

FEATURE_LIST_PATH = DATA_PROCESSED / "feature_list.npy"
LST_LIST_PATH = DATA_PROCESSED / "lst_list.npy"
TIME_LIST_PATH = DATA_PROCESSED / "time_list.npy"
NORMALIZED_FEATURE_LIST_PATH = DATA_PROCESSED / "normalized_feature_list.npy"

LUCC_STATS_CSV = OUTPUTS_TABLES / "土地类型占比统计.csv"
LST_MISSING_STATS_CSV = OUTPUTS_TABLES / "LST缺失率统计.csv"

# --- shared geographic constants --------------------------------------------
# Greater Bay Area crop bounds in EPSG:4326 (left, bottom, right, top).
GBA_BOUNDS_4326 = (111.0, 21.0, 115.0, 24.0)
# Exact output grid every processed/EPSG:4326 raster is warped onto (334 rows x
# 445 cols) -- slightly different bottom bound than the crop bounds above
# because gdal.Warp's outputBounds must match the reference LST grid exactly,
# not the nominal 21.0 degrees N used for the initial rasterio crop.
GBA_OUTPUT_BOUNDS_4326 = (111.0, 20.9996269510408, 114.99750301433187, 24.0)
GBA_GRID_WIDTH = 445
GBA_GRID_HEIGHT = 334
METRIC_CRS = "EPSG:32649"  # UTM zone 49N -- used for slope/aspect/relief/TWI, which need metric distances

SEASON_NAMES = {1: "春季", 2: "夏季", 3: "秋季", 4: "冬季"}
SEASON_MONTHS = {1: ["03", "04", "05"], 2: ["06", "07", "08"], 3: ["09", "10", "11"], 4: ["12", "01", "02"]}
LUCC_CLASS_NAMES = {1: "耕地", 2: "林地", 3: "草地", 4: "水域", 5: "民用", 6: "未利用"}
