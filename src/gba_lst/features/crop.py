"""Stage 2: crop the raw monthly LST rasters down to the Greater Bay Area.

Ports notebooks/数据处理&特征提取/LST裁剪大湾区.ipynb.
"""
from __future__ import annotations

import logging
from pathlib import Path

import rasterio
from rasterio.windows import from_bounds

from .paths import GBA_BOUNDS_4326

logger = logging.getLogger(__name__)


def crop_to_gba(input_file: Path, output_file: Path) -> None:
    with rasterio.open(input_file) as src:
        window = from_bounds(*GBA_BOUNDS_4326, src.transform)
        data = src.read(1, window=window)
        transform = src.window_transform(window)
        profile = src.profile
        profile.update(height=data.shape[0], width=data.shape[1], transform=transform)
        with rasterio.open(output_file, "w", **profile) as dst:
            dst.write(data, 1)


def batch_crop_lst(input_folder: Path, output_folder: Path) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)
    files = sorted(input_folder.glob("*.tif"))
    for input_file in files:
        output_file = output_folder / input_file.name
        try:
            crop_to_gba(input_file, output_file)
        except Exception:
            # Logged with the full traceback (unlike the original notebook's
            # bare `print`) so a bad month is visible in the run log instead
            # of silently vanishing from the cropped output directory.
            logger.exception("failed to crop %s", input_file)
        else:
            logger.info("cropped %s -> %s", input_file.name, output_file)
