#!/usr/bin/env python
"""Heat anomaly detection for an already-trained run (PRD §4.4.1 detection
algorithm + §4.4.2 spatiotemporal distribution analysis).

    python scripts/detect_anomalies.py --run-dir models/linear_regression
    python scripts/detect_anomalies.py --run-dir models/fusion_st_afn_full_v2_mitrimmed
    python scripts/detect_anomalies.py --run-dir models/linear_regression --n-sigma 2

Reconstructs the test-set (2021-01 - 2024-12, 48 consecutive months)
prediction grid the same way scripts/evaluate.py does, computes per-pixel
residuals (actual - predicted), applies a single global n-sigma threshold
(PRD §4.4.1 specifies 3; --n-sigma lets you explore a looser cutoff without
re-running the expensive prediction step -- see below), tracks anomalies
persisting >=3 consecutive months (see src/gba_lst/evaluation/anomaly.py for
why global rather than per-pixel threshold, and how the persistence tracking
works), and writes:

    outputs/anomaly/<run_name>/residual.tif                    (48-band float32 GeoTIFF, NaN nodata -- sigma-independent)
    outputs/anomaly/<run_name>/anomaly_raw_<n>sigma.tif         (48-band uint8 GeoTIFF, 0/1)
    outputs/anomaly/<run_name>/anomaly_tracked_<n>sigma.tif     (48-band uint8 GeoTIFF, 0/1)
    outputs/tables/anomaly_monthly_<run_name>_<n>sigma.csv
    outputs/tables/anomaly_by_year_<run_name>_<n>sigma.csv
    outputs/tables/anomaly_by_season_<run_name>_<n>sigma.csv
    outputs/figures/<run_name>/anomaly_trend_raw_<n>sigma.png
    outputs/figures/<run_name>/anomaly_trend_tracked_<n>sigma.png
    outputs/figures/<run_name>/anomaly_frequency_map_<n>sigma.png

residual.tif doesn't depend on the threshold, so if one already exists for
this run_dir it's reused (read back off disk) instead of re-running model
inference -- makes exploring multiple --n-sigma values on the same run cheap.

Only ``sklearn`` and ``torch_grid`` model kinds are wired up (that's what
linear_regression / fusion_st_afn_full_v2_mitrimmed are) -- torch_pixel isn't
needed yet and raises NotImplementedError rather than guessing at untested
reconstruction logic.
"""
from __future__ import annotations

import argparse
import gc
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gba_lst.config import PROJECT_ROOT, load_data_config, load_model_config
from gba_lst.data import datasets, io, normalize, splits, windowing
from gba_lst.evaluation import anomaly
from gba_lst.features.paths import DEM_CROPPED_TIF
from gba_lst.models.registry import build_model
from gba_lst.training.loop import predict_in_batches

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("detect_anomalies")

MIN_RUN_MONTHS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="e.g. models/linear_regression")
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--n-sigma", type=float, default=3.0, help="threshold = mean + n_sigma*std of test-set residuals (PRD default: 3)")
    return parser.parse_args()


def full_grid_from_flat(flat: np.ndarray, n_samples: int, land_rows: np.ndarray, land_cols: np.ndarray, H: int, W: int) -> np.ndarray:
    """flat: (n_samples * n_land,) sample-major (see windowing.flatten_land) -> (n_samples, H, W), NaN outside land."""
    out = np.full((n_samples, H, W), np.nan, dtype=np.float32)
    out[:, land_rows, land_cols] = flat.reshape(n_samples, len(land_rows))
    return out


def full_grid_from_cropped(cropped: np.ndarray, min_row: int, max_row: int, min_col: int, max_col: int, H: int, W: int) -> np.ndarray:
    """cropped: (n_samples, H_crop, W_crop) -> (n_samples, H, W), NaN outside the crop bbox."""
    out = np.full((cropped.shape[0], H, W), np.nan, dtype=np.float32)
    out[:, min_row:max_row, min_col:max_col] = cropped
    return out


def full_feature_grid_predict(
    model: torch.nn.Module, lst_cropped: np.ndarray, norm_features_mmap: np.ndarray, cropped_mask: np.ndarray,
    sample_range: range, window_length: int, channel_indices: list[int], scaler, device: torch.device, batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Same per-sample window construction as datasets.full_feature_grid_arrays
    + predict_in_batches, but one small batch at a time instead of
    materializing the whole (n_test, T, C, H, W) array up front -- at 19
    channels x 12 timesteps x 48 test samples over this project's cropped
    grid that's ~5.3GB, which doesn't reliably fit within this process's
    observed ~9.6GB RSS ceiling in this sandboxed environment (see
    predict_grids) once lst/landmask/model are already resident
    (norm_features_mmap should be opened with mmap_mode="r" by the caller so
    this only pulls the ~19 windows it actually touches off disk, not the
    full ~4.9GB array).

    Returns (y_true_cropped, y_pred_cropped), each (n_test, H_crop, W_crop),
    y_true NaN outside cropped_mask to match the rest of this script's
    NaN-outside-land convention.
    """
    idx = np.asarray(list(sample_range))
    H, W = lst_cropped.shape[1:]
    C = len(channel_indices) + 1
    y_true = np.empty((len(idx), H, W), dtype=np.float32)
    y_pred = np.empty((len(idx), H, W), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start : start + batch_size]
            n = len(batch_idx)
            X = np.empty((n, window_length, C, H, W), dtype=np.float32)
            for k, i in enumerate(batch_idx):
                # np.ascontiguousarray load-bearing here too -- see the matching
                # comment in data/datasets.py::full_feature_grid_arrays.
                feat_window = np.ascontiguousarray(norm_features_mmap[i : i + window_length][..., channel_indices])
                lst_window = lst_cropped[i : i + window_length]
                combined = np.concatenate([feat_window, lst_window[..., np.newaxis]], axis=-1)
                X[k] = np.moveaxis(combined, -1, 1)
                y_true[start + k] = lst_cropped[i + window_length]
            X = np.nan_to_num(X, nan=0.0)
            X[:, :, -1] = scaler.apply(X[:, :, -1])
            out = model(torch.from_numpy(X).to(device)).cpu().numpy()
            y_pred[start : start + n] = scaler.invert(out[:, 0])
            del X, out  # this process has an observed ~9.6GB RSS ceiling (see
            # predict_grids) well under host "available RAM" -- without this,
            # X (~1GB/batch here) doesn't reliably get reclaimed before the
            # next iteration's allocation and later batches OOM.
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    y_true = np.where(cropped_mask, y_true, np.nan)
    return y_true, y_pred


def predict_grids(model_cfg, data_cfg, run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (y_true_grid, y_pred_grid, land_rows, land_cols) -- each grid
    shaped (48, H, W) with NaN outside land, land_rows/land_cols indexing the
    *full* H x W grid (not a cropped one) so callers don't need to know
    whether this run's model works on a cropped bbox internally."""
    lst = io.load_lst(data_cfg).astype(np.float32)
    landmask = io.load_landmask(data_cfg)
    H, W = landmask.shape
    land_rows, land_cols = windowing.land_pixel_indices(landmask)
    sample_splits = splits.windowed_sample_splits(data_cfg)
    month_splits = splits.target_month_splits(data_cfg)
    n_test = len(month_splits.test)

    if model_cfg.kind == "sklearn":
        import joblib

        model = joblib.load(run_dir / "model.joblib")
        norm_features = io.load_normalized_features(data_cfg)
        X_test, y_test, _ = datasets.classical_arrays(lst, norm_features, landmask, month_splits.test)
        y_pred = model.predict(X_test)
        y_true_grid = full_grid_from_flat(y_test, n_test, land_rows, land_cols, H, W)
        y_pred_grid = full_grid_from_flat(y_pred, n_test, land_rows, land_cols, H, W)

    elif model_cfg.kind == "torch_grid":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        min_row, max_row, min_col, max_col = windowing.landmask_bbox(landmask)
        cropped_mask = landmask[min_row:max_row, min_col:max_col]
        H_crop, W_crop = cropped_mask.shape

        X_windows, y_windows = windowing.make_lst_windows(lst, data_cfg.window_length)
        X_windows = X_windows[:, min_row:max_row, min_col:max_col, :]
        y_windows = y_windows[:, min_row:max_row, min_col:max_col]

        train_land_vals, _, _ = datasets.lst_pixel_arrays(X_windows, y_windows, cropped_mask, sample_splits.train)
        uses_sigmoid_output = model_cfg.name in ("fusion_st_afn", "fusion_st_afn_lite")
        scaler = normalize.fit_minmax(train_land_vals) if uses_sigmoid_output else normalize.fit_standardizer(train_land_vals)

        needs_output_size = model_cfg.name in ("fusion_st_afn", "fusion_st_afn_lite") or (
            model_cfg.name == "convlstm" and model_cfg.params.get("multiscale")
        )
        if needs_output_size:
            import dataclasses

            model_cfg = dataclasses.replace(model_cfg, params={**model_cfg.params, "output_h": H_crop, "output_w": W_crop})

        model = build_model(model_cfg).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))

        if model_cfg.feature_mode == "full_feature":
            # Mirrors scripts/train.py::train_torch_grid's full_feature test-set
            # reconstruction (channel selection, scaling only the appended
            # raw-LST channel -- the engineered channels are already
            # standardized upstream), but streamed batch-by-batch (see
            # full_feature_grid_predict) instead of materializing all 48 test
            # samples' ~5.3GB input tensor at once.
            from train import select_full_feature_channels

            lst_cropped = lst[:, min_row:max_row, min_col:max_col]
            # X_windows/y_windows/train_land_vals (~3.4GB) were only needed to
            # fit the scaler above -- this process has a hard ceiling well
            # under what system-wide "available RAM" suggests (observed ~9.6GB
            # per process in this sandboxed environment, not the host's 33GB),
            # so free them before the batch loop below rather than let them
            # sit alongside 48 test samples' worth of per-batch tensors.
            del X_windows, y_windows, train_land_vals
            gc.collect()
            norm_features_mmap = io.load_normalized_features(data_cfg, mmap_mode="r")[:, min_row:max_row, min_col:max_col, :]
            channel_indices = select_full_feature_channels(model_cfg)
            y_true_cropped, y_pred_cropped = full_feature_grid_predict(
                model, lst_cropped, norm_features_mmap, cropped_mask, sample_splits.test,
                data_cfg.window_length, channel_indices, scaler, device, batch_size=8,
            )
        else:
            X_test, y_test, _ = datasets.grid_arrays(X_windows, y_windows, sample_splits.test)
            X_test = scaler.apply(np.nan_to_num(X_test, nan=0.0))
            pred_s = predict_in_batches(model, X_test, device, batch_size=model_cfg.train.batch_size)
            y_pred_cropped = scaler.invert(pred_s)[:, 0]  # (n_test, H_crop, W_crop)
            y_true_cropped = np.where(cropped_mask, y_test[:, 0], np.nan)

        y_true_grid = full_grid_from_cropped(y_true_cropped, min_row, max_row, min_col, max_col, H, W)
        y_pred_grid = full_grid_from_cropped(y_pred_cropped, min_row, max_row, min_col, max_col, H, W)
        # crop introduced land pixels the model never sees valid data for
        # outside the bbox -- mask pred back down to the *full* landmask so
        # NaN-handling downstream is uniform regardless of model kind.
        outside_full_land = ~landmask
        y_true_grid[:, outside_full_land] = np.nan
        y_pred_grid[:, outside_full_land] = np.nan

    else:
        raise NotImplementedError(f"detect_anomalies.py doesn't handle model kind {model_cfg.kind!r} yet (only sklearn/torch_grid)")

    return y_true_grid, y_pred_grid, land_rows, land_cols


def write_multiband_tif(data: np.ndarray, out_path: Path, template_path: Path, dtype: str, nodata) -> None:
    """data: (bands, H, W). Copies transform/CRS from ``template_path`` (a
    334x445 EPSG:4326 raster already on this project's canonical grid, see
    features/paths.py), overriding only band count/dtype/nodata."""
    with rasterio.open(template_path) as ref:
        profile = ref.profile
    # template is untiled (blockysize=1); its blockxsize=445 tag is only
    # valid for tiled output and GDAL warns-and-ignores it otherwise -- drop
    # both and let GDAL pick its own (harmless) block layout for band count > 1.
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(count=data.shape[0], dtype=dtype, nodata=nodata)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data.astype(dtype))


def _plot_one_trend(x: list[str], y: pd.Series, ylabel: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, marker="o", markersize=3, color="tab:red")
    ax.set_xticks(x[::3])
    ax.set_xticklabels(x[::3], rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trend(monthly: pd.DataFrame, fig_dir: Path, sigma_tag: str) -> None:
    """Two separate charts, not one shared axis -- raw and tracked counts are
    different orders of magnitude (raw regularly in the hundreds, tracked
    usually single digits), so a shared y-axis flattens tracked into an
    almost-invisible line along the bottom."""
    x = [f"{int(r.year)}-{int(r.month):02d}" for r in monthly.itertuples()]
    _plot_one_trend(x, monthly["raw_anomaly_pixels"], "raw anomaly land pixels (= km^2)",
                     "raw anomaly pixels per test month (no persistence requirement)", fig_dir / f"anomaly_trend_raw_{sigma_tag}.png")
    _plot_one_trend(x, monthly["tracked_anomaly_pixels"], "tracked anomaly land pixels (= km^2)",
                     f"tracked anomaly pixels per test month (part of a >= {MIN_RUN_MONTHS}-consecutive-month run)", fig_dir / f"anomaly_trend_tracked_{sigma_tag}.png")


def plot_frequency_map(tracked_mask: np.ndarray, landmask: np.ndarray, out_path: Path, flag_crop_edge: bool) -> None:
    """Tracked anomalies are rare by construction (a global 3-sigma threshold
    sustained for >=3 consecutive months) -- plain imshow(freq) fails in both
    directions this can go: an all-zero freq grid degenerates imshow's
    vmin==vmax==0 normalization into one uniform (non-white, misleadingly
    "there's something here") color across all of land; a handful of nonzero
    pixels among ~96k land pixels are next to invisible at normal map
    resolution. Draw the land outline for context, then scatter just the
    nonzero pixels as visibly-sized markers -- and say explicitly in the
    title when there's nothing to show, rather than let the color scale imply it.

    Pixels sitting exactly on the torch_grid model's input crop boundary
    (see windowing.landmask_bbox) get a distinct hollow marker rather than
    being colored in with the rest: CNN layers see zero-padding just past
    that edge, which regularly biases predictions right at the boundary --
    a "tracked anomaly" there is at least as likely to be that padding
    artifact as a real one, so it's flagged rather than folded in as if it
    were equally trustworthy (found by inspecting this project's own
    fusion_st_afn_full_v2_mitrimmed result: 3 of 8 tracked pixels, including
    the single highest-frequency one, sat exactly on row 0 of the crop).

    ``flag_crop_edge`` gates this entirely -- pass True only for torch_grid
    models. sklearn/torch_pixel models score every land pixel independently
    (no convolution, no spatial crop, no zero-padding), so being at the
    landmask's own geographic bounding-box edge has no special meaning for
    them; flagging it there would falsely blame a real result on a CNN
    artifact that mechanism doesn't even exist for that model kind."""
    freq = tracked_mask.sum(axis=0).astype(np.float32)
    rows, cols = np.where((freq > 0) & landmask)
    max_freq = int(freq[rows, cols].max()) if len(rows) else 0

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(np.where(landmask, 0.3, np.nan), cmap="Greys", vmin=0, vmax=1)
    if max_freq > 0:
        if flag_crop_edge:
            min_row, max_row, min_col, max_col = windowing.landmask_bbox(landmask)
            on_crop_edge = (rows == min_row) | (rows == max_row - 1) | (cols == min_col) | (cols == max_col - 1)
        else:
            on_crop_edge = np.zeros(len(rows), dtype=bool)
        sizes = 12 + 40 * (freq[rows, cols] / max_freq)

        interior = ~on_crop_edge
        if interior.any():
            sc = ax.scatter(
                cols[interior], rows[interior], c=freq[rows[interior], cols[interior]], cmap="Reds",
                vmin=1, vmax=max_freq, s=sizes[interior], edgecolors="black", linewidths=0.4, zorder=3,
            )
            plt.colorbar(sc, ax=ax, label="months tracked as anomalous")
        if on_crop_edge.any():
            ax.scatter(
                cols[on_crop_edge], rows[on_crop_edge], facecolors="none", edgecolors="red", marker="s",
                linewidths=1.2, s=sizes[on_crop_edge] + 25, zorder=4,
                label="on model input crop edge -- likely CNN padding artifact",
            )
            ax.legend(loc="lower right", fontsize=7, framealpha=0.9)
        title = f"{len(rows)} land pixels ever tracked (max {max_freq}/{tracked_mask.shape[0]} test months)"
        if flag_crop_edge:
            title = f"{int(interior.sum())} interior + {int(on_crop_edge.sum())} edge-flagged land pixels ever tracked (max {max_freq}/{tracked_mask.shape[0]} test months)"
        ax.set_title(title)
    else:
        ax.set_title(f"no pixel tracked as anomalous (>= {MIN_RUN_MONTHS} consecutive months) in {tracked_mask.shape[0]} test months")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else PROJECT_ROOT / args.run_dir
    run_name = run_dir.name
    model_cfg = load_model_config(run_dir / "config_used.yaml")
    data_cfg = load_data_config(args.data_config)
    landmask = io.load_landmask(data_cfg)
    land_rows, land_cols = windowing.land_pixel_indices(landmask)
    sigma_tag = f"{args.n_sigma:g}sigma"

    anomaly_dir = PROJECT_ROOT / "outputs" / "anomaly" / run_name
    residual_path = anomaly_dir / "residual.tif"
    if residual_path.exists():
        # residual doesn't depend on the threshold -- reuse it instead of
        # re-running (GPU) model inference just to try a different --n-sigma.
        logger.info("[%s] reusing existing %s instead of re-running inference", run_name, residual_path.relative_to(PROJECT_ROOT))
        with rasterio.open(residual_path) as src:
            residual_grid = src.read()
    else:
        logger.info("[%s] reconstructing test-set prediction grid", run_name)
        y_true_grid, y_pred_grid, land_rows, land_cols = predict_grids(model_cfg, data_cfg, run_dir)
        residual_grid = y_true_grid - y_pred_grid  # actual - predicted, per PRD §4.4.1
        write_multiband_tif(residual_grid, residual_path, DEM_CROPPED_TIF, dtype="float32", nodata=np.nan)

    threshold = anomaly.global_threshold(residual_grid, n_sigma=args.n_sigma)
    logger.info("[%s] global %.4g-sigma threshold = %.4f degC", run_name, args.n_sigma, threshold)
    raw_mask = anomaly.detect_raw_anomalies(residual_grid, threshold)
    tracked_mask = anomaly.track_persistent_anomalies(raw_mask, min_run=MIN_RUN_MONTHS)

    logger.info("[%s] building rook adjacency over %d land pixels for Moran's I", run_name, len(land_rows))
    adjacency = anomaly.rook_adjacency(landmask)
    time_arr = np.load(data_cfg.resolve("time_path"))
    month_splits = splits.target_month_splits(data_cfg)
    monthly = anomaly.monthly_stats(raw_mask, tracked_mask, land_rows, land_cols, adjacency, time_arr, month_splits.test)
    by_year = anomaly.aggregate_by_year(monthly)
    by_season = anomaly.aggregate_by_season(monthly)

    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(tables_dir / f"anomaly_monthly_{run_name}_{sigma_tag}.csv", index=False, encoding="utf-8-sig")
    by_year.to_csv(tables_dir / f"anomaly_by_year_{run_name}_{sigma_tag}.csv", index=False, encoding="utf-8-sig")
    by_season.to_csv(tables_dir / f"anomaly_by_season_{run_name}_{sigma_tag}.csv", index=False, encoding="utf-8-sig")

    write_multiband_tif(raw_mask.astype(np.uint8), anomaly_dir / f"anomaly_raw_{sigma_tag}.tif", DEM_CROPPED_TIF, dtype="uint8", nodata=255)
    write_multiband_tif(tracked_mask.astype(np.uint8), anomaly_dir / f"anomaly_tracked_{sigma_tag}.tif", DEM_CROPPED_TIF, dtype="uint8", nodata=255)

    fig_dir = PROJECT_ROOT / "outputs" / "figures" / run_name
    plot_trend(monthly, fig_dir, sigma_tag)
    plot_frequency_map(tracked_mask, landmask, fig_dir / f"anomaly_frequency_map_{sigma_tag}.png", flag_crop_edge=(model_cfg.kind == "torch_grid"))

    logger.info(
        "[%s] (%s) raw anomaly pixel-months=%d, tracked (>=%d consecutive)=%d, mean monthly Moran's I=%.4f",
        run_name, sigma_tag, int(monthly["raw_anomaly_pixels"].sum()), MIN_RUN_MONTHS,
        int(monthly["tracked_anomaly_pixels"].sum()), float(monthly["morans_i_raw"].mean()),
    )
    logger.info("[%s] wrote GeoTIFFs to %s, tables to %s, figures to %s",
                run_name, anomaly_dir.relative_to(PROJECT_ROOT), tables_dir.relative_to(PROJECT_ROOT), fig_dir.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
