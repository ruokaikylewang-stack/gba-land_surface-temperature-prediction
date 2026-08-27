#!/usr/bin/env python
"""Standalone re-evaluation + visualization for an already-trained run.

    python scripts/evaluate.py --run-dir models/fusion_st_afn
    python scripts/evaluate.py --run-dir models/random_forest

Rebuilds the test split from scratch and reloads the saved checkpoint, so
running this should reproduce the metrics scripts/train.py already wrote to
metrics.json -- a cheap reproducibility check -- and additionally saves a
figure to outputs/figures/<run_name>/.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gba_lst.config import PROJECT_ROOT, load_data_config, load_model_config
from gba_lst.data import datasets, io, normalize, splits, windowing
from gba_lst.evaluation.evaluate import evaluate_with_baselines
from gba_lst.evaluation.visualize import plot_prediction_panel, plot_scatter
from gba_lst.features.feature_dataset import FULL_FEATURE_CHANNELS
from gba_lst.models.registry import build_model
from gba_lst.training.loop import predict_in_batches

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="e.g. models/fusion_st_afn")
    parser.add_argument("--data-config", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else PROJECT_ROOT / args.run_dir
    run_name = run_dir.name
    model_cfg = load_model_config(run_dir / "config_used.yaml")
    data_cfg = load_data_config(args.data_config)
    fig_dir = PROJECT_ROOT / "outputs" / "figures" / run_name

    lst = io.load_lst(data_cfg).astype(np.float32)
    landmask = io.load_landmask(data_cfg)
    sample_splits = splits.windowed_sample_splits(data_cfg)
    month_splits = splits.target_month_splits(data_cfg)

    if model_cfg.kind == "sklearn":
        import joblib

        model = joblib.load(run_dir / "model.joblib")
        norm_features = io.load_normalized_features(data_cfg)
        X_test, y_test, _ = datasets.classical_arrays(lst, norm_features, landmask, month_splits.test)
        y_pred = model.predict(X_test)
        metrics_by_kind = evaluate_with_baselines(y_test, y_pred, lst_window=None)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y_test), size=min(5000, len(y_test)), replace=False)
        plot_scatter(y_test[idx], y_pred[idx], fig_dir / "scatter.png", r2=metrics_by_kind["model"].r2)

    elif model_cfg.kind == "torch_pixel":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_cfg.feature_mode == "lst_only":
            X_windows, y_windows = windowing.make_lst_windows(lst, data_cfg.window_length)
            X_train, _, _ = datasets.lst_pixel_arrays(X_windows, y_windows, landmask, sample_splits.train)
            X_test, y_test, _ = datasets.lst_pixel_arrays(X_windows, y_windows, landmask, sample_splits.test)
            scaler = normalize.fit_standardizer(X_train)
            X_in = scaler.apply(X_test)[..., np.newaxis]
            lst_window = X_test
        else:
            # np.ascontiguousarray is load-bearing -- see the matching comment
            # in data/datasets.py::full_feature_grid_arrays.
            norm_features = np.ascontiguousarray(io.load_normalized_features(data_cfg)[..., FULL_FEATURE_CHANNELS])
            train_lst_vals, _, _ = datasets.lst_pixel_arrays(*windowing.make_lst_windows(lst, data_cfg.window_length), landmask, sample_splits.train)
            scaler = normalize.fit_standardizer(train_lst_vals)
            X_test, y_test, _ = datasets.full_feature_pixel_arrays(lst, norm_features, landmask, sample_splits.test, data_cfg.window_length)
            lst_window = X_test[..., -1].copy()  # independent copy -- frees us to scale X_test in place below
            X_test[..., -1] = scaler.apply(X_test[..., -1])
            X_in = X_test

        model = build_model(model_cfg).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
        pred_s = predict_in_batches(model, X_in, device, batch_size=8192).flatten()
        y_pred = scaler.invert(pred_s)
        metrics_by_kind = evaluate_with_baselines(y_test, y_pred, lst_window)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y_test), size=min(5000, len(y_test)), replace=False)
        plot_scatter(y_test[idx], y_pred[idx], fig_dir / "scatter.png", r2=metrics_by_kind["model"].r2)

    elif model_cfg.kind == "torch_grid":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        min_row, max_row, min_col, max_col = windowing.landmask_bbox(landmask)
        cropped_mask = landmask[min_row:max_row, min_col:max_col]

        X_windows, y_windows = windowing.make_lst_windows(lst, data_cfg.window_length)
        X_windows = X_windows[:, min_row:max_row, min_col:max_col, :]
        y_windows = y_windows[:, min_row:max_row, min_col:max_col]

        train_land_vals, _, _ = datasets.lst_pixel_arrays(X_windows, y_windows, cropped_mask, sample_splits.train)
        uses_sigmoid_output = model_cfg.name in ("fusion_st_afn", "fusion_st_afn_lite")
        scaler = normalize.fit_minmax(train_land_vals) if uses_sigmoid_output else normalize.fit_standardizer(train_land_vals)

        X_test, y_test, _ = datasets.grid_arrays(X_windows, y_windows, sample_splits.test)

        model = build_model(model_cfg).to(device)
        model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
        # ocean pixels are 100% NaN in lst_list.npy -- zero-fill before feeding
        # into the model (Conv2d/BatchNorm would otherwise spread NaN into
        # land predictions near the coast even though the loss masks it out)
        pred_s = predict_in_batches(model, scaler.apply(np.nan_to_num(X_test, nan=0.0)), device, batch_size=model_cfg.train.batch_size)
        y_pred = scaler.invert(pred_s)

        land_rows, land_cols = windowing.land_pixel_indices(cropped_mask)
        y_true_flat = y_test[:, 0, land_rows, land_cols].reshape(-1)
        y_pred_flat = y_pred[:, 0, land_rows, land_cols].reshape(-1)
        X_test_pixel, _, _ = datasets.lst_pixel_arrays(X_windows, y_windows, cropped_mask, sample_splits.test)
        metrics_by_kind = evaluate_with_baselines(y_true_flat, y_pred_flat, X_test_pixel)

        plot_prediction_panel(y_test[0, 0], y_pred[0, 0], cropped_mask, fig_dir / "prediction_panel.png", r2=metrics_by_kind["model"].r2)

    else:
        raise ValueError(f"unknown model kind: {model_cfg.kind!r}")

    for kind, m in metrics_by_kind.items():
        logger.info("[%s] rmse=%.4f mae=%.4f r2=%.4f mape=%.2f%% n=%d", kind, m.rmse, m.mae, m.r2, m.mape, m.n)
    logger.info("figure(s) written to %s", fig_dir.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
