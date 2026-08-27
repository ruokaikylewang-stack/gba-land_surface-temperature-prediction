#!/usr/bin/env python
"""Config-driven training entry point.

    python scripts/train.py --config configs/models/lstm.yaml
    python scripts/train.py --config configs/models/random_forest.yaml --smoke

Every model -- classical or deep learning, LST-only or full-feature, per-pixel
or full-grid -- goes through this one script. What differs between them is
just which arrays get built and which of train_sklearn/train_torch_pixel/
train_torch_grid handles the run; the split boundaries, checkpoint layout,
and results table are shared.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gba_lst.config import DataConfig, ModelConfig, PROJECT_ROOT, load_data_config, load_model_config
from gba_lst.data import datasets, io, normalize, sample_weights, splits, windowing
from gba_lst.evaluation import report
from gba_lst.evaluation.error_analysis import save_error_breakdowns
from gba_lst.evaluation.evaluate import evaluate_with_baselines
from gba_lst.evaluation.runtime import measure_inference, model_size_bytes
from gba_lst.evaluation.visualize import plot_learning_curve
from gba_lst.features.feature_dataset import (
    ALL_FEATURE_CHANNELS, FULL_FEATURE_CHANNELS, FULL_FEATURE_CHANNELS_MI_TRIMMED, FULL_FEATURE_CHANNELS_WITH_LST_HISTORY,
    MI_PRUNED_FEATURE_CHANNELS,
)
from gba_lst.models.registry import build_model
from gba_lst.training.loop import predict_in_batches, train_torch_model
from gba_lst.training.seed import get_device, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="path to a configs/models/*.yaml file")
    parser.add_argument("--data-config", type=Path, default=None, help="defaults to configs/data.yaml")
    parser.add_argument("--output-dir", type=Path, default=None, help="defaults to models/<config-stem>")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny run (1-2 epochs / a handful of trees) to sanity-check shapes and wiring, not for real results",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="skip writing to outputs/tables/model_comparison.csv (always implied by --smoke)",
    )
    return parser.parse_args()


def run_name_for(config_path: Path) -> str:
    return config_path.stem


def select_full_feature_channels(model_cfg: ModelConfig) -> list[int]:
    """Which engineered-feature channel subset a full_feature torch model
    (pixel or grid) trains on -- see feature_dataset.py for what each set
    contains and why. all_feature_channels wins if both flags are set."""
    if model_cfg.all_feature_channels:
        return ALL_FEATURE_CHANNELS
    if model_cfg.include_lst_history_channels:
        return FULL_FEATURE_CHANNELS_WITH_LST_HISTORY
    if model_cfg.mi_pruned_channels:
        return MI_PRUNED_FEATURE_CHANNELS
    if model_cfg.mi_trimmed_channels:
        return FULL_FEATURE_CHANNELS_MI_TRIMMED
    return FULL_FEATURE_CHANNELS


def save_run_config(model_cfg: ModelConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dataclasses.asdict(model_cfg), f, allow_unicode=True, sort_keys=False)


def save_metrics(metrics_by_kind: dict, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.as_dict() for k, v in metrics_by_kind.items()}
    if extra:
        payload.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_history(history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ---------------------------------------------------------------------------
# sklearn models (linear regression / random forest / xgboost)
# ---------------------------------------------------------------------------
def _sklearn_learning_curve(model_cfg: ModelConfig, params: dict, X_train, y_train, w_train, X_val, y_val, seed: int):
    """Returns (history: list[dict], x_key, x_label, final_model). The
    "more training" axis differs by model family: linear regression has no
    iterative fit, so we vary training-set size (the classic bias/variance
    diagnostic); random forest and xgboost are both iterative (more trees /
    more boosting rounds), so we track train/val error as that count grows,
    reusing the same final model instead of double-fitting."""
    rng = np.random.default_rng(seed)

    if model_cfg.name == "linear_regression":
        from sklearn.linear_model import LinearRegression

        fractions = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
        n = len(y_train)
        history = []
        final_model = None
        for frac in fractions:
            size = max(1000, int(n * frac))
            idx = rng.choice(n, size=size, replace=False)
            m = LinearRegression().fit(X_train[idx], y_train[idx], sample_weight=w_train[idx])
            train_rmse = float(np.sqrt(np.mean((m.predict(X_train[idx]) - y_train[idx]) ** 2)))
            val_rmse = float(np.sqrt(np.mean((m.predict(X_val) - y_val) ** 2)))
            history.append({"train_size": size, "train_fraction": frac, "train_rmse": train_rmse, "val_rmse": val_rmse})
            if frac == 1.0:
                final_model = m
        return history, "train_fraction", "训练集样本占比", final_model

    if model_cfg.name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        target_n = params.get("n_estimators", 100)
        steps = sorted(set(min(s, target_n) for s in (10, 25, 50, 75, 100)) | {target_n})
        rf_params = {**params, "warm_start": True, "n_estimators": steps[0]}
        model = RandomForestRegressor(**rf_params)
        eval_train_idx = rng.choice(len(y_train), size=min(len(y_train), 300_000), replace=False)
        eval_val_idx = rng.choice(len(y_val), size=min(len(y_val), 300_000), replace=False)
        history = []
        for step in steps:
            model.n_estimators = step
            model.fit(X_train, y_train, sample_weight=w_train)
            train_rmse = float(np.sqrt(np.mean((model.predict(X_train[eval_train_idx]) - y_train[eval_train_idx]) ** 2)))
            val_rmse = float(np.sqrt(np.mean((model.predict(X_val[eval_val_idx]) - y_val[eval_val_idx]) ** 2)))
            history.append({"n_estimators": step, "train_rmse": train_rmse, "val_rmse": val_rmse})
            logger.info("random_forest warm-start n_estimators=%d train_rmse=%.4f val_rmse=%.4f", step, train_rmse, val_rmse)
        return history, "n_estimators", "树的数量", model

    if model_cfg.name == "xgboost":
        eval_train_idx = rng.choice(len(y_train), size=min(len(y_train), 200_000), replace=False)
        eval_val_idx = rng.choice(len(y_val), size=min(len(y_val), 300_000), replace=False)
        model = build_model(dataclasses.replace(model_cfg, params={**params, "eval_metric": "rmse"}))
        model.fit(
            X_train, y_train, sample_weight=w_train,
            eval_set=[(X_train[eval_train_idx], y_train[eval_train_idx]), (X_val[eval_val_idx], y_val[eval_val_idx])],
            verbose=False,
        )
        evals = model.evals_result()
        metric_name = next(iter(evals["validation_0"]))
        train_curve, val_curve = evals["validation_0"][metric_name], evals["validation_1"][metric_name]
        history = [
            {"round": i, "train_rmse": t, "val_rmse": v}
            for i, (t, v) in enumerate(zip(train_curve, val_curve), start=1)
        ]
        return history, "round", "boosting 轮数", model

    return [], None, None, None


def train_sklearn(data_cfg: DataConfig, model_cfg: ModelConfig, run_name: str, output_dir: Path, smoke: bool, report_results: bool = True) -> None:
    import joblib

    lst = io.load_lst(data_cfg).astype(np.float32)
    norm_features = io.load_normalized_features(data_cfg)
    landmask = io.load_landmask(data_cfg)
    month_splits = splits.target_month_splits(data_cfg)
    month_weight = sample_weights.month_weights(io.load_time(data_cfg))

    logger.info("building classical (per-month, all land pixels) arrays for %s", run_name)
    # Only the train split is down-weighted for severely-missing/gap-filled
    # months (see data/sample_weights.py) -- val/test stay unweighted so
    # model selection and reported metrics reflect true predictive quality.
    X_train, y_train, w_train = datasets.classical_arrays(lst, norm_features, landmask, month_splits.train, month_weight)
    X_val, y_val, _ = datasets.classical_arrays(lst, norm_features, landmask, month_splits.val)
    X_test, y_test, _ = datasets.classical_arrays(lst, norm_features, landmask, month_splits.test)
    logger.info("train=%s val=%s test=%s", X_train.shape, X_val.shape, X_test.shape)

    params = dict(model_cfg.params)
    if smoke:
        params = {**params, "n_estimators": 5, "max_depth": 3} if "n_estimators" in params else params

    if smoke:
        model = build_model(dataclasses.replace(model_cfg, params=params))
        if model_cfg.name == "xgboost":
            model.fit(X_train, y_train, sample_weight=w_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train, sample_weight=w_train)
    else:
        logger.info("fitting %s learning curve (train-size or iteration axis)", model_cfg.name)
        history, x_key, x_label, model = _sklearn_learning_curve(model_cfg, params, X_train, y_train, w_train, X_val, y_val, model_cfg.train.seed)
        if history:
            save_history(history, output_dir / "history.json")
            plot_learning_curve(
                [h[x_key] for h in history], [h["train_rmse"] for h in history], [h["val_rmse"] for h in history],
                x_label=x_label, y_label="RMSE (°C)",
                out_path=PROJECT_ROOT / "outputs" / "figures" / run_name / "learning_curve.png",
                title=f"{run_name} learning curve",
            )

    val_pred = model.predict(X_val)
    logger.info("val RMSE: %.4f", np.sqrt(np.mean((val_pred - y_val) ** 2)))

    (y_pred, inference_stats) = measure_inference(lambda: model.predict(X_test), n_samples=len(y_test))
    lst_window_test = None  # classical models don't have a windowed LST history to build baselines from
    metrics_by_kind = evaluate_with_baselines(y_test, y_pred, lst_window_test)
    for kind, m in metrics_by_kind.items():
        logger.info("[%s] rmse=%.4f mae=%.4f r2=%.4f", kind, m.rmse, m.mae, m.r2)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    save_run_config(model_cfg, output_dir / "config_used.yaml")
    save_metrics(
        metrics_by_kind, output_dir / "metrics.json",
        extra={"runtime": inference_stats, "model_size_bytes": model_size_bytes(output_dir / "model.joblib")},
    )
    if not smoke:
        save_error_breakdowns(y_test, y_pred, data_cfg, landmask, n_samples=len(month_splits.test), month_range=month_splits.test, run_name=run_name, tables_dir=PROJECT_ROOT / "outputs" / "tables")
    if report_results:
        report.append_result(
            run_name=run_name,
            architecture=model_cfg.name,
            feature_mode=model_cfg.feature_mode,
            n_train=len(y_train),
            n_val=len(y_val),
            n_test=len(y_test),
            metrics=metrics_by_kind["model"],
            checkpoint=str((output_dir / "model.joblib").relative_to(PROJECT_ROOT)),
        )


# ---------------------------------------------------------------------------
# per-pixel torch models (LSTM / GRU, LST-only or full-feature)
# ---------------------------------------------------------------------------
def train_torch_pixel(data_cfg: DataConfig, model_cfg: ModelConfig, run_name: str, output_dir: Path, smoke: bool, report_results: bool = True) -> None:
    set_seed(model_cfg.train.seed)
    device = get_device()
    logger.info("device: %s", device)

    lst = io.load_lst(data_cfg).astype(np.float32)
    landmask = io.load_landmask(data_cfg)
    sample_splits = splits.windowed_sample_splits(data_cfg)
    epochs = 1 if smoke else model_cfg.train.epochs
    # Only the train split is down-weighted for severely-missing/gap-filled
    # months (see data/sample_weights.py) -- val/test stay unweighted so
    # early stopping and reported metrics reflect true predictive quality.
    target_weight = windowing.target_weights(sample_weights.month_weights(io.load_time(data_cfg)), data_cfg.window_length)

    if model_cfg.feature_mode == "lst_only":
        X_windows, y_windows = windowing.make_lst_windows(lst, data_cfg.window_length)
        X_train, y_train, w_train = datasets.lst_pixel_arrays(X_windows, y_windows, landmask, sample_splits.train, target_weight)
        X_val, y_val, _ = datasets.lst_pixel_arrays(X_windows, y_windows, landmask, sample_splits.val)
        X_test, y_test, _ = datasets.lst_pixel_arrays(X_windows, y_windows, landmask, sample_splits.test)

        lst_window_test = X_test.copy()  # (rows, window_length), raw units -- for persistence/climatology baselines

        scaler = normalize.fit_standardizer(X_train)
        X_train, X_val, X_test = scaler.apply(X_train), scaler.apply(X_val), scaler.apply(X_test)
        y_train_s, y_val_s = scaler.apply(y_train), scaler.apply(y_val)

        X_train, X_val = X_train[..., np.newaxis], X_val[..., np.newaxis]
        logger.info("train=%s val=%s test=%s", X_train.shape, X_val.shape, X_test.shape)

        train_loader = datasets.make_loader(X_train, y_train_s, model_cfg.train.batch_size, shuffle=True, w=w_train)
        val_loader = list(datasets.make_loader(X_val, y_val_s, model_cfg.train.batch_size, shuffle=False))
        train_batches_fn = lambda: train_loader  # noqa: E731  (fixed in-RAM dataset -- fine to reuse the same DataLoader)

    elif model_cfg.feature_mode == "full_feature":
        # same channel selection as the torch_grid full_feature configs
        # (see FULL_FEATURE_CHANNELS / ALL_FEATURE_CHANNELS above) -- keeps
        # "full_feature" meaning one consistent input definition across
        # pixel and grid models. np.ascontiguousarray is load-bearing -- see
        # the matching comment in data/datasets.py::full_feature_grid_arrays
        # for why a bare `arr[..., gapped_index_list]` is not safe to use
        # as-is here.
        channel_indices = select_full_feature_channels(model_cfg)
        norm_features = np.ascontiguousarray(io.load_normalized_features(data_cfg)[..., channel_indices])
        if model_cfg.normalize_time_channel:
            # Channel 0 (year code = year - 2000) is the one full_feature
            # channel with a genuinely large, non-zero-centered raw range
            # (~3-24 over 2003-2018) -- every other channel is either
            # z-scored upstream already, or naturally well-scaled (month/
            # season code are sin() outputs in [-1,1], land-use is one-hot
            # 0/1). It's a per-month scalar broadcast across the whole grid,
            # not per-pixel data, so its train-only mean/std can be computed
            # directly from the calendar years touched by any training
            # window's 12-month input, without sampling the array itself.
            time_arr = io.load_time(data_cfg)
            train_months = range(0, sample_splits.train.stop + data_cfg.window_length)
            year_codes_train = time_arr[list(train_months), 0].astype(np.float32) - 2000.0
            year_mean, year_std = float(year_codes_train.mean()), float(year_codes_train.std())
            norm_features[..., 0] = (norm_features[..., 0] - year_mean) / (year_std + 1e-8)
        train_lst_vals, _, _ = datasets.lst_pixel_arrays(*windowing.make_lst_windows(lst, data_cfg.window_length), landmask, sample_splits.train)
        scaler = normalize.fit_standardizer(train_lst_vals)

        X_val, y_val, _ = datasets.full_feature_pixel_arrays(lst, norm_features, landmask, sample_splits.val, data_cfg.window_length)
        X_test, y_test, _ = datasets.full_feature_pixel_arrays(lst, norm_features, landmask, sample_splits.test, data_cfg.window_length)
        X_val[..., -1] = scaler.apply(X_val[..., -1])
        y_val_s = scaler.apply(y_val)
        logger.info("val=%s test=%s (train streamed in pixel chunks)", X_val.shape, X_test.shape)

        val_loader = list(datasets.make_loader(X_val, y_val_s, model_cfg.train.batch_size, shuffle=False))

        rng = np.random.default_rng(model_cfg.train.seed)
        chunk_size = 500 if smoke else model_cfg.train.pixel_chunk_size

        def train_batches_fn():
            chunks = datasets.full_feature_pixel_chunks(
                lst, norm_features, landmask, sample_splits.train, data_cfg.window_length, chunk_size,
                shuffle_pixels=True, rng=rng, target_weight=target_weight,
            )

            def scaled_chunks():
                for X_chunk, y_chunk, w_chunk in chunks:
                    X_chunk[..., -1] = scaler.apply(X_chunk[..., -1])
                    yield X_chunk, scaler.apply(y_chunk), w_chunk

            return datasets.chunked_pixel_batches(scaled_chunks(), model_cfg.train.batch_size, shuffle=True)

        # small (~200MB) independent copy of just the raw-LST channel, so
        # X_test itself can be scaled in place at inference time below
        # without a second 6.4GB copy of the whole test array
        lst_window_test = X_test[..., -1].copy()
    else:
        raise ValueError(f"unknown feature_mode: {model_cfg.feature_mode!r}")

    model = build_model(model_cfg)
    result = train_torch_model(
        model=model,
        device=device,
        train_batches_fn=train_batches_fn,
        val_batches=val_loader,
        checkpoint_dir=output_dir,
        epochs=epochs,
        lr=model_cfg.train.lr,
        weight_decay=model_cfg.train.weight_decay,
        patience=model_cfg.train.patience,
        lr_patience=model_cfg.train.lr_patience,
        amp=model_cfg.train.amp,
    )
    logger.info("best val loss %.6f at epoch %d", result.best_val_loss, result.best_epoch)

    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    if model_cfg.feature_mode == "full_feature":
        X_test[..., -1] = scaler.apply(X_test[..., -1])  # in place -- lst_window_test above is an independent copy
        X_test_in = X_test
    else:
        X_test_in = X_test[..., np.newaxis]
    pred_s, inference_stats = measure_inference(
        lambda: predict_in_batches(model, X_test_in, device, batch_size=8192).flatten(), n_samples=len(y_test)
    )
    y_pred = scaler.invert(pred_s)

    metrics_by_kind = evaluate_with_baselines(y_test, y_pred, lst_window_test)
    for kind, m in metrics_by_kind.items():
        logger.info("[%s] rmse=%.4f mae=%.4f r2=%.4f", kind, m.rmse, m.mae, m.r2)

    save_run_config(model_cfg, output_dir / "config_used.yaml")
    save_metrics(
        metrics_by_kind, output_dir / "metrics.json",
        extra={"runtime": inference_stats, "model_size_bytes": model_size_bytes(output_dir / "best_model.pt")},
    )
    if not smoke:
        save_history(result.history, output_dir / "history.json")
        plot_learning_curve(
            [h["epoch"] for h in result.history], [h["train_loss"] for h in result.history], [h["val_loss"] for h in result.history],
            x_label="epoch", y_label="masked MSE loss (standardized units)",
            out_path=PROJECT_ROOT / "outputs" / "figures" / run_name / "learning_curve.png",
            title=f"{run_name} learning curve",
        )
        save_error_breakdowns(
            y_test, y_pred, data_cfg, landmask, n_samples=len(sample_splits.test),
            month_range=splits.target_month_splits(data_cfg).test, run_name=run_name, tables_dir=PROJECT_ROOT / "outputs" / "tables",
        )
    if report_results:
        report.append_result(
            run_name=run_name,
            architecture=model_cfg.name,
            feature_mode=model_cfg.feature_mode,
            n_train=len(sample_splits.train) * int(landmask.sum()),
            n_val=len(y_val),
            n_test=len(y_test),
            metrics=metrics_by_kind["model"],
            checkpoint=str((output_dir / "best_model.pt").relative_to(PROJECT_ROOT)),
        )


# ---------------------------------------------------------------------------
# full-grid torch models (ConvLSTM / fusion networks)
# ---------------------------------------------------------------------------
def train_torch_grid(data_cfg: DataConfig, model_cfg: ModelConfig, run_name: str, output_dir: Path, smoke: bool, report_results: bool = True) -> None:
    set_seed(model_cfg.train.seed)
    device = get_device()
    logger.info("device: %s", device)

    lst = io.load_lst(data_cfg).astype(np.float32)
    landmask = io.load_landmask(data_cfg)
    sample_splits = splits.windowed_sample_splits(data_cfg)
    epochs = 1 if smoke else model_cfg.train.epochs
    # Only the train split is down-weighted for severely-missing/gap-filled
    # months (see data/sample_weights.py) -- val/test stay unweighted so
    # early stopping and reported metrics reflect true predictive quality.
    target_weight = windowing.target_weights(sample_weights.month_weights(io.load_time(data_cfg)), data_cfg.window_length)

    if smoke and model_cfg.feature_mode == "full_feature":
        # full_feature_grid_arrays is ~22x grid_arrays's memory footprint per
        # sample (22 channels vs 1) -- a real run needs that (hence training
        # this one online rather than locally), but a smoke test shouldn't,
        # so shrink the splits down to a handful of samples each. Plain
        # `range`s instead of a `Splits` object since Splits requires the
        # three ranges to be contiguous, which these intentionally aren't.
        sample_splits = types.SimpleNamespace(
            train=range(sample_splits.train.start, min(sample_splits.train.start + 4, sample_splits.train.stop)),
            val=range(sample_splits.val.start, min(sample_splits.val.start + 2, sample_splits.val.stop)),
            test=range(sample_splits.test.start, min(sample_splits.test.start + 2, sample_splits.test.stop)),
        )

    min_row, max_row, min_col, max_col = windowing.landmask_bbox(landmask)
    cropped_mask = landmask[min_row:max_row, min_col:max_col]
    H, W = cropped_mask.shape
    logger.info("cropped grid: %d x %d (from land-mask bounding box)", H, W)

    X_windows, y_windows = windowing.make_lst_windows(lst, data_cfg.window_length)
    X_windows = X_windows[:, min_row:max_row, min_col:max_col, :]
    y_windows = y_windows[:, min_row:max_row, min_col:max_col]

    if model_cfg.feature_mode == "full_feature":
        # Train split is NOT materialized here -- at 22 channels x 12
        # timesteps x 192 samples over the full grid that's ~24.5GB, which
        # doesn't fit in a memory-constrained environment (observed AutoDL
        # container cgroup limits as low as ~92GB total, shared with
        # everything else the process holds -- see full_feature_grid_batches).
        # Streamed batch-by-batch instead; val/test are small enough (24 and
        # 48 samples) to materialize as before.
        lst_cropped = lst[:, min_row:max_row, min_col:max_col]
        norm_features = io.load_normalized_features(data_cfg)[:, min_row:max_row, min_col:max_col, :]
        channel_indices = select_full_feature_channels(model_cfg)
        X_val, y_val, _ = datasets.full_feature_grid_arrays(lst_cropped, norm_features, sample_splits.val, data_cfg.window_length, channel_indices)
        X_test, y_test, _ = datasets.full_feature_grid_arrays(lst_cropped, norm_features, sample_splits.test, data_cfg.window_length, channel_indices)
        logger.info("train=%d samples (streamed per-batch) val=%s test=%s", len(sample_splits.train), X_val.shape, X_test.shape)
    else:
        X_train, y_train, w_train = datasets.grid_arrays(X_windows, y_windows, sample_splits.train, target_weight)
        X_val, y_val, _ = datasets.grid_arrays(X_windows, y_windows, sample_splits.val)
        X_test, y_test, _ = datasets.grid_arrays(X_windows, y_windows, sample_splits.test)
        logger.info("train=%s val=%s test=%s", X_train.shape, X_val.shape, X_test.shape)

    # Ocean/non-land pixels are 100% NaN in lst_list.npy. They never
    # contribute to the (masked) loss below, but Conv2d/BatchNorm mix
    # neighboring pixels regardless of the mask, so a NaN in the ocean would
    # otherwise propagate into land predictions near the coast. Zero-fill
    # before scaling (rather than the old per-split "global mean" fill, which
    # both leaked split-specific statistics and had no principled value for a
    # masked-out region in the first place -- any finite fill works equally
    # well here since the loss ignores these cells). full_feature's train
    # split is filled/scaled per-batch inside full_feature_grid_batches
    # instead, since it's never materialized as a whole array here.
    if model_cfg.feature_mode != "full_feature":
        X_train = np.nan_to_num(X_train, nan=0.0)
        y_train = np.nan_to_num(y_train, nan=0.0)
    X_val = np.nan_to_num(X_val, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)
    y_val = np.nan_to_num(y_val, nan=0.0)

    # fit scaling on train land pixels only (not the ocean padding), using the
    # same physical quantity (raw LST) as the pixel-level datasets above
    train_land_vals, _, _ = datasets.lst_pixel_arrays(X_windows, y_windows, cropped_mask, sample_splits.train)
    uses_sigmoid_output = model_cfg.name in ("fusion_st_afn", "fusion_st_afn_lite")
    scaler = normalize.fit_minmax(train_land_vals) if uses_sigmoid_output else normalize.fit_standardizer(train_land_vals)

    if model_cfg.feature_mode == "full_feature":
        # every other channel is already standardized upstream in
        # normalized_feature_list.npy -- only the appended raw-LST channel
        # (last channel at each timestep) and the target are raw degC. Train
        # gets the same treatment per-batch inside full_feature_grid_batches.
        X_val[:, :, -1] = scaler.apply(X_val[:, :, -1])
    else:
        X_train, X_val = scaler.apply(X_train), scaler.apply(X_val)
        y_train = scaler.apply(y_train)
    y_val = scaler.apply(y_val)

    mask_tensor = torch.from_numpy(cropped_mask.astype(np.float32))

    # output_h/output_w in the yaml are just documentation-by-default -- the
    # actual cropped grid size depends on the land-mask bounding box, so it's
    # always overridden here for any architecture whose decoder needs to know
    # the exact target resolution to interpolate back up to.
    needs_output_size = model_cfg.name in ("fusion_st_afn", "fusion_st_afn_lite") or (
        model_cfg.name == "convlstm" and model_cfg.params.get("multiscale")
    )
    if needs_output_size:
        model_cfg = dataclasses.replace(model_cfg, params={**model_cfg.params, "output_h": H, "output_w": W})

    model = build_model(model_cfg)
    if model_cfg.feature_mode == "full_feature":
        train_batches_fn = lambda: datasets.full_feature_grid_batches(
            lst_cropped, norm_features, sample_splits.train, data_cfg.window_length, channel_indices,
            model_cfg.train.batch_size, scaler, shuffle=True, target_weight=target_weight,
        )
    else:
        train_loader = datasets.make_loader(X_train, y_train, model_cfg.train.batch_size, shuffle=True, w=w_train)
        train_batches_fn = lambda: train_loader
    val_loader = list(datasets.make_loader(X_val, y_val, model_cfg.train.batch_size, shuffle=False))

    result = train_torch_model(
        model=model,
        device=device,
        train_batches_fn=train_batches_fn,
        val_batches=val_loader,
        checkpoint_dir=output_dir,
        epochs=epochs,
        lr=model_cfg.train.lr,
        weight_decay=model_cfg.train.weight_decay,
        patience=model_cfg.train.patience,
        lr_patience=model_cfg.train.lr_patience,
        mask=mask_tensor,
        amp=model_cfg.train.amp,
    )
    logger.info("best val loss %.6f at epoch %d", result.best_val_loss, result.best_epoch)

    model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device))
    X_test_filled = np.nan_to_num(X_test, nan=0.0)
    if model_cfg.feature_mode == "full_feature":
        X_test_filled[:, :, -1] = scaler.apply(X_test_filled[:, :, -1])
    else:
        X_test_filled = scaler.apply(X_test_filled)
    pred_s, inference_stats = measure_inference(
        lambda: predict_in_batches(model, X_test_filled, device, batch_size=model_cfg.train.batch_size), n_samples=X_test_filled.shape[0]
    )
    y_pred = scaler.invert(pred_s)

    # Flatten predictions/targets to land pixels using the exact same
    # (sample-major, row-major-within-sample) order flatten_land/
    # lst_pixel_arrays uses, so they line up pixel-for-pixel with the
    # persistence/climatology baselines built from the same windows below.
    land_rows, land_cols = windowing.land_pixel_indices(cropped_mask)
    y_true_flat = y_test[:, 0, land_rows, land_cols].reshape(-1)
    y_pred_flat = y_pred[:, 0, land_rows, land_cols].reshape(-1)
    X_test_pixel, _, _ = datasets.lst_pixel_arrays(X_windows, y_windows, cropped_mask, sample_splits.test)

    metrics_by_kind = evaluate_with_baselines(y_true_flat, y_pred_flat, X_test_pixel)
    for kind, m in metrics_by_kind.items():
        logger.info("[%s] rmse=%.4f mae=%.4f r2=%.4f", kind, m.rmse, m.mae, m.r2)

    save_run_config(model_cfg, output_dir / "config_used.yaml")
    save_metrics(
        metrics_by_kind, output_dir / "metrics.json",
        extra={"runtime": inference_stats, "model_size_bytes": model_size_bytes(output_dir / "best_model.pt")},
    )
    if not smoke:
        save_history(result.history, output_dir / "history.json")
        plot_learning_curve(
            [h["epoch"] for h in result.history], [h["train_loss"] for h in result.history], [h["val_loss"] for h in result.history],
            x_label="epoch", y_label="masked MSE loss (standardized units)",
            out_path=PROJECT_ROOT / "outputs" / "figures" / run_name / "learning_curve.png",
            title=f"{run_name} learning curve",
        )
        # cropped_mask and the full landmask visit land pixels in the exact
        # same row-major order (the bbox crop only trims non-land padding --
        # see windowing.landmask_bbox), so the full landmask is safe to use
        # here for looking up per-pixel land-use from the full-grid feature
        # array even though predictions above were computed on the crop.
        save_error_breakdowns(
            y_true_flat, y_pred_flat, data_cfg, landmask, n_samples=len(sample_splits.test),
            month_range=splits.target_month_splits(data_cfg).test, run_name=run_name, tables_dir=PROJECT_ROOT / "outputs" / "tables",
        )
    if report_results:
        report.append_result(
            run_name=run_name,
            architecture=model_cfg.name,
            feature_mode=model_cfg.feature_mode,
            n_train=len(sample_splits.train),
            n_val=X_val.shape[0],
            n_test=X_test.shape[0],
            metrics=metrics_by_kind["model"],
            checkpoint=str((output_dir / "best_model.pt").relative_to(PROJECT_ROOT)),
        )


def main() -> None:
    args = parse_args()
    data_cfg = load_data_config(args.data_config)
    model_cfg = load_model_config(args.config)
    run_name = run_name_for(args.config)
    output_dir = args.output_dir or (PROJECT_ROOT / "models" / run_name)

    logger.info("=== training %s (kind=%s, feature_mode=%s)%s ===", run_name, model_cfg.kind, model_cfg.feature_mode, " [SMOKE]" if args.smoke else "")
    report_results = not (args.smoke or args.no_report)

    if model_cfg.kind == "sklearn":
        train_sklearn(data_cfg, model_cfg, run_name, output_dir, args.smoke, report_results)
    elif model_cfg.kind == "torch_pixel":
        train_torch_pixel(data_cfg, model_cfg, run_name, output_dir, args.smoke, report_results)
    elif model_cfg.kind == "torch_grid":
        train_torch_grid(data_cfg, model_cfg, run_name, output_dir, args.smoke, report_results)
    else:
        raise ValueError(f"unknown model kind: {model_cfg.kind!r}")

    logger.info("done. results table: %s", report.RESULTS_PATH.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
