"""Array/dataset builders for each model family.

Three regimes, matched to how much RAM they actually need (see the sizing
notes in the project plan -- these numbers are why each regime is built the
way it is):

- ``classical_arrays`` / ``lst_pixel_arrays``: flatten straight to a single
  in-RAM (rows, C) array. Fits comfortably even at full resolution (no more
  throwing away 90-95% of the training pixels via random subsampling like the
  old notebooks did).
- ``grid_arrays``: keeps the full H x W grid (single LST channel), used by
  ConvLSTM / the fusion networks. Also fits fully in RAM.
- ``full_feature_pixel_chunks``: the one regime that does NOT fit in RAM at
  once (31 channels x 12 timesteps x all land pixels x all train months is
  ~27GB). Streams land-pixel chunks instead of loading everything, and
  instead of a fragile pickle intermediate (data/processed/window/*.pkl) it
  computes windows directly from lst_list + normalized_feature_list.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import TensorDataset

from .windowing import expand_sample_weights, flatten_land, land_pixel_indices


def _sample_weights_or_ones(weight: np.ndarray | None, idx: np.ndarray) -> np.ndarray:
    """``weight`` is a full per-sample-index array (e.g. target_weights'
    output); ``idx`` selects the split's samples out of it. Defaults to
    all-ones (no down-weighting) when the caller has no weighting to apply
    -- e.g. val/test splits, which stay unweighted so early stopping and
    reported metrics reflect true model quality rather than the training
    down-weighting (see data/sample_weights.py)."""
    if weight is None:
        return np.ones(len(idx), dtype=np.float32)
    return np.asarray(weight, dtype=np.float32)[idx]


def classical_arrays(
    lst: np.ndarray, norm_features: np.ndarray, landmask: np.ndarray, month_range: range, month_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-month features -> target LST at that same month, flattened to land
    pixels. ``month_weight`` (if given) is a full per-month-index array (see
    data/sample_weights.py::month_weights) -- returned weight is expanded to
    one value per flattened land-pixel row."""
    idx = np.asarray(list(month_range))
    X, y = flatten_land(norm_features[idx], lst[idx], landmask)
    n_land = int(landmask.sum())
    w = expand_sample_weights(_sample_weights_or_ones(month_weight, idx), n_land)
    return X, y, w


def lst_pixel_arrays(
    X_windows: np.ndarray, y_windows: np.ndarray, landmask: np.ndarray, sample_range: range, target_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windowed raw-LST sequences -> land-pixel rows of shape (rows, window_length).
    ``target_weight`` (if given) is a full per-sample-index array (see
    windowing.target_weights) -- returned weight is expanded to one value
    per flattened land-pixel row."""
    idx = np.asarray(list(sample_range))
    X, y = flatten_land(X_windows[idx], y_windows[idx], landmask)
    n_land = int(landmask.sum())
    w = expand_sample_weights(_sample_weights_or_ones(target_weight, idx), n_land)
    return X, y, w


def grid_arrays(
    X_windows: np.ndarray, y_windows: np.ndarray, sample_range: range, target_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windowed raw-LST sequences kept as a full grid: (n, window_length, 1, H, W) / (n, 1, H, W).
    ``target_weight`` (if given, see windowing.target_weights) is one value
    per sample, shaped to broadcast against the (n, 1, H, W) target/loss."""
    idx = np.asarray(list(sample_range))
    X = X_windows[idx]  # (n, H, W, T)
    y = y_windows[idx]  # (n, H, W)
    X = np.moveaxis(X, -1, 1)[:, :, np.newaxis, :, :]  # (n, T, 1, H, W)
    y = y[:, np.newaxis, :, :]  # (n, 1, H, W)
    w = _sample_weights_or_ones(target_weight, idx)
    return X.astype(np.float32), y.astype(np.float32), w


def full_feature_grid_arrays(
    lst: np.ndarray,
    norm_features: np.ndarray,
    sample_range: range,
    window_length: int,
    channel_indices: list[int],
    target_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windowed multi-channel grid arrays for full-feature torch_grid models
    (fusion_st_afn_full): X (n, T, C, H, W), y (n, 1, H, W).

    Each timestep's C channels are `channel_indices` selected out of
    norm_features's engineered channels, plus that timestep's own raw LST
    value appended last -- the grid analogue of full_feature_pixel_chunks's
    "+1 raw LST" convention, just keeping the full spatial grid instead of
    flattening to land pixels. Materializes the whole split in RAM at once
    like grid_arrays does (no chunking) -- with 22 channels this is ~22x
    grid_arrays's footprint, so check it actually fits before assuming a
    full train run works unchanged from a smoke test.

    ``target_weight`` (if given, see windowing.target_weights) is one value
    per sample, shaped to broadcast against the (n, 1, H, W) target/loss.
    """
    idx = np.asarray(list(sample_range))
    n, T = len(idx), window_length
    H, W = lst.shape[1:]
    C = len(channel_indices) + 1
    X = np.empty((n, T, C, H, W), dtype=np.float32)
    y = np.empty((n, 1, H, W), dtype=np.float32)
    for k, i in enumerate(idx):
        # np.ascontiguousarray is load-bearing, not a perf nicety: on this
        # numpy build, `arr[i:i+T][..., channel_indices]` -- basic slice then
        # a *gapped, non-contiguous* fancy index on the last axis -- returns
        # an array with corrupted strides (confirmed via .strides; shape is
        # right but the memory layout isn't), which segfaults or silently
        # reads garbage wherever it's read next. Forcing a real contiguous
        # copy immediately sidesteps the bad view entirely.
        feat_window = np.ascontiguousarray(norm_features[i : i + T][..., channel_indices])  # (T, H, W, C-1)
        lst_window = lst[i : i + T]  # (T, H, W)
        combined = np.concatenate([feat_window, lst_window[..., np.newaxis]], axis=-1)  # (T, H, W, C)
        X[k] = np.moveaxis(combined, -1, 1)  # (T, C, H, W)
        y[k, 0] = lst[i + T]
    w = _sample_weights_or_ones(target_weight, idx)
    return X, y, w


def full_feature_grid_batches(
    lst: np.ndarray,
    norm_features: np.ndarray,
    sample_range: range,
    window_length: int,
    channel_indices: list[int],
    batch_size: int,
    scaler,
    shuffle: bool = True,
    target_weight: np.ndarray | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Streamed, batch-sized version of ``full_feature_grid_arrays`` -- builds
    only one minibatch's worth of samples in RAM at a time instead of
    materializing the whole split up front (~24.5GB for this project's
    192-sample train split), so training fits in memory-constrained
    environments (e.g. a container cgroup capped well below what the host
    reports). Only meant for the train split -- val/test are small enough
    (<=48 samples) to materialize once via full_feature_grid_arrays.

    ``scaler`` is a fitted Standardizer/MinMaxScaler (see data/normalize.py),
    applied here per batch to the raw-LST channel and target -- the
    whole-array nan_to_num-then-scale approach train.py uses for val/test
    isn't available here since no whole array ever exists.
    """
    idx = np.asarray(list(sample_range))
    T = window_length
    H, W = lst.shape[1:]
    C = len(channel_indices) + 1

    if shuffle:
        idx = idx[np.random.permutation(len(idx))]

    for start in range(0, len(idx), batch_size):
        batch_idx = idx[start : start + batch_size]
        n = len(batch_idx)
        X = np.empty((n, T, C, H, W), dtype=np.float32)
        y = np.empty((n, 1, H, W), dtype=np.float32)
        for k, i in enumerate(batch_idx):
            # see full_feature_grid_arrays above -- np.ascontiguousarray here
            # is load-bearing, not a perf nicety (corrupted-stride bug otherwise)
            feat_window = np.ascontiguousarray(norm_features[i : i + T][..., channel_indices])
            lst_window = lst[i : i + T]
            combined = np.concatenate([feat_window, lst_window[..., np.newaxis]], axis=-1)
            X[k] = np.moveaxis(combined, -1, 1)
            y[k, 0] = lst[i + T]
        X = np.nan_to_num(X, nan=0.0)
        y = np.nan_to_num(y, nan=0.0)
        X[:, :, -1] = scaler.apply(X[:, :, -1])
        y = scaler.apply(y)
        w = _sample_weights_or_ones(target_weight, batch_idx)
        yield torch.from_numpy(X), torch.from_numpy(y), torch.from_numpy(w)


def full_feature_pixel_chunks(
    lst: np.ndarray,
    norm_features: np.ndarray,
    landmask: np.ndarray,
    sample_range: range,
    window_length: int,
    chunk_size: int,
    shuffle_pixels: bool = True,
    rng: np.random.Generator | None = None,
    target_weight: np.ndarray | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Stream (X_chunk, y_chunk, w_chunk) triples, one land-pixel chunk at a time.

    X_chunk: (chunk_pixels * n_samples, window_length, n_features + 1) float32
             (the "+1" is the raw LST value for that month, appended after
             the already-normalized engineered features)
    y_chunk: (chunk_pixels * n_samples,) float32
    w_chunk: (chunk_pixels * n_samples,) float32 -- ``target_weight``
             (see windowing.target_weights), one value per sample repeated
             across that sample's pixels in the chunk; all-ones if omitted.
    """
    land_rows, land_cols = land_pixel_indices(landmask)
    n_land = len(land_rows)
    order = np.arange(n_land)
    if shuffle_pixels:
        (rng or np.random.default_rng()).shuffle(order)
    sample_idx = np.asarray(list(sample_range))
    sample_weight = _sample_weights_or_ones(target_weight, sample_idx)

    n_features = norm_features.shape[-1]
    n_samples = len(sample_idx)

    for start in range(0, n_land, chunk_size):
        pix = order[start : start + chunk_size]
        rows, cols = land_rows[pix], land_cols[pix]
        n_pix = len(pix)
        # Pre-allocated once and filled in place -- building a list of
        # per-sample arrays and np.concatenate-ing them at the end would hold
        # both the list and the final array in memory simultaneously (this
        # doubling is what caused an OOM building the 6.4GB full-feature test
        # set: ~12.8GB peak just for that, on top of the ~5GB base arrays).
        X_chunk = np.empty((n_pix * n_samples, window_length, n_features + 1), dtype=np.float32)
        y_chunk = np.empty((n_pix * n_samples,), dtype=np.float32)
        w_chunk = np.empty((n_pix * n_samples,), dtype=np.float32)
        for k, i in enumerate(sample_idx):
            lst_window = lst[i : i + window_length, rows, cols]  # (T, n_pix)
            feat_window = norm_features[i : i + window_length, rows, cols, :]  # (T, n_pix, C)
            sample = np.concatenate([feat_window, lst_window[..., np.newaxis]], axis=-1)  # (T, n_pix, C+1)
            X_chunk[k * n_pix : (k + 1) * n_pix] = np.moveaxis(sample, 0, 1)  # (n_pix, T, C+1)
            y_chunk[k * n_pix : (k + 1) * n_pix] = lst[i + window_length, rows, cols]
            w_chunk[k * n_pix : (k + 1) * n_pix] = sample_weight[k]
        yield X_chunk, y_chunk, w_chunk


def full_feature_pixel_arrays(
    lst: np.ndarray,
    norm_features: np.ndarray,
    landmask: np.ndarray,
    sample_range: range,
    window_length: int,
    target_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-chunked version for val/test (small enough -- <=48 samples -- to materialize once)."""
    n_land = int(landmask.sum())
    # chunk_size == n_land guarantees exactly one chunk covering all land pixels
    (X, y, w), = full_feature_pixel_chunks(
        lst, norm_features, landmask, sample_range, window_length, chunk_size=n_land, shuffle_pixels=False, target_weight=target_weight
    )
    return X, y, w


def to_tensor_dataset(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> TensorDataset:
    """``w`` is a per-sample training weight (see data/sample_weights.py) --
    defaults to all-ones (no down-weighting) when omitted."""
    X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    if y_t.dim() == 1:
        # flattened per-pixel targets: (rows,) -> (rows, 1) to match the
        # model's (batch, 1) output. Grid targets already arrive shaped
        # (n, 1, H, W) matching the model's own output shape, so they're
        # left alone -- flattening them here would silently scramble rows
        # (this was the "size mismatch" bug: it merged the H*W dims into the
        # batch dim rather than keeping one row per sample).
        y_t = y_t.view(-1, 1)
    if w is None:
        w_t = torch.ones(X_t.shape[0], dtype=torch.float32)
    else:
        w_t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
    return TensorDataset(X_t, y_t, w_t)


class FastTensorLoader:
    """Directly slices batches out of in-RAM tensors instead of going through
    ``Dataset.__getitem__`` once per row.

    ``torch.utils.data.DataLoader`` calls the dataset's ``__getitem__`` one
    index at a time even when the whole array already lives in RAM; at
    training-set scale here (~18.5M land-pixel rows) that per-item Python
    overhead alone took ~7 minutes per epoch before any GPU compute happened.
    Indexing the tensor with a batch of indices at once is a single
    vectorized op and brings that down to seconds.
    """

    def __init__(self, X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, w: torch.Tensor | None = None):
        self.X, self.y = X, y
        self.w = w if w is not None else torch.ones(X.shape[0], dtype=torch.float32)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        n = self.X.shape[0]
        order = torch.randperm(n) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            batch_idx = order[start : start + self.batch_size]
            yield self.X[batch_idx], self.y[batch_idx], self.w[batch_idx]

    def __len__(self) -> int:
        return (self.X.shape[0] + self.batch_size - 1) // self.batch_size


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, w: np.ndarray | None = None) -> FastTensorLoader:
    ds = to_tensor_dataset(X, y, w)
    return FastTensorLoader(ds.tensors[0], ds.tensors[1], batch_size=batch_size, shuffle=shuffle, w=ds.tensors[2])


def chunked_pixel_batches(
    chunk_iterable: Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]], batch_size: int, shuffle: bool = True
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Turn a stream of (X_chunk, y_chunk, w_chunk) pixel chunks into a stream
    of model-sized minibatches -- what training/loop.py's ``train_batches_fn``
    expects. Each chunk gets its own shuffle, so pixel order is randomized
    within a chunk but chunks themselves are processed in the order the
    upstream iterable yields them (already pixel-shuffled -- see
    ``full_feature_pixel_chunks``)."""
    for X_chunk, y_chunk, w_chunk in chunk_iterable:
        yield from make_loader(X_chunk, y_chunk, batch_size=batch_size, shuffle=shuffle, w=w_chunk)
