import numpy as np
import pytest
import torch

from gba_lst.training.metrics import compute_metrics, masked_mse_loss


def test_compute_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = compute_metrics(y, y)
    assert m.rmse == 0
    assert m.mae == 0
    assert m.r2 == 1
    assert m.bias == 0
    assert m.mape == 0
    assert m.n == 4


def test_compute_metrics_known_constant_offset():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = y_true + 2.0  # constant +2 error everywhere
    m = compute_metrics(y_true, y_pred)
    assert m.rmse == pytest.approx(2.0)
    assert m.mae == pytest.approx(2.0)
    assert m.bias == pytest.approx(2.0)  # mean(pred - true)


def test_masked_mse_loss_ignores_masked_out_pixels():
    pred = torch.tensor([[10.0, 10.0], [10.0, 10.0]])
    target = torch.tensor([[10.0, 10.0], [0.0, 0.0]])  # only the masked-out row is wrong
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])

    loss = masked_mse_loss(pred, target, mask)
    assert loss.item() == 0.0  # the only errors are in the masked-out region


def test_masked_mse_loss_matches_manual_computation_on_valid_pixels():
    pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    target = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])  # only top row counts

    loss = masked_mse_loss(pred, target, mask)
    expected = ((1.0 - 1.0) ** 2 + (2.0 - 0.0) ** 2) / 2  # mean over the 2 valid pixels
    assert abs(loss.item() - expected) < 1e-6


def test_masked_mse_loss_broadcasts_2d_mask_over_batch_and_channel_dims():
    pred = torch.zeros(2, 1, 2, 2)
    target = torch.ones(2, 1, 2, 2)
    mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]])  # only one pixel valid, per sample/channel

    loss = masked_mse_loss(pred, target, mask)
    assert abs(loss.item() - 1.0) < 1e-6


def test_masked_mse_loss_weight_down_weights_a_sample_without_mask():
    # 2 samples, batch dim first; sample 1 is down-weighted to 0.3
    pred = torch.tensor([[0.0], [0.0]])
    target = torch.tensor([[1.0], [1.0]])  # both wrong by the same amount
    weight = torch.tensor([1.0, 0.3])

    loss = masked_mse_loss(pred, target, weight=weight)
    expected = (1.0 * 1.0 + 1.0 * 0.3) / (1.0 + 0.3)  # weighted mean, not plain mean
    assert abs(loss.item() - expected) < 1e-6


def test_masked_mse_loss_weight_broadcasts_over_grid_dims_by_batch_not_spatial():
    # weight varies per-sample (batch dim), unlike mask which varies per-pixel
    n, H, W = 2, 2, 2
    pred = torch.zeros(n, 1, H, W)
    target = torch.ones(n, 1, H, W)
    weight = torch.tensor([1.0, 0.3])

    loss = masked_mse_loss(pred, target, weight=weight)
    expected = (4 * 1.0 * 1.0 + 4 * 1.0 * 0.3) / (4 * 1.0 + 4 * 0.3)
    assert abs(loss.item() - expected) < 1e-6


def test_masked_mse_loss_combines_mask_and_weight():
    pred = torch.zeros(2, 1, 2, 2)
    target = torch.ones(2, 1, 2, 2)
    mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]])  # 1 valid pixel per sample
    weight = torch.tensor([1.0, 0.3])  # sample 1 down-weighted

    loss = masked_mse_loss(pred, target, mask=mask, weight=weight)
    expected = (1.0 * 1.0 + 1.0 * 0.3) / (1.0 + 0.3)
    assert abs(loss.item() - expected) < 1e-6
