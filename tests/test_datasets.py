import numpy as np
import torch

from gba_lst.data.datasets import FastTensorLoader, make_loader, to_tensor_dataset


def test_to_tensor_dataset_reshapes_1d_pixel_targets_to_column():
    X = np.zeros((10, 3), dtype=np.float32)
    y = np.arange(10, dtype=np.float32)  # flattened per-pixel targets

    ds = to_tensor_dataset(X, y)

    assert ds.tensors[0].shape == (10, 3)
    assert ds.tensors[1].shape == (10, 1)
    torch.testing.assert_close(ds.tensors[1].squeeze(-1), torch.from_numpy(y))


def test_to_tensor_dataset_leaves_grid_targets_untouched():
    """Regression test: to_tensor_dataset used to unconditionally call
    y.view(-1, 1), which for a grid target shaped (n, 1, H, W) silently
    merged the H*W dims into the row dimension instead of keeping one row
    per sample -- causing a size mismatch against X's row count."""
    n, H, W = 4, 5, 6
    X = np.zeros((n, 2, 1, H, W), dtype=np.float32)  # (batch, T, C, H, W)
    y = np.arange(n * H * W, dtype=np.float32).reshape(n, 1, H, W)

    ds = to_tensor_dataset(X, y)

    assert ds.tensors[0].shape == (n, 2, 1, H, W)
    assert ds.tensors[1].shape == (n, 1, H, W)
    np.testing.assert_array_equal(ds.tensors[1].numpy(), y)


def test_to_tensor_dataset_defaults_weight_to_ones():
    X = np.zeros((10, 3), dtype=np.float32)
    y = np.arange(10, dtype=np.float32)

    ds = to_tensor_dataset(X, y)

    assert ds.tensors[2].shape == (10,)
    torch.testing.assert_close(ds.tensors[2], torch.ones(10))


def test_to_tensor_dataset_carries_given_weight():
    X = np.zeros((4, 3), dtype=np.float32)
    y = np.arange(4, dtype=np.float32)
    w = np.array([1.0, 0.3, 0.3, 1.0], dtype=np.float32)

    ds = to_tensor_dataset(X, y, w)

    torch.testing.assert_close(ds.tensors[2], torch.from_numpy(w))


def test_make_loader_grid_shapes_round_trip_through_batches():
    n, H, W = 4, 5, 6
    X = np.arange(n * 2 * 1 * H * W, dtype=np.float32).reshape(n, 2, 1, H, W)
    y = np.arange(n * H * W, dtype=np.float32).reshape(n, 1, H, W)

    loader = make_loader(X, y, batch_size=2, shuffle=False)
    batches = list(loader)

    total_rows = sum(bx.shape[0] for bx, _, _ in batches)
    assert total_rows == n
    for bx, by, bw in batches:
        assert bx.shape[1:] == (2, 1, H, W)
        assert by.shape[1:] == (1, H, W)
        assert bw.shape == (bx.shape[0],)
        torch.testing.assert_close(bw, torch.ones(bx.shape[0]))


def test_make_loader_carries_custom_weight_through_batches_unshuffled():
    n = 5
    X = np.zeros((n, 3), dtype=np.float32)
    y = np.arange(n, dtype=np.float32)
    w = np.array([1.0, 0.3, 1.0, 0.3, 1.0], dtype=np.float32)

    loader = make_loader(X, y, batch_size=2, shuffle=False, w=w)
    seen_w = torch.cat([bw for _, _, bw in loader])

    torch.testing.assert_close(seen_w, torch.from_numpy(w))


def test_fast_tensor_loader_covers_all_rows_exactly_once_when_unshuffled():
    X = torch.arange(20).view(10, 2).float()
    y = torch.arange(10).view(10, 1).float()

    loader = FastTensorLoader(X, y, batch_size=3, shuffle=False)
    seen_y = torch.cat([by for _, by, _ in loader]).flatten()

    assert len(loader) == 4  # ceil(10/3)
    torch.testing.assert_close(seen_y, y.flatten())


def test_fast_tensor_loader_defaults_weight_to_ones():
    X = torch.arange(20).view(10, 2).float()
    y = torch.arange(10).view(10, 1).float()

    loader = FastTensorLoader(X, y, batch_size=3, shuffle=False)
    seen_w = torch.cat([bw for _, _, bw in loader])

    torch.testing.assert_close(seen_w, torch.ones(10))


def test_fast_tensor_loader_shuffle_is_a_permutation_not_a_resample():
    X = torch.arange(20).view(10, 2).float()
    y = torch.arange(10).view(10, 1).float()

    loader = FastTensorLoader(X, y, batch_size=4, shuffle=True)
    seen_y = torch.cat([by for _, by, _ in loader]).flatten()

    assert torch.equal(torch.sort(seen_y).values, y.flatten())
