import numpy as np

from gba_lst.data.windowing import (
    expand_sample_weights, flatten_land, land_pixel_indices, landmask_bbox, make_lst_windows, target_weights,
)


def test_make_lst_windows_shapes_and_values():
    n_months, H, W, T = 5, 2, 2, 3
    lst = np.arange(n_months * H * W, dtype=np.float32).reshape(n_months, H, W)

    X, y = make_lst_windows(lst, window_length=T)

    assert X.shape == (n_months - T, H, W, T)
    assert y.shape == (n_months - T, H, W)
    # sample 0 uses months [0,1,2) to predict month 3
    np.testing.assert_array_equal(X[0, :, :, 0], lst[0])
    np.testing.assert_array_equal(X[0, :, :, 1], lst[1])
    np.testing.assert_array_equal(X[0, :, :, 2], lst[2])
    np.testing.assert_array_equal(y[0], lst[3])
    # sample 1 (last, since N=2) targets month 4
    np.testing.assert_array_equal(y[1], lst[4])


def test_make_lst_windows_requires_more_months_than_window():
    lst = np.zeros((3, 2, 2))
    try:
        make_lst_windows(lst, window_length=3)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_flatten_land_selects_only_land_pixels_and_preserves_order():
    # 2 samples, 2x2 grid, 1 channel; land pixels at (0,0) and (1,1)
    landmask = np.array([[True, False], [False, True]])
    feature_stack = np.arange(2 * 2 * 2 * 1, dtype=np.float32).reshape(2, 2, 2, 1)
    target_stack = np.arange(2 * 2 * 2, dtype=np.float32).reshape(2, 2, 2)

    X, y = flatten_land(feature_stack, target_stack, landmask)

    assert X.shape == (2 * 2, 1)  # 2 samples * 2 land pixels
    assert y.shape == (4,)
    # sample-major order: sample 0's two land pixels first, then sample 1's
    np.testing.assert_array_equal(y, [target_stack[0, 0, 0], target_stack[0, 1, 1], target_stack[1, 0, 0], target_stack[1, 1, 1]])


def test_target_weights_slices_the_same_way_make_lst_windows_slices_y():
    month_weight = np.array([1.0, 1.0, 1.0, 0.3, 1.0], dtype=np.float32)

    w = target_weights(month_weight, window_length=3)

    np.testing.assert_allclose(w, [0.3, 1.0])  # matches y = lst[3:] in make_lst_windows


def test_expand_sample_weights_repeats_each_weight_n_land_times_in_order():
    weights = np.array([1.0, 0.3], dtype=np.float32)

    expanded = expand_sample_weights(weights, n_land=3)

    np.testing.assert_allclose(expanded, [1.0, 1.0, 1.0, 0.3, 0.3, 0.3])


def test_land_pixel_indices_matches_where():
    landmask = np.array([[True, False], [False, True]])
    rows, cols = land_pixel_indices(landmask)
    np.testing.assert_array_equal(rows, [0, 1])
    np.testing.assert_array_equal(cols, [0, 1])


def test_landmask_bbox_pads_and_clips_to_grid():
    landmask = np.zeros((10, 10), dtype=bool)
    landmask[4:6, 4:6] = True  # land block at rows/cols 4-5

    min_row, max_row, min_col, max_col = landmask_bbox(landmask, pad=2)
    # land occupies rows/cols 4-5 (inclusive); bbox = [min-pad, max+pad]
    assert (min_row, max_row, min_col, max_col) == (2, 7, 2, 7)

    # padding near the edge should clip to the grid, not go negative/overflow
    landmask2 = np.zeros((10, 10), dtype=bool)
    landmask2[0:2, 8:10] = True
    min_row, max_row, min_col, max_col = landmask_bbox(landmask2, pad=3)
    assert min_row == 0
    assert max_col == 10
