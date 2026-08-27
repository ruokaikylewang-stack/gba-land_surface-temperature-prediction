import pytest

from gba_lst.config import DataConfig
from gba_lst.data.splits import Splits, target_month_splits, windowed_sample_splits


def make_data_config(**overrides) -> DataConfig:
    base = dict(
        lst_path="x", feature_path="x", normalized_feature_path="x", landmask_path="x", time_path="x",
        window_length=12, train_end=10, val_end=15, test_end=20,
    )
    base.update(overrides)
    return DataConfig(**base)


def test_windowed_sample_splits_boundaries():
    cfg = make_data_config()
    s = windowed_sample_splits(cfg)
    assert s.train == range(0, 10)
    assert s.val == range(10, 15)
    assert s.test == range(15, 20)


def test_target_month_splits_offset_by_window_length():
    cfg = make_data_config(window_length=12)
    s = target_month_splits(cfg)
    assert s.train == range(12, 22)
    assert s.val == range(22, 27)
    assert s.test == range(27, 32)


def test_splits_are_contiguous_and_non_overlapping():
    cfg = make_data_config()
    for splits in (windowed_sample_splits(cfg), target_month_splits(cfg)):
        assert splits.train.stop == splits.val.start
        assert splits.val.stop == splits.test.start
        # no index appears in two splits
        train_set, val_set, test_set = set(splits.train), set(splits.val), set(splits.test)
        assert not (train_set & val_set)
        assert not (val_set & test_set)


def test_splits_rejects_non_contiguous_ranges():
    with pytest.raises(ValueError):
        Splits(train=range(0, 10), val=range(11, 15), test=range(15, 20))


def test_splits_rejects_empty_range():
    with pytest.raises(ValueError):
        Splits(train=range(0, 0), val=range(0, 5), test=range(5, 10))


def test_splits_match_actual_project_config():
    """Guards the specific boundary the training pipeline relies on:
    276 months, 264 windowed samples, train/val/test = 192/24/48."""
    cfg = make_data_config(window_length=12, train_end=192, val_end=216, test_end=264)
    s = windowed_sample_splits(cfg)
    assert len(s.train) == 192
    assert len(s.val) == 24
    assert len(s.test) == 48

    t = target_month_splits(cfg)
    assert t.train == range(12, 204)
    assert t.val == range(204, 228)
    assert t.test == range(228, 276)
