import numpy as np

from gba_lst.data.sample_weights import LOST_MONTH_WEIGHT, load_lost_months, month_weights


def test_month_weights_down_weights_only_lost_months():
    time = np.array([[2020, 1], [2020, 2], [2020, 3], [2020, 4]])
    lost_months = {(2020, 2), (2020, 4)}

    w = month_weights(time, lost_months)

    np.testing.assert_allclose(w, [1.0, LOST_MONTH_WEIGHT, 1.0, LOST_MONTH_WEIGHT])


def test_month_weights_all_normal_when_no_months_are_lost():
    time = np.array([[2020, 1], [2020, 2], [2020, 3]])

    w = month_weights(time, lost_months=set())

    np.testing.assert_allclose(w, [1.0, 1.0, 1.0])


def test_load_lost_months_reads_real_missing_stats_csv():
    """Ties to the actual project data (outputs/tables/LST缺失率统计.csv) --
    2000-02 is documented (docs/LST数据报告.md) as >=20% missing / invalid,
    while 2000-03 is a normal, cleanly-filled month."""
    lost = load_lost_months()

    assert (2000, 2) in lost
    assert (2000, 3) not in lost
    assert len(lost) > 0


def test_month_weights_defaults_to_loading_real_lost_months():
    time = np.array([[2000, 2], [2000, 3]])

    w = month_weights(time)

    np.testing.assert_allclose(w, [LOST_MONTH_WEIGHT, 1.0])
