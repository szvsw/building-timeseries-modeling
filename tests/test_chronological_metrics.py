"""Scientific edge cases for the location worker, independent of the private archives."""

import numpy as np
import pytest

from building_timeseries_modeling.scoring.hourly.metrics import (
    daily_peaks,
    degree_hours,
    duration_distance,
    pool_peaks,
)


def test_peak_days_and_ties():
    y, p = np.zeros((2, 1, 72))
    y[0, [0, 25, 26, 48]] = [6, 8, 8, 4]
    p[0, [23, 24, 49]] = [5, 11, 40]
    valid = np.ones_like(y, dtype=bool)
    valid[0, -1] = False
    result = daily_peaks(y, p, valid)
    row = result.iloc[0]
    assert (row.n_days, row.n_timed, row.timing_mae_hours) == (2, 1, 23)
    assert (row.bias, row.mae, row.median_abs_error) == (1, 2, 2)
    assert row.rmse == pytest.approx(np.sqrt(5))
    assert row.r2 == -4
    # Both missing and constant references must stay out of within-series R².
    flat = daily_peaks(y * 0, p, valid)
    assert flat.r2.isna().all() and flat.timing_mae_hours.isna().all()
    empty = daily_peaks(y, p, valid & False)
    assert empty.mae.isna().all() and pool_peaks(empty)["n_days"] == 0
    with pytest.raises(ValueError, match="whole days"):
        daily_peaks(y[:, 1:], p[:, 1:], valid[:, 1:])


def test_w1_ignores_order_and_respects_matched_hours():
    y = np.array([[4, 0, 0, 2], [0, 1, 1, np.nan], [0, 0, 0, 0]], dtype=float)
    p = np.array([[0, 4, 2, 0], [0, 1, 4, 99], [1, 2, 3, 4]], dtype=float)
    valid = np.isfinite(y)
    valid[2] = False
    np.testing.assert_equal(duration_distance(y, p, valid), [0, 1, np.nan])
    np.testing.assert_equal(duration_distance(y[:1], p[:1], valid[:1]), [0])
    np.testing.assert_equal(degree_hours(p, valid, 2), [2, np.nan, np.nan])


def test_reference_peak_hour_requires_only_unique_reference_on_complete_days():
    y, p = np.zeros((2, 2, 4 * 24))
    y[0, [0, 47, 48, 49, 72]] = [4, 8, 10, 10, 20]
    p[0, [0, 1, 24, 47, 48, 72]] = [5, 5, 12, 4, 10, 50]
    valid = np.ones_like(y, dtype=bool)
    valid[0, -1] = False
    table = daily_peaks(y, p, valid, at_reference_hour=True)
    # Day 1 has tied predicted peaks. Day 2's predicted maximum is off by 23 hours.
    # Day 3 has no unique reference maximum. Day 4 has an incomplete reference.
    assert table.n_days.tolist() == [2, 0]
    assert (table.n_timed == 0).all() and table.timing_mae_hours.isna().all()
    assert np.isnan(table.mae.iloc[1])
    row = pool_peaks(table)
    assert row["reference_mean"] == 6
    assert row["mae"] == 2.5
    assert row["bias"] == -1.5
    assert row["rmse"] == pytest.approx(np.sqrt(17 / 2))
    assert row["r2"] == pytest.approx(1 - 17 / 8)
