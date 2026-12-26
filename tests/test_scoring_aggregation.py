"""Verify shared membership and scoring on coincident net-electricity traces."""

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.scoring import Configuration
from building_timeseries_modeling.scoring.aggregation import (
    AggregationSuite,
    Profiles,
    draw_orders,
    nested_sums,
)
from building_timeseries_modeling.scoring.aggregation.metrics import measure
from building_timeseries_modeling.scoring.aggregation.reduction import pooled_daily


def test_membership_prefixes_are_stable_and_unique():
    ids = np.array([5, 10, 17, 20, 23])
    order = draw_orders(ids, "site", seed=61, draws=7, maximum=5)
    shorter = draw_orders(ids, "site", seed=61, draws=3, maximum=2)
    np.testing.assert_array_equal(shorter, order[:3, :2])
    series = np.arange(20, dtype=np.float32).reshape(5, 4)
    totals = dict(nested_sums(series, order, [1, 2, 5]))
    for size in totals:
        np.testing.assert_array_equal(totals[size], series[order[:, :size]].sum(axis=1))
    with pytest.raises(ValueError, match="distinct"):
        list(nested_sums(series, np.array([[1, 1]]), [2]))


def test_retrofit_effect_uses_hour_by_hour_differences_before_peaks():
    model = Configuration("ff", "FF", "continuous")
    b = np.zeros((2, 8760), dtype=np.float32)
    b[0, 0], b[1, 1] = 2, 3
    u = np.zeros_like(b)
    u[1, 2] = 4
    # Identical annual duration curves despite a shift in time of the upgrade peak.
    profiles = Profiles(
        np.array([5, 7]),
        {"baseline": {None: b, model: b}, "upgraded": {None: u, model: np.roll(u, 1, axis=1)}},
    )
    y, p = profiles.reconstruct([7, 5], 2, "retrofit_change", model)
    np.testing.assert_array_equal(y[:4], [-2, -3, 4, 0])
    scores, days = measure(
        y[None],
        p[None],
        2,
        {
            "hourly": ["mae", "wape"],
            "daily_peak": ["timing_mae"],
            "annual_peak": ["error_at_reference_peak"],
            "duration": ["wasserstein_1"],
        },
    )
    row = scores.iloc[0]
    assert row.reference_peak_kw == 4
    assert row.error_at_reference_peak_w_per_home == -2000
    assert row.hourly_wape_pct == pytest.approx(800 / 9)
    assert row.hourly_mae_kw == pytest.approx(8 / 8760)
    assert row.w1_kw == 0
    assert row.daily_n_timed == 1 and row.daily_timing_mae_hours == 1
    assert days is not None and len(days) == 365
    assert days.reference_hour.isna().sum() == 364


def test_daily_r2_includes_between_group_variance():
    days = pd.DataFrame(dict(reference_kw=[0, 0, 4, 4], prediction_kw=[1, 1, 3, 3]))
    # Each group's R2 is undefined, but the combined denominator is positive.
    output = pooled_daily(days, 4, ["r2", "mae", "bias"])
    assert output["r2"] == pytest.approx(0.75)
    assert output["mae_w_per_home"] == 250
    assert output["bias_kw"] == 0


def test_aggregation_rejects_future_weather_and_invalid_sizes():
    options: dict = dict(
        configurations=[dict(model="ff", variant="continuous")],
        series=["retrofit_change"],
        analyses={"hourly": ["mae"]},
        sampling=dict(seed=1, draws_per_location=2, group_sizes=[1, 2]),
        summary=dict(quantiles=[0.5]),
    )
    assert AggregationSuite.model_validate(options).states == ["baseline", "upgraded"]
    with pytest.raises(ValueError, match="current"):
        AggregationSuite.model_validate(options | {"period": "late"})
    invalid = dict(seed=1, draws_per_location=2, group_sizes=[2, 1])
    with pytest.raises(ValueError, match="increasing"):
        AggregationSuite.model_validate(options | {"sampling": invalid})
