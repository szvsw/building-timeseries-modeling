"""Analytic checks for pooling locations with unequal phase, zone and timing support."""

import json

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.assets import _digest
from building_timeseries_modeling.scoring import Analysis
from building_timeseries_modeling.scoring.hourly.metrics import daily_peaks
from building_timeseries_modeling.scoring.hourly.reduce import (
    _check_support,
    _daily,
    _distribution,
    _histograms,
    _indoor_hours,
    _pooled,
    _read,
    _temperature,
    reduce_hourly,
)
from building_timeseries_modeling.scoring.hourly.temperature_windows import measure

_POLICY = Analysis(
    series="condition", quantity="hourly", weighting=["equal_hour", "equal_climate_zone"]
)


def _rows():
    # The first site spans two zones, while zone A also occurs at a second site.
    return pd.DataFrame(
        dict(
            building_id=[1, 2, 3, 1, 1, 2],
            construction_amy_id=["s", "s", "t", "s", "s", "s"],
            period=["current"] * 3 + ["mid", "late", "mid"],
            climate_zone=["A", "B", "A", "A", "A", "B"],
        )
    )


def test_daily_magnitudes_and_timing_have_independent_support():
    ref = np.zeros((6, 48))
    pred = np.zeros_like(ref)
    ref[:, 3] = [5, 6, 7, 8, 9, 10]
    pred[:, 7] = ref[:, 3] + 1
    pred[0, 3] = pred[0, 7]  # Timing undefined on this observation only.
    ref[:, 27] = 10
    pred[:, 35] = [8, 9, 10, 11, 12, 13]
    valid = np.ones_like(ref, dtype=bool)
    valid[4, 0] = False
    peaks = daily_peaks(ref, pred, valid)
    frame = pd.concat([_rows(), peaks], axis=1).assign(unit="kW")
    day, zone = _daily(frame, _POLICY)
    y = np.array([5, 10, 6, 10, 7, 10, 8, 10, 10, 10, 10])
    e = np.array([1, -2, 1, -1, 1, 0, 1, 1, 2, 1, 3])
    for row, w in [
        (day, np.array([1 / 12] * 6 + [1 / 10] * 5)),
        (zone, np.array([1 / 16] * 2 + [1 / 8] * 2 + [1 / 16] * 2 + [1 / 12] * 3 + [1 / 8] * 2)),
    ]:
        assert row["n_days"] == 11 and row["n_timed"] == 10
        assert row["current_weight"] == pytest.approx(0.5)
        assert row["mae"] == pytest.approx(w @ abs(e))
        assert row["bias"] == pytest.approx(w @ e)
        assert row["rmse"] == pytest.approx(np.sqrt(w @ (e**2)))
        assert row["r2"] == pytest.approx(1 - (w @ (e**2)) / (w @ ((y - w @ y) ** 2)))
    assert day["timing_mae_hours"] == pytest.approx((4 * 2 + 8 * 3) / 5)
    assert zone["timing_mae_hours"] == pytest.approx(((8 + 4 + 8) / 3 + (4 + 8) / 2) / 2)
    tied = frame.assign(n_timed=0, timing_sum=0)
    assert all(s["timing_mae_hours"] is None for s in _daily(tied, _POLICY))


def test_reset_hours_preserve_between_site_variation():
    frame = (
        _rows()
        .iloc[:3]
        .assign(
            unit="kW",
            n_valid=[4, 2, 1],
            reference_mean=[1.0, 5.0, 1.0],
            reference_m2=0.0,
            absolute_sum=[4.0, 2.0, 1.0],
            squared_sum=[4.0, 2.0, 1.0],
            signed_sum=[-4.0, 2.0, -1.0],
        )
    )
    hours, zones = _pooled(frame, "n_valid", _POLICY)
    assert hours["r2"] == pytest.approx(1 - 1 / np.var([1] * 5 + [5] * 2))
    assert zones["r2"] == pytest.approx(0.75)
    assert zones["bias"] == pytest.approx(0)
    assert all(
        row["r2"] is None for row in _pooled(frame.assign(reference_mean=1.0), "n_valid", _POLICY)
    )
    assert all(row["mae"] is None for row in _pooled(frame.assign(n_valid=0), "n_valid", _POLICY))


def test_distribution_uses_individual_values_and_balances_repeated_homes():
    frame = _rows().assign(w1=[1, 20, 3, 10, 12, 30], n_valid=8760)
    homes, zones = _distribution(frame, "w1", np.array([0.5]), _POLICY)
    assert homes["mean_w1"] == pytest.approx(0.5 * ((1 + 20 + 3) / 3 + (11 + 30) / 2))
    assert zones["mean_w1"] == pytest.approx((2 + 20 + 11 + 30) / 4)
    assert homes["value"] == 12 and zones["value"] == 12
    frame["r2"] = [np.nan, np.nan, np.nan, 0.5, 0.9, np.nan]
    row = next(_distribution(frame, "r2", np.array([0.5]), _POLICY))
    assert row["n_undefined"] == 4 and row["current_weight"] == 0 and row["value"] == 0.5


def test_histograms_normalize_after_merging_counts():
    part = pd.DataFrame(
        dict(
            bin_index=[-1, 0, 1],
            bin_kind=["underflow", "regular", "overflow"],
            left=[-np.inf, 0.0, 1.0],
            right=[0.0, 1.0, np.inf],
        )
    )
    data = []
    for period, zone, counts in [
        ("current", "A", [1, 0, 0]),
        ("current", "A", [0, 3, 0]),
        ("current", "B", [0, 0, 2]),
        ("late", "A", [1, 0, 1]),
    ]:
        data.append(part.assign(period=period, climate_zone=zone, count=counts))
    hours, zones = _histograms(pd.concat(data), _POLICY)
    for frame in (hours, zones):
        np.testing.assert_array_equal(frame["count"], [2, 3, 3])
        assert frame.n_hours.eq(8).all()
    np.testing.assert_allclose(hours.mass, [1 / 12 + 0.25, 0.25, 1 / 6 + 0.25])
    np.testing.assert_allclose(zones.mass, [1 / 16 + 0.25, 3 / 16, 0.5])


def test_temperature_excludes_unavailable_windows_and_retains_counts():
    reference = np.array([30.0, 33.0, 35.0])
    prediction = reference + np.array([1.0, 0.0, -2.0])
    rows = [
        measure(reference, prediction, np.array([True, True, False]), np.arange(n), [30.0])[0]
        for n in [0, 2, 3]
    ]
    frame = pd.concat([_rows().iloc[:3], pd.DataFrame(rows)], axis=1)
    for row in _temperature(frame, _POLICY):
        assert row["n_no_event"] == row["n_incomplete"] == row["n_complete"] == 1
        assert row["mean_reference_degree_hours"] == 3 and row["bias_degree_hours"] == 1
    for row in _indoor_hours(frame, _POLICY):
        assert row["n_valid"] == 2 and row["n_complete"] == 1
        assert row["mae"] == 0.5
        assert row["r2"] == pytest.approx(1 - 1 / 4.5)
    for row in _temperature(frame.iloc[:1], _POLICY):
        assert row["n_no_event"] == 1 and row["mae_degree_hours"] is None


def test_reconstruction_uses_window_totals_and_preserves_calendar_gaps():
    ix = np.array([0, 1, 26, 27])
    rows = []
    for n in (0, 1, 4):
        y = np.full(28, 29.0)
        y[ix[:n]] = 31.0
        p = np.full(28, 31.0)
        rows.append(measure(y, p, np.ones(28, dtype=bool), ix, [30], longest_run=True)[0])
    frame = pd.concat([_rows().iloc[:3], pd.DataFrame(rows)], axis=1)
    assert frame.reference_longest_run_hours.tolist() == [0, 1, 2]
    assert frame.reference_hours_above.tolist() == [0, 1, 4]
    for row, w in zip(
        _temperature(frame, _POLICY), [np.full(3, 1 / 3), np.array([0.25, 0.5, 0.25])], strict=True
    ):
        y = np.array([0, 1, 2])
        mse = w @ np.square(2 - y)
        assert row["rmse_longest_run_hours"] == pytest.approx(np.sqrt(mse))
        assert row["r2_longest_run_hours"] == pytest.approx(1 - mse / (w @ (y - w @ y) ** 2))


def test_reject_missing_and_duplicated_case_ids(tmp_path):
    panel = _rows().iloc[:2].assign(state_kind="baseline")
    for cases in [[0], [0, 0], [0, 2]]:
        table = pd.DataFrame(dict(case_id=cases, short_name="ff", target="x"))
        table.to_parquet(tmp_path / "test.parquet", index=False)
        with pytest.raises(ValueError, match="case"):
            _read([tmp_path], "test", ["target"], dict(short_name="ff"), panel, "target", ["x"])


def test_reject_wrong_zone_even_if_national_totals_match():
    support = (
        _rows()
        .iloc[:2]
        .assign(
            short_name="ff",
            variant="continuous",
            target="x",
            unit="kW",
            state_kind="baseline",
            n_valid=[5, 7],
        )
    )
    raw = support.assign(count=[2, 3])
    _check_support(pd.concat([raw, raw.assign(count=[3, 4])]), "count", support)
    with pytest.raises(ValueError, match="per-zone"):
        _check_support(support.assign(count=[7, 5]), "count", support)


@pytest.mark.parametrize(
    ("period_balance", "share", "expected"),
    [
        (None, 0.5, 4.5),
        ("observed", 1 / 3, 6.0),
    ],
)
def test_reducer_applies_saved_period_balance(tmp_path, period_balance, share, expected):
    # One home in three periods. Legacy specifications omit the pooling policy.
    site = tmp_path / "site"
    site.mkdir()
    keys = pd.DataFrame(dict(period=["current", "mid", "late"], state_kind="baseline"))
    keys.assign(n_eligible=1).to_parquet(site / "coverage.parquet")
    keys.assign(
        case_id=["a", "b", "c"], building_id=1, construction_amy_id="s", climate_zone="A"
    ).to_parquet(site / "membership.parquet")
    model = {"short_name": "ff", "variant": "continuous"}
    pd.DataFrame(
        dict(
            case_id=["a", "b", "c"],
            target="net_electricity",
            unit="kW",
            n_valid=8760,
            w1=[0.0, 6.0, 12.0],
            **model,
        )
    ).to_parquet(site / "distance.parquet")
    spec = {"analyses": {"distance": dict(operation="wasserstein_1", targets=["net_electricity"])}}
    if period_balance:
        spec["period_balance"] = period_balance
    (site / "specification.yaml").write_text(json.dumps(spec))
    manifest = dict(
        location="s",
        reference_sha256="hash",
        reference_view="audited",
        configurations=[model],
        cases=3,
        outputs={p.name: _digest(p) for p in site.iterdir()},
    )
    (site / "manifest.json").write_text(json.dumps(manifest))
    result = tmp_path / "pooled"
    reduce_hourly([site], result)
    meta = json.loads((result / "manifest.json").read_bytes())
    assert meta["period_balance"] == (period_balance or "current_future")
    rows = pd.read_parquet(result / "distance.parquet")
    pooled = rows.loc[rows.grouping.eq("pooled")]
    np.testing.assert_allclose(pooled.current_weight, share)
    np.testing.assert_allclose(pooled.mean_w1, expected)
