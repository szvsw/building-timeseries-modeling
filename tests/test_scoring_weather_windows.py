"""Strict under-temperature run lengths and paired weather-window demand checks."""

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.evaluation import HourlyTargets
from building_timeseries_modeling.scoring import Configuration
from building_timeseries_modeling.scoring.hourly.inputs import HourlyBatch, Location
from building_timeseries_modeling.scoring.hourly.temperature_windows import (
    ExposurePlan,
    TemperatureWindows,
    measure,
)
from building_timeseries_modeling.scoring.hourly.weather_events import Windows
from building_timeseries_modeling.weather import MeanTemperature, WeatherSeries, select


def test_cold_runs_respect_gaps_threshold_equality_and_freezing():
    # The omitted third hour and exact 5 °C both interrupt runs below 5 °C.
    y = np.array([-1.0, 4, 0, 1, 5, 3, 0, 4])
    ix = np.array([0, 1, 3, 4, 5, 6, 7])
    valid = np.ones(len(y), bool)
    low, high = measure(y, y + 1, valid, ix, [5, 10], cold=True, longest_run=True)
    assert low["reference_min_c"] == -1 and low["prediction_min_c"] == 0
    assert low["direction"] == "below" and low["bias_c"] == 1
    assert low["reference_hours_below"] == 6 and low["prediction_hours_below"] == 4
    assert low["reference_longest_run_hours"] == 3 and low["prediction_longest_run_hours"] == 2
    assert low["reference_degree_hours"] == 19 and low["prediction_degree_hours"] == 13
    assert high["reference_hours_below"] == 7 and high["reference_longest_run_hours"] == 5
    assert high["reference_degree_hours"] == 54
    valid[1] = False
    missing = measure(y, y, valid, ix, [5], cold=True, longest_run=True)[0]
    assert missing["status"] == "incomplete" and np.isnan(missing["reference_min_c"])
    assert np.isnan(missing["reference_longest_run_hours"])


def test_coldest_days_and_coldest_week_including_year_wrap():
    day = np.full(365, 15.0)
    day[[45, 90, 135, 180, 225]] = -10
    day[-2:] = day[:5] = -7
    weather = WeatherSeries(np.repeat(day, 24))
    week = MeanTemperature(name="cold", kind="mean_temperature", days=7, direction="min")
    days = week.model_copy(update={"days": 1, "top_k": 5})
    assert [e.start_day for e in select(weather, [days]).events] == [45, 90, 135, 180, 225]
    chosen = np.flatnonzero(select(weather, [week]).mask)
    np.testing.assert_array_equal(chosen, np.r_[0:120, 8712:8760])
    temp = np.zeros(8760)
    row = measure(temp, temp, np.isfinite(temp), chosen, [10], cold=True, longest_run=True)[0]
    assert row["reference_longest_run_hours"] == 120


def test_weather_demand_follows_case_weather_with_target_specific_validity():
    options = TemperatureWindows.model_validate(
        dict(
            operation="temperature_windows",
            thresholds_c=[30],
            cold_thresholds_c=[5, 10],
            cold_queries=["cold"],
            weather_demand=True,
            include_cooling_outage=False,
            longest_run=True,
            queries=[
                dict(name="hot", kind="mean_temperature", days=1),
                dict(name="cold", kind="mean_temperature", days=1, direction="min"),
            ],
        )
    )
    cases = pd.DataFrame(
        dict(
            building_id=[8, 9],
            period="mid",
            state_kind="baseline",
            weather_id=["w2", "w1"],
            state_key=["s2", "s1"],
        ),
        index=pd.Index(["b", "a"]),
    )
    windows = Windows(
        {
            ("w2", "hot"): np.array([0, 1]),
            ("w1", "hot"): np.array([2, 3]),
            ("w2", "cold"): np.array([2, 3]),
            ("w1", "cold"): np.array([0, 1, 2]),
        },
        pd.DataFrame(),
    )
    plan = ExposurePlan(options, windows, pd.DataFrame(index=cases.index))
    cfg = Configuration("h24-gru-encoders-heads", "GRU-EH-24-L", "continuous")
    y = np.zeros((2, 8760, 7))
    y[:, :4, :] = np.array([1.0, 3.0, 6.0, 7.0])[None, :, None]
    p = y.copy()
    p[:, :4, :] = np.array([5.0, 2.0, 9.0, 4.0])[None, :, None]
    valid = np.isfinite(y)
    valid[1, 0, HourlyTargets.names.index("delivered_heating")] = False
    batch = HourlyBatch(cfg, cases, y, p, valid)
    temp = plan.score(batch)
    assert set(temp.loc[temp.direction.eq("below"), "threshold_c"]) == {5, 10}
    demand = plan.demand(batch).set_index(["case_id", "query", "target"], verify_integrity=True)
    assert len(demand) == 8
    ref = demand.loc[("b", "hot", "net_electricity")]
    assert ref.reference_peak_kw == 3 and ref.prediction_peak_kw == 5
    assert ref.reference_mean == 2 and ref.reference_m2 == 2
    assert ref.signed_sum == 3 and ref.absolute_sum == 5 and ref.squared_sum == 17
    assert demand.loc[("a", "hot", "delivered_cooling")].reference_peak_kw == 7
    assert demand.loc[("b", "cold", "delivered_heating")].reference_mean == 6.5
    assert demand.loc[("a", "cold", "net_electricity")].n_valid == 3
    missing = demand.loc[("a", "cold", "delivered_heating")]
    assert missing.status == "incomplete" and missing.n_valid == 2
    assert np.isnan(missing.squared_sum) and np.isnan(missing.reference_peak_kw)
    with pytest.raises(ValueError, match="known weather"):
        TemperatureWindows.model_validate(options.model_dump() | dict(cold_queries=["unknown"]))


def test_whole_outage_minimum_is_independent_of_requested_onsets():
    # Cooling occurs just outside the standard lookback. The gap lasts two days.
    cases = pd.DataFrame(
        dict(
            building_id=[1], period="current", state_kind="baseline", weather_id="w", state_key="s"
        )
    )
    equipment = pd.DataFrame(
        dict(
            cooling_availability=["equipped"], cooling_unavailable_period="Jan 3 - Jan 4", dst=False
        )
    )
    y = np.zeros((1, 8760, 7))
    y[0, 23, HourlyTargets.names.index("delivered_cooling")] = 1
    config = Configuration("h24-gru-encoders-heads", "GRU-EH-24-L", "continuous")
    batch = HourlyBatch(config, cases, y, y, np.isfinite(y))

    def score(**settings):
        options = TemperatureWindows(
            operation="temperature_windows", thresholds_c=[30], onset_hours=[24], **settings
        )
        plan = ExposurePlan(options, Windows({}, pd.DataFrame()), equipment)
        return plan.score(batch).set_index("query")

    assert score().loc["first_24h", "eligibility"] == "no_prior_cooling"
    assert score(prior_cooling_hours=25).loc["active_outage", "n_hours"] == 48
    stricter = score(prior_cooling_hours=25, minimum_outage_hours=72)
    assert stricter.loc["active_outage", "eligibility"] == "too_short"
    assert stricter.loc["first_24h", "n_hours"] == 24
    assert stricter.loc["cooling_outage", "n_hours"] == 48
    for settings in (
        {"prior_cooling_hours": 0},
        {"minimum_outage_hours": -1},
        {"minimum_outage_hours": 8740},
    ):
        with pytest.raises(ValueError):
            score(**settings)


def test_absent_incomplete_and_zero_exposure():
    y = np.array([29.0, 30.0, 31.0])
    p = y + 1
    valid = np.array([True, True, False])
    for n, status in [(0, "no_event"), (2, "complete"), (3, "incomplete")]:
        row = measure(y, p, valid, np.arange(n), [30])[0]
        assert row["status"] == status
        if n == 2:
            assert row["reference_degree_hours"] == 0 and row["prediction_degree_hours"] == 1
            assert row["prediction_hours_above"] == 1
        else:
            assert np.isnan(row["reference_degree_hours"])


def test_weather_query_cannot_impersonate_interruption():
    with pytest.raises(ValueError, match="reserved"):
        TemperatureWindows.model_validate(
            dict(
                operation="temperature_windows",
                thresholds_c=[30],
                queries=[dict(name="first_72h", kind="mean_temperature")],
            )
        )


def test_weather_cache_is_offline_by_default(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from typing import cast

    from building_timeseries_modeling.inference import recorded_sources

    cases = pd.DataFrame(
        dict(
            building_id=[1],
            upgrade=[0],
            physical_state_hash=["hash"],
            state_key=["s1"],
            weather_id=["w"],
            operating_weather_id=["abc"],
        )
    )
    states = cases.assign(
        county="G0200130",
        cooling_type="None",
        cooling_capacity_btu_h=0,
        cooling_availability="absent",
        cooling_unavailable_period="Never",
    )
    weather = cases.assign(recipe="published_amy_csv", raw_sha256="def")
    refs = SimpleNamespace(cases=cases, states=states, weather=weather)
    location = cast(Location, SimpleNamespace(references=refs, cases=cases))
    options = TemperatureWindows.model_validate(
        dict(
            operation="temperature_windows",
            thresholds_c=[30],
            queries=[dict(kind="mean_temperature", name="hot", days=1)],
        )
    )

    class RequestedDownload(Exception):
        pass

    def refuse(*_args):
        raise RequestedDownload

    monkeypatch.setattr(recorded_sources, "weather_file", refuse)
    with pytest.raises(FileNotFoundError, match="offline"):
        ExposurePlan.prepare(location, options, tmp_path)
    with pytest.raises(RequestedDownload):
        ExposurePlan.prepare(location, options, tmp_path, download_weather=True)
    weather.loc[0, "operating_weather_id"] = "different"
    with pytest.raises(ValueError, match="Operating weather identity"):
        ExposurePlan.prepare(location, options, tmp_path, download_weather=True)
