"""Test public inference against contiguous predictions using the small local fixture."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from building_timeseries_modeling import Buildings, Predictions, Surrogate, Weather
from building_timeseries_modeling.ml.artifacts import PredictorSpec, save_predictor
from building_timeseries_modeling.ml.autoregressive import (
    AutoregressiveConfig,
    AutoregressivePredictor,
)
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.resstock.physical import MODEL_CHANNELS, WEATHER_CHANNELS
from building_timeseries_modeling.resstock.sizing import WeatherSite

EXAMPLE = Path(__file__).parent / "fixtures/single_building_year"


def _example(tmp_path, recurrent):
    spec = PredictorSpec(
        architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(16,))),
        targets=seven_targets(),
        layout=StaticLayout.build(),
        dynamic_names=MODEL_CHANNELS,
        history_steps=97,
        autoregressive=AutoregressiveConfig(hidden_width=8, physical_feedback=False)
        if recurrent
        else None,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        predictor = spec.build()
        if isinstance(predictor, AutoregressivePredictor):
            predictor.state_readout.reset_parameters()
    save_predictor(tmp_path / "predictor.pt", predictor, spec)
    model = Surrogate.load(tmp_path / "predictor.pt")
    weather_frame = pd.read_parquet(EXAMPLE / "weather.parquet")
    weather = Weather(
        torch.tensor(weather_frame[list(WEATHER_CHANNELS)].to_numpy()), WeatherSite(34, -81, 50), -5
    )
    house = json.loads((EXAMPLE / "features.json").read_text())
    buildings = Buildings.from_frame(pd.DataFrame([house], index=pd.Index([37])), weather)
    schedules = buildings.schedules_from_frame(pd.read_parquet(EXAMPLE / "activities.parquet"))
    return model, buildings, schedules


@pytest.mark.parametrize("recurrent", [False, True])
def test_short_period_matches_same_origin_across_chunks(tmp_path, recurrent):
    model, buildings, schedules = _example(tmp_path, recurrent)
    full = model.predict(buildings, schedules, end="2018-01-04", chunk_hours=13)
    part = model.predict(
        buildings,
        schedules,
        start="2018-01-03",
        end="2018-01-04",
        warmup_hours=None,
        chunk_hours=24,
    )
    torch.testing.assert_close(part.values, full.values[:, 48:], atol=2e-5, rtol=1e-5)
    warm = model.predict(buildings, schedules, start="2018-01-03", end="2018-01-04")
    previous = model.predict(
        buildings, schedules, start="2018-01-02", end="2018-01-04", warmup_hours=0
    )
    torch.testing.assert_close(warm.values, previous.values[:, 24:], atol=2e-5, rtol=1e-5)
    assert part.time[0] == pd.Timestamp("2018-01-03")
    assert part.interval_ends[-1] == pd.Timestamp("2018-01-04")
    assert part.dims == ("building", "hour")
    assert part.to_frame().index[0] == (37, pd.Timestamp("2018-01-03"))
    with pytest.raises(ValueError, match="whole hours"):
        model.predict(buildings, schedules, start="2018-01-01 01:30")
    with pytest.raises(ValueError, match="nonempty"):
        model.predict(buildings, schedules, start="2018-01-04", end="2018-01-01")


def test_gru_resets_follow_the_year_across_chunks_and_warmup_windows(tmp_path):
    model, buildings, schedules = _example(tmp_path, True)

    def predict(**kwargs):
        return model.predict(buildings, schedules, end="2018-01-10", **kwargs).values

    default = predict(chunk_hours=13)
    continuous = predict(reset_every_hours=None)
    torch.testing.assert_close(default[:, :101], continuous[:, :101], atol=2e-5, rtol=1e-5)
    assert not torch.allclose(default[:, 101], continuous[:, 101])

    # Starting cold at hour 96 still resets at hours 101 and 202.
    short = predict(start="2018-01-05", warmup_hours=0, reset_every_hours=101)
    torch.testing.assert_close(short[:, 5:], default[:, 101:], atol=2e-5, rtol=1e-5)
    # Full warmup from the most recent reset recovers the annual slice.
    replay = predict(start="2018-01-08", warmup_hours=None)
    torch.testing.assert_close(replay, default[:, 168:], atol=2e-5, rtol=1e-5)
    # A 25-hour cadence resets at hour 200, inside the 24-hour warmup for hour 204.
    custom = predict(start="2018-01-09 12:00", reset_every_hours=25)
    fresh = predict(start="2018-01-09 08:00", warmup_hours=0, reset_every_hours=None)
    torch.testing.assert_close(custom, fresh[:, 4:], atol=2e-5, rtol=1e-5)

    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="reset_every_hours"):
            predict(reset_every_hours=invalid)


def test_feedforward_ignores_reset_cadence(tmp_path):
    model, buildings, schedules = _example(tmp_path, False)
    default = model.predict(buildings, schedules, end="2018-01-06")
    continuous = model.predict(buildings, schedules, end="2018-01-06", reset_every_hours=None)
    torch.testing.assert_close(default.values, continuous.values)


@pytest.mark.parametrize("recurrent", [False, True])
def test_weather_scenarios_replay_independent_operating_histories(tmp_path, recurrent):
    model, buildings, schedules = _example(tmp_path, recurrent)
    original = buildings.weather
    changed = original.hourly.clone()
    changed[..., 0] += 6
    changed[..., 3:] *= 0.75
    warm = Weather(changed, original.site, original.utc_offset_hours)
    # Include pre-year forcing, state warmup and a reset inside the prediction.
    start, end = "2018-01-01 12:00", "2018-01-06"
    scenarios = {2050: warm, 2020: original, 2051: warm}
    results = model.predict_weather_scenarios(
        buildings, schedules, scenarios, start=start, end=end, boundary="periodic", chunk_hours=17
    )
    assert list(results) == list(scenarios)
    for year, weather in scenarios.items():
        expected = model.predict(
            buildings, schedules, weather, start=start, end=end, boundary="periodic", chunk_hours=17
        )
        assert results[year].time.equals(expected.time)
        torch.testing.assert_close(results[year].values, expected.values)
    assert not torch.equal(results[2020].values, results[2050].values)
    assert results[2051].values.data_ptr() != results[2050].values.data_ptr()
    with pytest.raises(ValueError, match="at least one"):
        model.predict_weather_scenarios(buildings, schedules, {})
    with pytest.raises(ValueError, match="UTC offset"):
        model.predict_weather_scenarios(
            buildings, schedules, {"ok": original, "wrong": Weather(changed, original.site, -6)}
        )


def test_trial_building_schedule_identity_and_coincidence():
    raw = torch.arange(12 * 4 * 7).reshape(12, 4, 7).float()
    times = pd.date_range("2018-01-01", periods=4, freq="h")
    y = Predictions(raw, times, -6, pd.Index([17, 4]), trials=3, realizations=2)
    assert y.dims == ("trial", "building", "schedule", "hour")
    assert y.electricity_kw.shape == (3, 2, 2, 4)
    assert y.to_frame().loc[(1, 4, 1, times[2]), "electricity_kw"] == raw[7, 2, 0].item()
    torch.testing.assert_close(y.electricity_kw.sum(dim=1)[1, 1], raw[5, :, 0] + raw[7, :, 0])
    one = Predictions(raw, times, -6, pd.Index([7]), trials=None, realizations=12)
    assert one.dims == ("schedule", "hour")
    assert one.to_frame().index[0] == (7, 0, times[0])
