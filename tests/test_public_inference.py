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


@pytest.mark.parametrize("recurrent", [False, True])
def test_short_period_matches_same_origin_across_chunks(tmp_path, recurrent):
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
