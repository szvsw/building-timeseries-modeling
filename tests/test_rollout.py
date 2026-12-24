"""Calendar anchors and recurrent state are independent of execution chunks."""

import numpy as np
import pytest
import torch

from building_timeseries_modeling.features import ModelInputs, PredictionBatch, PredictionContext
from building_timeseries_modeling.inference.rollout import _quarter_weather, predict_years
from building_timeseries_modeling.ml.artifacts import PredictorSpec
from building_timeseries_modeling.ml.autoregressive import (
    AutoregressiveConfig,
    AutoregressivePredictor,
    predict_sequence,
)
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.encoding import StaticLayout


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_first_day_weather_interpolates_only_the_first_three_channels():
    weather = torch.arange(8760, dtype=torch.float32)[None, :, None].expand(2, -1, 6)
    values = _quarter_weather(weather, repeat=True)
    torch.testing.assert_close(values[0, :4, 0], torch.tensor([17.25, 11.5, 5.75, 0.0]))
    assert (values[1, :4, 3:] == 0).all()
    torch.testing.assert_close(values[:, 3::4], weather)


def _case(history: int, recurrent: bool):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        layout = StaticLayout.build()
        spec = PredictorSpec(
            architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(12,))),
            targets=seven_targets(),
            layout=layout,
            dynamic_names=("weather", "gains"),
            history_steps=history,
            autoregressive=AutoregressiveConfig(hidden_width=8, physical_feedback=False)
            if recurrent
            else None,
        )
        model = spec.build().eval()
        if isinstance(model, AutoregressivePredictor):
            model.state_readout.reset_parameters()
        x = ModelInputs(
            torch.zeros(2, layout.numeric_width),
            torch.zeros(2, len(layout.category_specs), dtype=torch.long),
            torch.randn(2, 35040 + 96, 2),
        )
        return model, PredictionBatch(x, PredictionContext(torch.rand(2, 35040 + 96, 4) * 1000))


def _segment(model, batch, first, count):
    # Fresh prediction of the specified hourly bins with their true trailing history.
    x = batch.inputs
    window = slice(100 + 4 * first - model.network.history_steps, 96 + 4 * (first + count))
    subset = PredictionBatch(
        ModelInputs(x.static, x.categorical, x.dynamic[:, window]),
        PredictionContext(batch.context.prescribed_w[:, window]),
    )
    return predict_sequence(model, subset, steps=count).detach().numpy()


@pytest.mark.parametrize("history", [5, 33, 97])
def test_first_and_last_annual_anchors(history):
    model, batch = _case(history, False)
    prediction = predict_years(model, batch, chunk_hours=512)
    assert prediction.shape == (2, 8760, 7)
    for hour in (0, 1, 511, 512, 8759):
        np.testing.assert_allclose(
            prediction[:, hour : hour + 1], _segment(model, batch, hour, 1), atol=2e-5, rtol=1e-5
        )
    with pytest.raises(ValueError, match="GRU"):
        predict_years(model, batch, reset_every_hours=25)


@pytest.mark.parametrize("cadence", [25, 101])
def test_resets_keep_true_history_and_restart_only_on_requested_hours(cadence):
    model, batch = _case(97, True)
    continuous = predict_years(model, batch, chunk_hours=173)
    alternate = predict_years(model, batch, chunk_hours=89)
    restarted = predict_years(model, batch, chunk_hours=17, reset_every_hours=cadence)
    joined = predict_years(model, batch, chunk_hours=173, reset_every_hours=cadence)
    np.testing.assert_allclose(continuous, alternate, atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(restarted, joined, atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(
        restarted[:, :cadence], continuous[:, :cadence], atol=2e-5, rtol=1e-5
    )
    assert not np.allclose(restarted[:, cadence], continuous[:, cadence])
    for start in (cadence, 2 * cadence, 8759 // cadence * cadence):
        count = min(cadence, 8760 - start)
        np.testing.assert_allclose(
            restarted[:, start : start + count],
            _segment(model, batch, start, count),
            atol=2e-5,
            rtol=1e-5,
        )
