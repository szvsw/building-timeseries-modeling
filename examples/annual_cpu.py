"""Offline CPU example. From the source checkout run `uv run python examples/annual_cpu.py`.

By default the learned correction is identically zero, to check hourly alignment
and prescribed loads. This example is untrained. Optionally use
`--checkpoint <local-predictor.pt>` to predict with real weights instead.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from building_timeseries_modeling.inference.recorded import RecordedYear
from building_timeseries_modeling.inference.rollout import predict_years, prepare_years
from building_timeseries_modeling.ml.artifacts import PredictorSpec, load_predictor
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.resstock.expansion import ACTIVITY_NAMES
from building_timeseries_modeling.resstock.physical import MODEL_CHANNELS, WEATHER_CHANNELS

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/single_building_year"


def example_year() -> RecordedYear:
    # The fixture is already on the local-standard, interval-ending clock.
    state = json.loads((FIXTURE / "features.json").read_bytes())
    frame = pd.read_parquet(FIXTURE / "activities.parquet")
    for name in ACTIVITY_NAMES:
        state[name + ".mean"] = frame[name].to_numpy(dtype=float).mean()
    activities = frame[[*ACTIVITY_NAMES, "occupants"]].to_numpy(dtype=np.float32)
    weather = pd.read_parquet(FIXTURE / "weather.parquet")[list(WEATHER_CHANNELS)]
    amy = weather.to_numpy(dtype=np.float32)
    return RecordedYear("30920-baseline", pd.DataFrame([state]), activities, amy, amy)


def main(checkpoint: Path | None) -> None:
    torch.set_num_threads(2)
    if checkpoint is None:
        spec = PredictorSpec(
            layout=StaticLayout.build(),
            architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(16,))),
            targets=seven_targets(),
            dynamic_names=MODEL_CHANNELS,
            history_steps=97,
        )
        model = spec.build().eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
    else:
        model, spec = load_predictor(checkpoint)
    inputs = prepare_years(spec, [example_year()])
    hourly = predict_years(model, inputs)[0]
    if checkpoint is None:
        # Drop the duplicated January 1 lead-in. Mean power over four quarters,
        # converted from W to kW, must equal the four predicted fuel channels.
        watts = inputs.context.prescribed_w[0, 96:].numpy()
        expected_kw = watts.reshape(8760, 4, 4).mean(axis=1) / 1000
        np.testing.assert_allclose(hourly[:, [0, 4, 5, 6]], expected_kw, atol=1e-6)
        np.testing.assert_allclose(hourly[[0, -1], 0], [0.146521, 0.149962], atol=1e-5)
        np.testing.assert_allclose(hourly[:, 0].sum(dtype=float), 3535.110, atol=0.003)
        print("Prescribed loads only. All 8,760 hourly fuel checks passed.")
    print(f"Net electricity, first and last hour (kW): {hourly[0, 0]:.6f}, {hourly[-1, 0]:.6f}")
    print(f"Net electricity, full year (kWh): {hourly[:, 0].sum(dtype=float):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    main(parser.parse_args().checkpoint)
