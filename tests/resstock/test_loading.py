"""Clock alignment must preserve paired schedules/targets and missingness."""

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from building_timeseries_modeling.resstock.expansion import ACTIVITY_NAMES
from building_timeseries_modeling.resstock.loading import (
    WindowConfig,
    assemble_windows,
    read_windows,
)


def test_published_clock_keeps_values_paired_and_reports_boundaries(tmp_path) -> None:
    states = pd.DataFrame(
        {
            "bldg_id": [2, 1, 3],
            "upgrade": [0, 0, 0],
            "in.occupants": [0, 2, 0],
            "in.occupants__status": [0, 0, 2],
            "utc_offset_hours": [-6, -6, -6],
            "dst_start_day": [70, 70, 70],
            "dst_end_day": [308, 308, 308],
            **{f"{name}.mean": [0.2, 0.2, 0.2] for name in ACTIVITY_NAMES},
        }
    )
    records = []
    # Central time moves each published EST quarter back four positions.
    for building, window, start in (
        (1, 0, 10),
        (2, 0, 10),
        (3, 0, 10),
        (1, 1, 2),
        (1, 2, 6),
        (1, 3, 6630),
    ):
        for quarter in range(start, start + 2):
            records.append(
                {
                    "bldg_id": building,
                    "upgrade": 0,
                    "window_id": window,
                    "timestep": quarter,
                    "final_timestep": start + 1,
                    "out.schedules.clothes_washer": 0.1 * (quarter - start + 1),
                    "out.schedules.occupants": np.nan,
                    "target": float(quarter) if building == 1 else np.nan,
                }
            )
    # Exercise exact-file reading inside a Hive-looking directory.
    path = tmp_path / "upgrade=0" / "windows.parquet"
    path.parent.mkdir()
    pd.DataFrame(records).to_parquet(path, index=False)
    loaded = read_windows(
        states,
        path,
        config=WindowConfig(source_clock="published_est", window_steps=2),
        target_columns=("target",),
    )
    assert loaded.states.bldg_id.tolist() == [2, 1, 3]
    assert loaded.window_keys.bldg_id.tolist() == [1, 2, 3]
    assert loaded.state_rows.tolist() == [1, 0, 2]
    assert loaded.quarter_indices.tolist() == [[6, 7], [6, 7], [6, 7]]
    assert loaded.target_values is not None
    torch.testing.assert_close(loaded.target_values[0, :, 0], torch.tensor([10.0, 11.0]))
    assert torch.isnan(loaded.target_values[1]).all()
    torch.testing.assert_close(loaded.activities.values[0, :, 0], torch.tensor([0.1, 0.2]))
    assert loaded.activities.available[:, 0].tolist() == [True, True, True]
    assert not loaded.activities.available[:, 1:-1].any()
    assert loaded.activities.available[:, -1].tolist() == [False, True, False]
    assert loaded.activities.occupancy_fraction.eq(0).all()
    assert [item.reason for item in loaded.exclusions] == [
        "outside_local_year",
        "missing_previous_weather_anchor",
        "dst_transition_day",
    ]


def test_declared_local_clock_is_not_shifted_again() -> None:
    with pytest.raises(ValidationError):
        WindowConfig()  # type: ignore[call-arg]
    states = pd.DataFrame(
        {"bldg_id": [1], "upgrade": [0], **{f"{name}.mean": [0.2] for name in ACTIVITY_NAMES}}
    )
    frame = pd.DataFrame(
        {
            "bldg_id": [1, 1],
            "upgrade": [0, 0],
            "window_id": [0, 0],
            "timestep": [3, 4],
            "final_timestep": [4, 4],
        }
    )
    loaded = assemble_windows(
        states, frame, config=WindowConfig(source_clock="local_standard", window_steps=2)
    )
    assert loaded.quarter_indices.tolist() == [[3, 4]]
    assert not loaded.activities.available.any()
    with pytest.raises(ValueError, match="contiguous"):
        assemble_windows(
            states,
            frame.assign(timestep=[3, 5]),
            config=WindowConfig(source_clock="local_standard", window_steps=2),
        )
