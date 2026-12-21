"""Season reduction must retain identities, bound allocation, and never replace failures."""

from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch

from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.resident import AdmissionReport, ResidentFeatures
from building_timeseries_modeling.resstock.sources import ResStockSources, WindowChunk
from building_timeseries_modeling.training.bank import ResidentBank, window_selection_masks
from building_timeseries_modeling.training.mixed import MixedPresentation
from building_timeseries_modeling.training.residency import ResidencyConfig, SamplingConfig
from building_timeseries_modeling.training.selection import SelectionPolicy, WindowDraw


def test_identity_selection_is_order_independent_and_rotates_without_global_rng() -> None:
    ids = [f"observation-{i}" for i in range(1000)]
    state = np.random.get_state()
    first = window_selection_masks(ids, 2, 71)
    assert all(int(value).bit_count() == 2 for value in first)
    assert np.array_equal(first, window_selection_masks(reversed(ids), 2, 71)[::-1])
    assert np.array_equal(first[::3], window_selection_masks(ids[::3], 2, 71))
    assert not np.array_equal(first, window_selection_masks(ids, 2, 72))
    assert np.array_equal(window_selection_masks(ids, 4, 71), np.full(1000, 15))
    assert np.array_equal(state[1], np.random.get_state()[1])
    for invalid in (0, 5):
        with pytest.raises(ValueError):
            window_selection_masks(ids, invalid, 71)
        with pytest.raises(ValueError):
            ResidencyConfig(windows_per_observation=invalid)


def test_reduced_bank_has_fixed_seasons_no_replacement_and_original_epoch_budget(
    monkeypatch,
) -> None:
    observations = pd.DataFrame(
        {
            "observation_row": np.arange(4),
            "observation_uid": [f"o-{i}" for i in range(4)],
            "building_id": np.arange(4) + 1,
            "construction_row": 0,
            "source": "current",
            "leaf_id": "current/upgrade=0",
            "puma": "one",
        }
    )
    seed = 81
    masks = window_selection_masks(observations.observation_uid, 2, seed)
    observations["selected_window_mask"] = masks
    first_chosen = [i for i in range(4) if masks[0] & (1 << i)]
    absent, rejected = first_chosen
    source_pairs = [
        (row, window) for row in range(4) for window in range(4) if (row, window) != (0, absent)
    ]
    compiled_counts = []

    def compile_rows(frame, device):
        compiled_counts.append(len(frame))
        return SimpleNamespace(resident_bytes=0)

    def windows(frame, targets, *, steps, seed, fixed):
        raw = torch.ones(len(source_pairs), steps, 19)
        for i, (row, window) in enumerate(source_pairs):
            raw[i, :, 0] = -1 if (row, window) == (0, rejected) else row * 4 + window
        return WindowChunk(
            raw,
            torch.ones(len(source_pairs), steps, 6),
            torch.ones(len(source_pairs), 12, dtype=torch.bool),
            torch.arange(1000, 1000 + steps).expand(len(source_pairs), -1),
            torch.tensor([row for row, _ in source_pairs]),
            torch.tensor([window for _, window in source_pairs]),
            {"dst_transition": 1},
        )

    def screen(features):
        keep = features.activity_values[:, -1, 0] >= 0
        return AdmissionReport(torch.where(keep)[0], torch.where(~keep)[0], {})

    monkeypatch.setattr(ResidentFeatures, "screen", screen)
    sources = cast(
        ResStockSources,
        SimpleNamespace(
            compile=compile_rows,
            windows=windows,
            climate=SimpleNamespace(daily_temperature_c=torch.zeros(1, 365)),
        ),
    )
    bank = ResidentBank.load(
        sources,
        observations,
        seven_targets(),
        steps=192,
        history_steps=97,
        seed=seed,
        fixed=False,
        device="cpu",
        windows_per_observation=2,
    )
    assert compiled_counts == [4] and len(bank.observations) == 4
    assert bank.report["capacity_windows"] == 8
    assert bank.report["raw_allocation_bytes"] == 8 * 192 * 25 * 4
    assert bank.report["windows"] == 6 and bank.report["admitted_observations"] == 3
    assert bank.report["omissions"]["unavailable_selected_source_window"] == 1
    assert bank.report["omissions"]["incomplete_physical_window"] == 1
    assert bank.report["window_selection"]["upstream_omissions_all_four_windows"] == {
        "dst_transition": 1
    }
    actual = set(zip(bank.observation_rows.tolist(), bank.window_ids.tolist(), strict=True))
    expected = {
        (row, window)
        for row, window in source_pairs
        if masks[row] & (1 << window) and (row, window) != (0, rejected)
    }
    assert actual == expected and not any(row == 0 for row, _ in actual)
    captured = []

    def draw(pools, policy, *, count, **kwargs):
        captured.append(count)
        return WindowDraw(torch.arange(count) % bank.count, {}, {}, {})

    monkeypatch.setattr("building_timeseries_modeling.training.mixed.draw_windows", draw)
    presentation = cast(
        MixedPresentation,
        SimpleNamespace(
            bank=bank,
            residency_index=0,
            options=torch.full((bank.count, 1), 96),
            option_counts=torch.ones(bank.count),
            normalization_examples=None,
            sampling=SamplingConfig(),
            pools={},
            policy=SelectionPolicy(),
            device="cpu",
        ),
    )
    _, ends = MixedPresentation._draw(presentation, 1, "training")
    assert captured == [4 * 3] and len(ends) == 12
    # Default four-window loading stays exactly the same as explicitly requesting four.
    old_observations = observations.drop(columns="selected_window_mask")
    default = ResidentBank.load(
        sources, old_observations, seven_targets(), steps=96, seed=seed, fixed=False, device="cpu"
    )
    explicit = ResidentBank.load(
        sources,
        old_observations,
        seven_targets(),
        steps=96,
        seed=seed,
        fixed=False,
        device="cpu",
        windows_per_observation=4,
    )
    for field in ("raw", "observation_rows", "window_ids"):
        torch.testing.assert_close(
            getattr(default, field), getattr(explicit, field), rtol=0, atol=0
        )
    assert default.report["omissions"] == explicit.report["omissions"]
    assert "window_selection" not in default.report
