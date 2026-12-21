"""Whole-building budgets, frozen missing-target weights, and independent loop cadence."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from building_timeseries_modeling.features import (
    ExampleIndices,
    ModelInputs,
    PredictionBatch,
    PredictionContext,
    TrainingBatch,
)
from building_timeseries_modeling.ml.artifacts import PredictorSpec
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import OutputSpec, TargetSpec
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.training.loop import TrainingConfig, fit
from building_timeseries_modeling.training.panel import metric_record, panel_weights
from building_timeseries_modeling.training.planning import MixedSplitConfig, make_mixed_split


def test_common_split_charges_whole_groups_once_and_retains_climate_capacity() -> None:
    rows = pd.DataFrame(
        {
            "building_id": np.arange(240),
            "construction_amy_id": np.repeat([f"amy{i}" for i in range(24)], 10),
            "climate_zone": np.repeat(["A", "B"], 120),
            "eligible": True,
            "source_future": np.arange(240) % 2 == 0,
            "state": "DC",
            "puma": "P",
        }
    )
    rows["building_key"] = "release:" + rows.building_id.astype(str)
    rows.loc[0, "eligible"] = False
    coverage = rows[["building_id"]].assign(qualified=True)
    config = MixedSplitConfig(
        aggregation_groups=2,
        diversity_groups=2,
        aggregation_minimum=10,
        preferred_large_maximum=20,
        small_minimum=5,
        small_maximum=10,
    )
    split = make_mixed_split(rows, coverage, config)
    assert split.buildings.role.eq("validation").sum() == round(239 * 0.2)
    assert split.buildings.loc[0, "role"] == "excluded"
    assert split.holdouts.construction_amy_id.nunique() == 4
    assert split.buildings.loc[split.buildings.held_amy, "role"].eq("validation").all()
    assert (
        split.buildings.loc[split.buildings.role.eq("train")]
        .groupby("climate_zone")
        .size()
        .ge(60)
        .all()
    )
    assert not set(split.aggregation.building_id) & set(
        split.buildings.loc[split.buildings.role.eq("train"), "building_id"]
    )
    pd.testing.assert_frame_equal(
        split.buildings,
        make_mixed_split(
            rows.sample(frac=1, random_state=9).sort_values("building_id"), coverage, config
        ).buildings,
    )


def test_composite_equal_buildings_not_anchor_counts_and_combined_ratios() -> None:
    spec = TargetSpec(
        outputs=(
            OutputSpec(name="energy", source_column="e", unit="kW"),
            OutputSpec(name="missing", source_column="m", unit="kW"),
        )
    )
    observations = pd.DataFrame(
        {
            "observation_row": [0, 1, 2],
            "building_id": [10, 11, 12],
            "climate_zone": "A",
            "source": "current",
            "period": "current",
            "state_kind": ["baseline", "baseline", "upgraded"],
            "construction_amy_id": ["one", "one", "two"],
            "held_amy": True,
        }
    )
    anchors = pd.DataFrame(
        {"observation_row": [0, 1, 1, 1, 2], "valid_energy": True, "valid_missing": False}
    )
    weights = panel_weights(observations, anchors, spec)
    np.testing.assert_allclose(weights.composite[:, 0], [0.25, 1 / 12, 1 / 12, 1 / 12, 0.5])
    np.testing.assert_allclose(weights.unseen[:, 0], weights.composite[:, 0])
    assert weights.support["targets"]["energy"]["supported_requested_mass"] == 0.5
    assert weights.support["targets"]["missing"]["supported_requested_mass"] == 0
    assert not weights.composite[:, 1].any()
    truth, error = np.array([1, 2, 2, 2, 5]), np.array([1, 3, 3, 3, -2])
    w = weights.composite[:, 0]
    values = [
        w.sum(),
        w @ truth,
        w @ truth**2,
        w @ abs(truth),
        w @ error,
        w @ abs(error),
        w @ error**2,
    ]
    result = metric_record(values, 2)
    assert result["mse"] == pytest.approx(4.5)
    assert result["rmse"] == pytest.approx(np.sqrt(4.5))
    assert result["bias"] == pytest.approx(0)
    assert result["wape"] == pytest.approx((w @ abs(error)) / (w @ abs(truth)))
    assert result["r2"] == pytest.approx(1 - (w @ error**2) / (w @ truth**2 - (w @ truth) ** 2))
    assert (
        metric_record([1, 0, 0, 0, 1, 1, 1], 1)["wape_unavailable_reason"]
        == "zero_weighted_absolute_truth"
    )


def test_checkpoint_without_evaluation_keeps_optimizer_counts(tmp_path) -> None:
    layout = StaticLayout.build()
    targets = TargetSpec(
        mean_steps=4, outputs=(OutputSpec(name="temperature", source_column="t", unit="degC"),)
    )
    spec = PredictorSpec(
        architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(8,))),
        targets=targets,
        layout=layout,
        dynamic_names=("one",),
        history_steps=4,
    )
    predictor = spec.build()
    inputs = PredictionBatch(
        ModelInputs(
            torch.zeros(2, layout.numeric_width),
            torch.zeros((2, len(layout.category_specs)), dtype=torch.long),
            torch.ones(2, 4, 1),
        ),
        PredictionContext(torch.zeros(2, 4, 4)),
    )
    batch = TrainingBatch(
        inputs,
        torch.ones(2, 1),
        torch.ones((2, 1), dtype=torch.bool),
        ExampleIndices(torch.tensor([0, 1]), torch.tensor([20, 20])),
    )

    class Presentation:
        def __init__(self):
            self.panels = {}
            self.panel_weights = {}

        def batches(self, epoch):
            yield batch

        def evaluation_batches(self, panel, batch_size):
            yield batch

    calls = []

    def assess(model, batch_size):
        calls.append(batch_size)
        return {"normalized_mse": float((model(inputs) - batch.targets).square().mean().detach())}

    fit(
        predictor,
        spec,
        Presentation(),
        TrainingConfig(epochs=3, evaluate_every=3, checkpoint_every=2),
        tmp_path,
        assessment=assess,
    )
    history = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert len(calls) == 2 and history[1]["selection_score"] is None
    checkpoint = torch.load(tmp_path / "checkpoint-0002.pt", weights_only=True)
    assert checkpoint["cumulative_optimizer_steps"] == 2
    assert checkpoint["cumulative_presentations"] == 4
    assert not (tmp_path / "test-assessment.json").exists()
