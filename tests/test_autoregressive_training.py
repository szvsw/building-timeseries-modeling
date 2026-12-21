"""Sequence alignment/missingness, frozen weighted assessment, and optimizer accounting."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch
from torch import Tensor

from building_timeseries_modeling.features import ModelInputs, PredictionBatch, PredictionContext
from building_timeseries_modeling.ml.artifacts import PredictorSpec
from building_timeseries_modeling.ml.autoregressive import (
    AutoregressiveConfig,
    AutoregressivePredictor,
)
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import OutputSpec, TargetSpec, standardized_mse
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.resstock.resident import ResidentFeatures
from building_timeseries_modeling.resstock.sources import FileBindings, ResStockSources
from building_timeseries_modeling.training.autoregressive import (
    SequenceConfig,
    SequenceEvaluation,
    SequencePresentation,
    fit_autoregressive,
    sequence_batch,
    sequence_options,
)
from building_timeseries_modeling.training.bank import ResidentBank
from building_timeseries_modeling.training.loop import TrainingConfig
from building_timeseries_modeling.training.mixed import MixedPresentation
from building_timeseries_modeling.training.panel import (
    EvaluationPanel,
    metric_record,
    panel_weights,
)
from building_timeseries_modeling.training.residency import ResidencyConfig, SamplingConfig
from building_timeseries_modeling.training.selection import SelectionPolicy


class RecordedFeatures:
    """Deterministic exogenous fixture; label arrays are deliberately inaccessible."""

    def __init__(self, length: int):
        layout = StaticLayout.build()
        self.anchors = torch.tensor([191, 391])
        self.static = torch.zeros(2, layout.numeric_width)
        self.categories = torch.zeros((2, len(layout.category_specs)), dtype=torch.long)
        self.dynamic = torch.arange(2 * length).float().reshape(2, length, 1) / 100
        self.prescribed = torch.zeros(2, length, 4)

    def batch(self, rows: Tensor, endpoints: Tensor, *, history_steps: int) -> PredictionBatch:
        positions = endpoints[:, None] - torch.arange(history_steps - 1, -1, -1)
        return PredictionBatch(
            ModelInputs(
                self.static[rows], self.categories[rows], self.dynamic[rows[:, None], positions]
            ),
            PredictionContext(self.prescribed[rows[:, None], positions]),
        )


def make_bank(length: int, *, history_steps: int = 17) -> ResidentBank:
    targets = TargetSpec(
        outputs=(
            OutputSpec(name="energy", source_column="e", unit="kW", source_factor=4),
            OutputSpec(name="temperature", source_column="t", unit="degC"),
        )
    )
    raw = torch.zeros(2, length, 14)
    raw[:, :, 12] = torch.arange(length).float() / 100
    raw[:, :, 13] = torch.arange(length).float() / 10 + 15
    raw[1, :, 12:] += 1
    observations = pd.DataFrame(
        {
            "observation_row": [0, 1],
            "building_id": [10, 11],
            "climate_zone": "A",
            "source": "current",
            "period": "current",
            "state_kind": ["baseline", "upgraded"],
            "construction_amy_id": ["one", "two"],
            "held_amy": True,
        }
    )
    return ResidentBank(
        cast(ResidentFeatures, RecordedFeatures(length)),
        raw,
        torch.tensor([0, 1]),
        torch.tensor([0, 1]),
        observations,
        targets,
        history_steps,
        {"admitted_observations": 2},
    )


def make_model(bank: ResidentBank) -> tuple[AutoregressivePredictor, PredictorSpec]:
    torch.manual_seed(19)
    spec = PredictorSpec(
        architecture=ArchitectureConfig(
            static_encoder=DenseStackConfig(widths=(8,)),
            dynamic_encoder=DenseStackConfig(widths=(8,)),
            backbone=DenseStackConfig(widths=(8,)),
        ),
        targets=bank.targets,
        layout=StaticLayout.build(),
        dynamic_names=("forcing",),
        history_steps=bank.history_steps,
        autoregressive=AutoregressiveConfig(hidden_width=4),
    )
    model = spec.build()
    assert isinstance(model, AutoregressivePredictor)
    model.outputs.scale.copy_(torch.tensor([2.0, 5.0]))
    return model, spec


def make_panel(bank: ResidentBank, config: SequenceConfig, first: int = 20) -> EvaluationPanel:
    windows = torch.arange(2).repeat_interleave(config.steps)
    ends = (first + torch.arange(config.steps) * config.stride).repeat(2)
    _, valid = bank.targets.aggregate(
        bank.raw[windows[:, None], ends[:, None] - torch.arange(3, -1, -1), 12:]
    )
    anchors = pd.DataFrame(
        {
            "window_row": windows.numpy(),
            "observation_row": windows.numpy(),
            "endpoint": ends.numpy(),
            "timestep": ends.numpy(),
            **{
                f"valid_{target.name}": valid[:, i].numpy()
                for i, target in enumerate(bank.targets.outputs)
            },
        }
    )
    weights = panel_weights(bank.observations, anchors, bank.targets)
    return EvaluationPanel(bank, anchors, weights, ends, windows)


def test_sequence_gather_preserves_hourly_units_masks_and_exact_source_alignment() -> None:
    bank = make_bank(113)
    bank.raw[0, 39, 12] = torch.nan
    batch = sequence_batch(bank, torch.tensor([0, 1]), torch.tensor([20, 20]), SequenceConfig())
    assert batch.features.inputs.dynamic.shape == (2, 109, 1)
    assert batch.targets.shape == (2, 24, 2)
    torch.testing.assert_close(batch.features.inputs.dynamic[0, :, 0], torch.arange(4, 113) / 100)
    torch.testing.assert_close(batch.indices.timesteps[0], torch.arange(99, 192, 4))
    torch.testing.assert_close(batch.indices.timesteps[1], torch.arange(299, 392, 4))
    assert batch.targets[0, 0, 0] == pytest.approx(float(bank.raw[0, 17:21, 12].mean() * 4))
    assert not batch.target_valid[0, 5, 0]
    assert batch.target_valid[0, 5, 1]
    assert torch.isnan(batch.targets[0, 5, 0])
    saved = batch.features.inputs.dynamic.clone()
    bank.raw[:, :, 12:] = -1000
    changed = sequence_batch(bank, torch.tensor([0, 1]), torch.tensor([20, 20]), SequenceConfig())
    torch.testing.assert_close(changed.features.inputs.dynamic, saved, rtol=0, atol=0)


def test_24_hour_history_phases_cover_all_anchors_without_dropping_missing_tail() -> None:
    bank, config = make_bank(192, history_steps=97), SequenceConfig()
    # A missing thermal/electric label does not remove a valid temperature hour,
    # shorten the sequence, or turn a later hour into a new cold start.
    bank.raw[0, 188:, 12] = torch.nan
    options, counts = sequence_options(bank, config, chunk_windows=1)
    assert counts.tolist() == [4, 4]
    assert options.tolist() == [[96, 97, 98, 99], [96, 97, 98, 99]]
    batch = sequence_batch(bank, torch.zeros(4, dtype=torch.long), options[0].long(), config)
    assert batch.features.inputs.dynamic.shape == (4, 189, 1)
    assert batch.targets.shape == (4, 24, 2)
    torch.testing.assert_close(
        batch.indices.timesteps.flatten().sort().values, torch.arange(96, 192)
    )
    for phase in range(4):
        torch.testing.assert_close(
            batch.features.inputs.dynamic[phase, :, 0], torch.arange(phase, phase + 189) / 100
        )
        assert batch.target_valid[phase, :-1].all()
        assert not batch.target_valid[phase, -1, 0]
        assert batch.target_valid[phase, -1, 1]

    # The fixed panel keeps the final 189 source quarters, starting at quarter 3.
    panel_bank = make_bank(189, history_steps=97)
    panel = make_panel(panel_bank, config, first=96)
    fixed = sequence_batch(panel_bank, torch.arange(2), torch.tensor([96, 96]), config)
    torch.testing.assert_close(fixed.indices.timesteps[0], torch.arange(99, 192, 4))
    torch.testing.assert_close(fixed.indices.timesteps[1], torch.arange(299, 392, 4))
    model, _ = make_model(panel_bank)
    result = SequenceEvaluation(panel, config).assess(model.eval(), 2)
    assert result["valid_anchors"] == {"energy": 48, "temperature": 48}
    assert np.isfinite(result["normalized_mse"])


def test_sequence_panel_preserves_overlapping_windows_and_frozen_query_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bank = make_bank(113)
    bank.observation_rows.zero_()
    bank.features.anchors.copy_(torch.tensor([191, 195]))
    bank.raw[1, -4:, 12:] = torch.nan
    monkeypatch.setattr(ResidentBank, "load", lambda *args, **kwargs: bank)
    sources = cast(
        ResStockSources,
        SimpleNamespace(layout=StaticLayout.build(), bindings=FileBindings()),
    )
    default = EvaluationPanel.build(
        sources, bank.observations, bank.targets, device="cpu", steps=113, first_endpoint=20
    )
    full = EvaluationPanel.build(
        sources,
        bank.observations,
        bank.targets,
        device="cpu",
        steps=113,
        first_endpoint=20,
        preserve_window_queries=True,
    )
    assert len(default.anchors) == 25 and not default.preserve_window_queries
    assert len(full.anchors) == 48 and full.preserve_window_queries
    assert full.anchors.groupby("window_row").size().tolist() == [24, 24]
    assert full.anchors.duplicated(["observation_row", "timestep"]).sum() == 23
    assert not full.anchors.duplicated(["window_row", "endpoint"]).any()
    assert not full.anchors.iloc[-1][["valid_energy", "valid_temperature"]].any()
    assert (full.weights.composite[-1] == 0).all()
    np.testing.assert_allclose(full.weights.composite.sum(0), [1, 1])
    with pytest.raises(ValueError, match="complete fixed rollout"):
        SequenceEvaluation(default)
    assert len(SequenceEvaluation(full).rows) == 2

    root = tmp_path / "sequence-panel"
    full.save(root, sources, split_hash="synthetic-split")
    opened = EvaluationPanel.open(root, sources, device="cpu")
    assert opened.preserve_window_queries
    pd.testing.assert_frame_equal(opened.anchors, full.anchors)
    np.testing.assert_array_equal(opened.weights.composite, full.weights.composite)
    report_path = root / "panel.json"
    report = json.loads(report_path.read_text())
    report["preserve_window_queries"] = False
    report_path.write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        EvaluationPanel.open(root, sources, device="cpu")
    report["preserve_window_queries"] = "true"
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="must be a boolean"):
        EvaluationPanel.open(root, sources, device="cpu")

    # Legacy manifests without the new field retain observation/timestep dedup.
    legacy = tmp_path / "legacy-panel"
    default.save(legacy, sources, split_hash="synthetic-split")
    legacy_path = legacy / "panel.json"
    report = json.loads(legacy_path.read_text())
    report.pop("preserve_window_queries")
    legacy_path.write_text(json.dumps(report))
    reopened = EvaluationPanel.open(legacy, sources, device="cpu")
    assert not reopened.preserve_window_queries
    pd.testing.assert_frame_equal(reopened.anchors, default.anchors)


def test_sequence_support_and_balanced_draw_budget_are_explicit(tmp_path: Path) -> None:
    bank, config = make_bank(113), SequenceConfig()
    bank.raw[0, :, 12:] = torch.nan
    options, counts = sequence_options(bank, config, chunk_windows=1)
    assert counts.tolist() == [0, 5]
    assert options[1].tolist() == [16, 17, 18, 19, 20]
    assert options[0].tolist() == [113] * 5
    torch.testing.assert_close(sequence_options(bank, config, chunk_windows=2)[0], options)
    base = object.__new__(MixedPresentation)
    base.config = ResidencyConfig(window_steps=113)
    base.targets, base.bank, base.residency_index = bank.targets, bank, 0
    base.sampling = SamplingConfig(examples_per_epoch=49)
    base.policy, base.output = SelectionPolicy(), tmp_path
    base.pools = {leaf.leaf_id: torch.arange(2) for leaf in base.policy.leaves()}
    presentation = SequencePresentation(base, config, batch_size=2)
    batches = list(presentation.batches(1))
    assert [len(batch.targets) for batch in batches] == [2, 1]
    assert all(batch.indices.observation_rows.eq(1).all() for batch in batches)
    budget = json.loads((tmp_path / "sequence-budgets.jsonl").read_text())
    assert budget["requested_target_anchors"] == 49
    assert budget["target_anchor_presentations"] == 72 and budget["sequences"] == 3
    assert budget["unique_observations"] == 1
    support = json.loads((tmp_path / "sequence-residencies.jsonl").read_text())
    assert support["windows_without_sequence_labels"] == 1
    with pytest.raises(ValueError, match="fit within"):
        sequence_options(make_bank(33), config)


def test_free_run_assessment_matches_frozen_moments_and_separate_last_five_weights() -> None:
    bank, config = make_bank(41), SequenceConfig(steps=6)
    bank.raw[0, 17, 12] = torch.nan
    panel = make_panel(bank, config)
    evaluation = SequenceEvaluation(panel, config)
    model, _ = make_model(bank)
    model.eval()
    result = evaluation.assess(model, 1)
    batched = evaluation.assess(model, 2)
    assert result["normalized_mse"] == pytest.approx(batched["normalized_mse"])
    assert result["valid_anchors"] == {"energy": 11, "temperature": 12}
    assert set(result["horizons"]) == {"hours_1_4", "hours_5_6"}
    batch = sequence_batch(bank, torch.arange(2), torch.tensor([20, 20]), config)
    prediction = model.rollout(batch.features).values.detach().numpy()
    for label, hour_slice, weights in (
        ("all", slice(None), panel.weights.composite),
        ("last", slice(1, None), evaluation.last_weights.composite),
    ):
        for target, name in enumerate(("energy", "temperature")):
            valid = batch.target_valid[:, hour_slice, target].numpy().reshape(-1)
            truth = np.where(valid, batch.targets[:, hour_slice, target].numpy().reshape(-1), 0)
            error = np.where(valid, prediction[:, hour_slice, target].reshape(-1) - truth, 0)
            w = weights[:, target]
            values = [
                w @ valid,
                w @ truth,
                w @ truth**2,
                w @ abs(truth),
                w @ error,
                w @ abs(error),
                w @ error**2,
            ]
            expected = metric_record(values, float(model.outputs.scale[target]))
            actual = (
                result["metrics"]["climate_case_composite"][name]
                if label == "all"
                else result["matched_last5"]["metrics"]["climate_case_composite"][name]
            )
            for metric in ("mse", "mae", "bias", "standardized_mse"):
                assert actual[metric] == pytest.approx(expected[metric])
    panel.anchors.loc[0, "valid_energy"] = True
    with pytest.raises(ValueError, match="support differs"):
        evaluation.assess(model, 2)


def test_last_five_subset_changes_only_its_weighted_and_unweighted_diagnostics() -> None:
    bank, config = make_bank(113), SequenceConfig()
    panel = make_panel(bank, config)
    model, _ = make_model(bank)
    evaluation = SequenceEvaluation(panel, config)
    before = evaluation.assess(model, 2)
    keep = np.ones(10, dtype=bool)
    keep[0] = False
    evaluation.set_last_keep(keep)
    after = evaluation.assess(model, 2)
    assert after["normalized_mse"] == before["normalized_mse"]
    assert after["metrics"] == before["metrics"]
    assert after["horizons"] == before["horizons"]
    for array in (
        evaluation.last_weights.composite,
        evaluation.last_weights.unseen,
        evaluation.last_weights.building,
    ):
        assert (array[~keep] == 0).all()
    rows = evaluation.rows[:, -5:].reshape(-1)[keep]
    expected_weights = panel_weights(bank.observations, panel.anchors.iloc[rows], bank.targets)
    batch = sequence_batch(bank, torch.arange(2), torch.tensor([20, 20]), config)
    prediction = model.rollout(batch.features).values.detach().numpy().astype(np.float64)
    truth = batch.targets.numpy().astype(np.float64)
    for column, name in enumerate(("energy", "temperature")):
        actual = after["matched_last5"]["metrics"]
        previous = before["matched_last5"]["metrics"]
        assert actual["unweighted"][name]["weight"] == previous["unweighted"][name]["weight"] - 1
        y = truth[:, -5:, column].reshape(-1)[keep]
        error = prediction[:, -5:, column].reshape(-1)[keep] - y
        weights = expected_weights.composite[:, column]
        moments = [
            weights.sum(),
            weights @ y,
            weights @ y**2,
            weights @ abs(y),
            weights @ error,
            weights @ abs(error),
            weights @ error**2,
        ]
        expected = metric_record(moments, float(model.outputs.scale[column]))
        for metric in ("mse", "mae", "bias", "standardized_mse", "weight", "wape", "r2"):
            assert actual["climate_case_composite"][name][metric] == pytest.approx(expected[metric])


def test_full_bptt_loop_counts_hourly_targets_and_selects_only_on_assessment(
    tmp_path: Path,
) -> None:
    bank, config = make_bank(33), SequenceConfig(steps=3)
    model, spec = make_model(bank)
    batch = sequence_batch(bank, torch.arange(2), torch.tensor([20, 20]), config)
    batch.targets[0, 1, 0] = torch.nan
    batch.target_valid[0, 1, 0] = False
    expected_loss = standardized_mse(
        model.rollout(batch.features).values.reshape(-1, 2),
        batch.targets.reshape(-1, 2),
        batch.target_valid.reshape(-1, 2),
        model.outputs.scale,
    ).item()

    class Presentation:
        def batches(self, epoch: int):
            yield batch

    calls = []

    def assess(predictor: AutoregressivePredictor, batch_size: int) -> dict:
        calls.append(batch_size)
        return {
            "normalized_mse": float(
                (predictor.rollout(batch.features).values[:, -1] - batch.targets[:, -1])
                .square()
                .mean()
                .detach()
            )
        }

    result = fit_autoregressive(
        model,
        spec,
        Presentation(),
        TrainingConfig(epochs=3, evaluate_every=3, checkpoint_every=2, validation_batch_size=2),
        tmp_path,
        assessment=assess,
    )
    history = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert history[0]["train_normalized_mse"] == pytest.approx(expected_loss)
    assert history[1]["selection_score"] is None and len(calls) == 2
    checkpoint = torch.load(tmp_path / "checkpoint-0002.pt", weights_only=True)
    assert checkpoint["cumulative_optimizer_steps"] == 2
    assert checkpoint["cumulative_sequences"] == 4
    assert checkpoint["cumulative_presentations"] == 12
    assert result.selected_epoch in (1, 3)
    assert isinstance(result.predictor, AutoregressivePredictor)
    gradient = dict(model.recurrence.named_parameters())["weight_hh"].grad
    assert gradient is not None and gradient.abs().sum() > 0


def test_terminal_sequence_fit_keeps_final_weights_when_validation_worsens(tmp_path: Path) -> None:
    from building_timeseries_modeling.training.autoregressive import fit_sequences

    bank = make_bank(33)
    _, recurrent = make_model(bank)
    spec = recurrent.model_copy(update={"autoregressive": None})
    model = spec.build()
    batch = sequence_batch(bank, torch.arange(2), torch.tensor([20, 20]), SequenceConfig(steps=3))

    class Presentation:
        def batches(self, epoch: int):
            yield batch

    errors = iter((1.0, 2.0))
    result = fit_sequences(
        model,
        spec,
        Presentation(),
        TrainingConfig(epochs=2, evaluate_every=1),
        tmp_path,
        selection="terminal",
        assessment=lambda model, size: {"normalized_mse": next(errors)},
    )
    assert result.selected_epoch == 2 and result.validation_score == 2.0
    assert not (tmp_path / "best-predictor.pt").exists()
    for final, saved in zip(model.parameters(), result.predictor.parameters(), strict=True):
        torch.testing.assert_close(final, saved)
