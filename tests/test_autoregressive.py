"""Causality, physical feedback, differentiable continuation and portable state."""

from pathlib import Path

import pytest
import torch

from building_timeseries_modeling.features import ModelInputs, PredictionBatch, PredictionContext
from building_timeseries_modeling.ml.artifacts import PredictorSpec, load_predictor, save_predictor
from building_timeseries_modeling.ml.autoregressive import (
    AutoregressiveConfig,
    AutoregressivePredictor,
    AutoregressiveState,
)
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.encoding import StaticLayout


def setup(
    *, history_steps: int = 17, steps: int = 5
) -> tuple[AutoregressivePredictor, PredictorSpec, PredictionBatch]:
    torch.manual_seed(23)
    layout = StaticLayout.build()
    spec = PredictorSpec(
        architecture=ArchitectureConfig(
            static_encoder=DenseStackConfig(widths=(12,)),
            dynamic_encoder=DenseStackConfig(widths=(12,)),
            backbone=DenseStackConfig(widths=(16,)),
        ),
        targets=seven_targets(),
        layout=layout,
        dynamic_names=("weather", "gains"),
        history_steps=history_steps,
        capacity_sigmoid=("delivered_heating", "delivered_cooling"),
        autoregressive=AutoregressiveConfig(hidden_width=8),
    )
    predictor = spec.build().eval()
    assert isinstance(predictor, AutoregressivePredictor)
    predictor.outputs.mean.copy_(torch.arange(7, dtype=torch.float32) + 1)
    predictor.outputs.scale.copy_(torch.arange(7, dtype=torch.float32) + 2)
    static = torch.zeros(3, layout.numeric_width)
    static[:, layout.numeric_names.index("capacity.heating..btu_per_hr")] = 20000
    static[:, layout.numeric_names.index("capacity.cooling..btu_per_hr")] = 12000
    return (
        predictor,
        spec,
        PredictionBatch(
            ModelInputs(
                static,
                torch.zeros((3, len(layout.category_specs)), dtype=torch.long),
                torch.randn(3, history_steps + 4 * (steps - 1), 2),
            ),
            PredictionContext(torch.randn(3, history_steps + 4 * (steps - 1), 4) * 1000),
        ),
    )


def crop(batch: PredictionBatch, start: int, stop: int) -> PredictionBatch:
    return PredictionBatch(
        ModelInputs(
            batch.inputs.static,
            batch.inputs.categorical,
            batch.inputs.dynamic[:, start:stop],
        ),
        PredictionContext(batch.context.prescribed_w[:, start:stop]),
    )


def test_initial_behavior_matches_current_only_and_legacy_roundtrip(tmp_path: Path) -> None:
    predictor, spec, batch = setup()
    expected = torch.stack([predictor(crop(batch, i * 4, i * 4 + 17)) for i in range(5)], 1)
    torch.testing.assert_close(predictor.rollout(batch).values, expected)
    # A legacy spec without the new field builds the unchanged feedforward type
    # and accepts the exact old state dictionary without new parameters.
    legacy_payload = spec.model_dump(mode="json", exclude={"autoregressive"})
    legacy_spec = PredictorSpec.model_validate(legacy_payload)
    legacy = legacy_spec.build().eval()
    legacy.load_state_dict(
        {
            key: value
            for key, value in predictor.state_dict().items()
            if not key.startswith(("state_initializer.", "recurrence.", "state_readout."))
        },
        strict=True,
    )
    torch.testing.assert_close(legacy(crop(batch, 0, 17)), expected[:, 0], rtol=0, atol=0)
    save_predictor(tmp_path / "legacy.pt", legacy, legacy_spec)
    loaded_legacy, _ = load_predictor(tmp_path / "legacy.pt")
    torch.testing.assert_close(loaded_legacy(crop(batch, 0, 17)), expected[:, 0], rtol=0, atol=0)
    # Nonzero feedback parameters must also survive the portable artifact.
    torch.nn.init.normal_(predictor.state_readout.weight, std=0.1)
    save_predictor(tmp_path / "ar.pt", predictor, spec)
    loaded, loaded_spec = load_predictor(tmp_path / "ar.pt")
    assert isinstance(loaded, AutoregressivePredictor)
    assert loaded_spec == spec
    torch.testing.assert_close(loaded.rollout(batch).values, predictor.rollout(batch).values)


def test_contiguous_chunks_match_and_future_forcing_cannot_change_the_past() -> None:
    predictor, _, batch = setup()
    torch.nn.init.normal_(predictor.state_readout.weight, std=0.1)
    complete = predictor.rollout(batch)
    first = predictor.rollout(crop(batch, 0, 21))
    rest = predictor.rollout(crop(batch, 8, 33), first.state)
    torch.testing.assert_close(torch.cat((first.values, rest.values), 1), complete.values)
    changed = PredictionBatch(
        ModelInputs(batch.inputs.static, batch.inputs.categorical, batch.inputs.dynamic.clone()),
        PredictionContext(batch.context.prescribed_w.clone()),
    )
    changed.inputs.dynamic[:, 21:] += 100
    changed.context.prescribed_w[:, 21:] += 10000
    after = predictor.rollout(changed).values
    torch.testing.assert_close(after[:, :2], complete.values[:, :2], rtol=0, atol=0)
    assert not torch.allclose(after[:, 2:], complete.values[:, 2:])


def test_physical_prediction_feedback_keeps_gradients_through_all_steps() -> None:
    predictor, _, batch = setup()
    torch.nn.init.normal_(predictor.state_readout.weight, std=0.1)
    first = predictor.rollout(crop(batch, 0, 17))
    first.state.previous.retain_grad()
    rest = predictor.rollout(crop(batch, 4, 33), first.state)
    rest.values[:, -1].sum().backward()
    gradient = first.state.previous.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert predictor.state_initializer[0].weight.grad is not None
    # Previous physical predictions, including prescribed power, affect the next
    # hour. This is not a residual corrector requiring baseline truth or errors.
    changed = AutoregressiveState(first.state.hidden, first.state.previous + 2)
    other = predictor.rollout(crop(batch, 4, 33), changed)
    assert not torch.allclose(other.values, rest.values)
    detached = first.state.detached()
    assert not detached.hidden.requires_grad and not detached.previous.requires_grad


def test_sequence_contract_rejects_partial_hours_and_invalid_state() -> None:
    predictor, _, batch = setup()
    with pytest.raises(ValueError, match="Sequence length"):
        predictor.rollout(crop(batch, 0, 32))
    with pytest.raises(ValueError, match="Hidden state"):
        predictor.rollout(batch, AutoregressiveState(torch.zeros(3, 7), torch.zeros(3, 7)))


def test_24_hour_history_rollout_is_causal_and_keeps_full_bptt() -> None:
    predictor, _, batch = setup(history_steps=97, steps=24)
    assert batch.inputs.dynamic.shape == (3, 189, 2)
    current_only = torch.stack(
        [predictor(crop(batch, first, first + 97)) for first in range(0, 93, 4)], 1
    )
    torch.testing.assert_close(predictor.rollout(batch).values, current_only)
    torch.nn.init.normal_(predictor.state_readout.weight, std=0.1)
    complete = predictor.rollout(batch)
    torch.testing.assert_close(complete.values[:, 0], current_only[:, 0])
    first = predictor.rollout(crop(batch, 0, 97))
    first.state.previous.retain_grad()
    first.state.hidden.retain_grad()
    rest = predictor.rollout(crop(batch, 4, 189), first.state)
    torch.testing.assert_close(torch.cat((first.values, rest.values), 1), complete.values)

    changed = PredictionBatch(
        ModelInputs(batch.inputs.static, batch.inputs.categorical, batch.inputs.dynamic.clone()),
        PredictionContext(batch.context.prescribed_w.clone()),
    )
    # Hour four ends at quarter 108; later forcing cannot affect its prediction.
    changed.inputs.dynamic[:, 109:] += 100
    changed.context.prescribed_w[:, 109:] += 10000
    after = predictor.rollout(changed).values
    torch.testing.assert_close(after[:, :4], complete.values[:, :4], rtol=0, atol=0)
    assert not torch.allclose(after[:, 4:], complete.values[:, 4:])

    rest.values[:, -1].square().mean().backward()
    for value in (first.state.previous, first.state.hidden):
        assert value.grad is not None
        assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0
    for parameter in predictor.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    gradient = next(predictor.state_initializer.parameters()).grad
    assert gradient is not None and gradient.abs().sum() > 0
