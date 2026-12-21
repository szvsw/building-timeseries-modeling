"""Hidden-only recurrence: state, causality, full gradients, and saved contracts."""

from pathlib import Path

import pytest
import torch
from torch import nn

from building_timeseries_modeling.features import ModelInputs, PredictionBatch, PredictionContext
from building_timeseries_modeling.ml.artifacts import PredictorSpec, load_predictor, save_predictor
from building_timeseries_modeling.ml.autoregressive import (
    AutoregressiveConfig,
    AutoregressivePredictor,
    AutoregressiveState,
    predict_sequence,
)
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.encoding import StaticLayout


def make_model(
    history: int, *, steps: int = 6
) -> tuple[AutoregressivePredictor, PredictorSpec, PredictionBatch]:
    torch.manual_seed(918)
    layout = StaticLayout.build()
    spec = PredictorSpec(
        architecture=ArchitectureConfig(
            embedding_dim=2,
            static_encoder=DenseStackConfig(widths=(8,)),
            dynamic_encoder=DenseStackConfig(widths=(8,)),
            backbone=DenseStackConfig(widths=(12,)),
        ),
        targets=seven_targets(),
        layout=layout,
        dynamic_names=("weather", "gains"),
        history_steps=history,
        capacity_sigmoid=("delivered_heating", "delivered_cooling"),
        autoregressive=AutoregressiveConfig(hidden_width=8, physical_feedback=False),
    )
    model = spec.build().eval()
    assert isinstance(model, AutoregressivePredictor)
    model.outputs.mean.copy_(torch.arange(7, dtype=torch.float32) + 1)
    model.outputs.scale.copy_(torch.arange(7, dtype=torch.float32) + 2)
    static = torch.zeros(2, layout.numeric_width)
    static[:, layout.numeric_names.index("capacity.heating..btu_per_hr")] = 20000
    static[:, layout.numeric_names.index("capacity.cooling..btu_per_hr")] = 12000
    length = history + 4 * (steps - 1)
    return (
        model,
        spec,
        PredictionBatch(
            ModelInputs(
                static,
                torch.zeros(2, len(layout.category_specs), dtype=torch.long),
                torch.randn(2, length, 2),
            ),
            PredictionContext(torch.randn(2, length, 4) * 1000),
        ),
    )


def crop(batch: PredictionBatch, start: int, stop: int) -> PredictionBatch:
    return PredictionBatch(
        ModelInputs(
            batch.inputs.static, batch.inputs.categorical, batch.inputs.dynamic[:, start:stop]
        ),
        PredictionContext(batch.context.prescribed_w[:, start:stop]),
    )


def activate_state(model: AutoregressivePredictor) -> None:
    with torch.no_grad():
        model.state_readout.weight.normal_(std=0.15)
        model.state_readout.bias.fill_(0.05)


@pytest.mark.parametrize("history", [5, 33, 97])
def test_grouped_feedforward_hours_match_individual_anchors_and_gradients(history: int) -> None:
    _, spec, common = make_model(97, steps=24)
    plain = spec.model_copy(update={"history_steps": history, "autoregressive": None}).build()
    expected = torch.stack(
        [plain(crop(common, end + 1 - history, end + 1)) for end in range(96, 189, 4)], dim=1
    )
    grouped = predict_sequence(plain, common, steps=24)
    torch.testing.assert_close(grouped, expected)
    torch.testing.assert_close(predict_sequence(plain, common, steps=5), expected[:, -5:])
    layer = next(plain.network.backbone.parameters())
    (gradient,) = torch.autograd.grad(grouped.sum(), layer)
    (reference,) = torch.autograd.grad(expected.sum(), layer)
    torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("history", [17, 97])
def test_initial_current_branch_and_cold_first_output(history: int) -> None:
    model, _, batch = make_model(history, steps=24)
    assert isinstance(model.recurrence, nn.GRU)
    with torch.inference_mode():
        current = torch.stack(
            [model(crop(batch, start, start + history)) for start in range(0, 96, 4)], 1
        )
        torch.testing.assert_close(model.rollout(batch).values, current)
        activate_state(model)
        stateful = model.rollout(batch).values
        torch.testing.assert_close(stateful[:, 0], current[:, 0])
        assert not torch.allclose(stateful[:, 1:], current[:, 1:])


@pytest.mark.parametrize("history", [17, 97])
def test_chunk_continuation_preserves_values_and_final_state(history: int) -> None:
    model, _, batch = make_model(history)
    activate_state(model)
    with torch.inference_mode():
        whole = model.rollout(batch)
        first = model.rollout(crop(batch, 0, history + 4))
        rest = model.rollout(crop(batch, 8, history + 20), first.state)
        torch.testing.assert_close(torch.cat((first.values, rest.values), 1), whole.values)
        torch.testing.assert_close(rest.state.hidden, whole.state.hidden)
        torch.testing.assert_close(rest.state.previous, whole.values[:, -1])


@pytest.mark.parametrize("history", [17, 97])
def test_previous_physical_values_are_ignored_but_hidden_state_matters(history: int) -> None:
    model, _, batch = make_model(history)
    activate_state(model)
    with torch.inference_mode():
        first = model.rollout(crop(batch, 0, history))
        later = crop(batch, 4, history + 20)
        expected = model.rollout(later, first.state)
        for previous in (
            first.state.previous + 100000,
            torch.full_like(first.state.previous, torch.nan),
        ):
            actual = model.rollout(later, AutoregressiveState(first.state.hidden, previous))
            torch.testing.assert_close(actual.values, expected.values, rtol=0, atol=0)
            torch.testing.assert_close(actual.state.hidden, expected.state.hidden, rtol=0, atol=0)
        changed_hidden = model.rollout(
            later, AutoregressiveState(first.state.hidden + 2, first.state.previous)
        )
        assert not torch.allclose(changed_hidden.values, expected.values)


@pytest.mark.parametrize("history", [17, 97])
def test_future_forcing_is_causal_and_past_prescribed_power_does_not_recur(history: int) -> None:
    model, _, batch = make_model(history)
    activate_state(model)
    changed = PredictionBatch(
        ModelInputs(batch.inputs.static, batch.inputs.categorical, batch.inputs.dynamic.clone()),
        PredictionContext(batch.context.prescribed_w.clone()),
    )
    changed.inputs.dynamic[:, history + 4 :] += 100
    changed.context.prescribed_w[:, history + 4 :] += 10000
    with torch.inference_mode():
        original = model.rollout(batch).values
        future_changed = model.rollout(changed).values
        torch.testing.assert_close(future_changed[:, :2], original[:, :2], rtol=0, atol=0)
        assert not torch.allclose(future_changed[:, 2:], original[:, 2:])
        prescribed = batch.context.prescribed_w.clone()
        prescribed[:, history - 4 : history] += 10000
        first_power_changed = model.rollout(
            PredictionBatch(batch.inputs, PredictionContext(prescribed))
        ).values
        assert not torch.allclose(first_power_changed[:, 0], original[:, 0])
        torch.testing.assert_close(first_power_changed[:, 1:], original[:, 1:], rtol=0, atol=0)


@pytest.mark.parametrize("history", [17, 97])
def test_full_bptt_reaches_initial_hidden_and_exclusive_early_inputs(history: int) -> None:
    model, _, batch = make_model(history)
    activate_state(model)
    batch.inputs.dynamic.requires_grad_()
    first = model.rollout(crop(batch, 0, history))
    first.state.hidden.retain_grad()
    first.state.previous.retain_grad()
    rest = model.rollout(crop(batch, 4, history + 20), first.state)
    rest.values[:, -1, 3].sum().backward()
    hidden_gradient = first.state.hidden.grad
    assert hidden_gradient is not None
    assert torch.isfinite(hidden_gradient).all() and hidden_gradient.abs().sum() > 0
    assert first.state.previous.grad is None
    gradient = batch.inputs.dynamic.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    # No later exogenous history contains positions0..3: this is the h0 path.
    assert gradient[:, :4].abs().sum() > 0
    initializer = model.state_initializer[0]
    assert isinstance(initializer, nn.Linear)
    initial_gradient = initializer.weight.grad
    assert initial_gradient is not None and initial_gradient.abs().sum() > 0
    # Explicit detach removes that path; the default continuation does not.
    batch.inputs.dynamic.grad = None
    later = model.rollout(crop(batch, 4, history + 20), first.state.detached())
    later.values[:, -1, 3].sum().backward()
    assert batch.inputs.dynamic.grad is not None
    torch.testing.assert_close(batch.inputs.dynamic.grad[:, :4], torch.zeros_like(gradient[:, :4]))


@pytest.mark.parametrize("history", [17, 97])
def test_portable_and_checkpoint_roundtrip_preserve_hidden_only_mode(
    history: int, tmp_path: Path
) -> None:
    model, spec, batch = make_model(history)
    activate_state(model)
    save_predictor(tmp_path / "portable.pt", model, spec)
    loaded, saved_spec = load_predictor(tmp_path / "portable.pt")
    assert isinstance(loaded, AutoregressivePredictor)
    assert isinstance(loaded.recurrence, nn.GRU)
    assert saved_spec == spec and not loaded.autoregressive.physical_feedback
    torch.save(
        {
            "epoch": 5,
            "predictor_spec": spec.model_dump(mode="json"),
            "predictor": model.state_dict(),
        },
        tmp_path / "checkpoint-0005.pt",
    )
    payload = torch.load(tmp_path / "checkpoint-0005.pt", weights_only=True, map_location="cpu")
    restored_spec = PredictorSpec.model_validate(payload["predictor_spec"])
    restored = restored_spec.build().eval()
    restored.load_state_dict(payload["predictor"], strict=True)
    assert isinstance(restored, AutoregressivePredictor)
    assert not restored.autoregressive.physical_feedback and restored_spec == spec
    with torch.inference_mode():
        expected = model.rollout(batch).values
        torch.testing.assert_close(loaded.rollout(batch).values, expected, rtol=0, atol=0)
        torch.testing.assert_close(restored.rollout(batch).values, expected, rtol=0, atol=0)


def test_omitted_mode_keeps_legacy_physical_feedback_contract() -> None:
    _, hidden_spec, batch = make_model(17)
    raw = hidden_spec.model_dump(mode="json")
    del raw["autoregressive"]["physical_feedback"]
    legacy_spec = PredictorSpec.model_validate(raw)
    explicit_spec = hidden_spec.model_copy(
        update={"autoregressive": AutoregressiveConfig(hidden_width=8, physical_feedback=True)}
    )
    assert legacy_spec == explicit_spec
    legacy = legacy_spec.build().eval()
    explicit = explicit_spec.build().eval()
    assert isinstance(legacy, AutoregressivePredictor)
    assert isinstance(explicit, AutoregressivePredictor)
    assert isinstance(legacy.recurrence, nn.GRUCell)
    activate_state(legacy)
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(
            legacy.rollout(batch).values, explicit.rollout(batch).values, rtol=0, atol=0
        )
        first = legacy.rollout(crop(batch, 0, 17))
        expected = legacy.rollout(crop(batch, 4, 37), first.state)
        changed = legacy.rollout(
            crop(batch, 4, 37), AutoregressiveState(first.state.hidden, first.state.previous + 2)
        )
        assert not torch.allclose(expected.values, changed.values)
