"""Physical units, power-space gradients, absence, and portable inference."""

import pytest
import torch

from building_timeseries_modeling.features import (
    ExampleIndices,
    ModelInputs,
    PredictionBatch,
    PredictionContext,
    TrainingBatch,
)
from building_timeseries_modeling.ml.artifacts import PredictorSpec, load_predictor, save_predictor
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.prediction import seven_targets, standardized_mse
from building_timeseries_modeling.ml.thermal import BTUH_TO_KW, CapacitySigmoid
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.training.loop import evaluate
from building_timeseries_modeling.training.loss import training_mse


def test_capacity_units_backup_absence_and_power_gradient() -> None:
    layout = StaticLayout.build()
    head = CapacitySigmoid(layout.numeric_names, ("delivered_heating", "delivered_cooling"))
    static = torch.zeros(3, layout.numeric_width)
    for name, values in (
        ("capacity.heating..btu_per_hr", [10000, 20000, float("nan")]),
        ("capacity.heat_pump_backup..btu_per_hr", [5000, 10000, 0]),
        ("capacity.cooling..btu_per_hr", [12000, 24000, float("nan")]),
    ):
        static[:, layout.numeric_names.index(name)] = torch.tensor(values)
        if "backup" not in name:
            static[2, layout.numeric_names.index(name + "__not_applicable")] = 1
    expected = torch.tensor([[15000, 12000], [30000, 24000], [0, 0]]) * BTUH_TO_KW
    logits = torch.zeros(3, 2, requires_grad=True)
    prediction = head(logits, static)
    torch.testing.assert_close(prediction, expected / 2)
    loss = standardized_mse(
        prediction,
        torch.zeros_like(prediction),
        torch.ones_like(prediction, dtype=torch.bool),
        torch.ones(2),
    )
    loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad[1], 4 * logits.grad[0])
    torch.testing.assert_close(logits.grad[2], torch.zeros(2))
    static[2, layout.numeric_names.index("capacity.cooling..btu_per_hr__not_applicable")] = 0
    with pytest.raises(ValueError, match="known, finite"):
        head(logits, static)
    static[2, layout.numeric_names.index("capacity.cooling..btu_per_hr")] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        head(logits, static)


def test_capacity_predictor_roundtrip_and_unaffected_outputs(tmp_path) -> None:
    layout = StaticLayout.build()
    spec = PredictorSpec(
        architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(16,))),
        targets=seven_targets(),
        layout=layout,
        dynamic_names=("weather",),
        history_steps=4,
        capacity_sigmoid=("delivered_heating", "delivered_cooling"),
    )
    predictor = spec.build().eval()
    for parameter in predictor.parameters():
        torch.nn.init.zeros_(parameter)
    predictor.outputs.mean.fill_(7)
    predictor.outputs.scale.fill_(9)
    static = torch.zeros(2, layout.numeric_width)
    static[:, layout.numeric_names.index("capacity.heating..btu_per_hr")] = 10000
    static[:, layout.numeric_names.index("capacity.cooling..btu_per_hr")] = 20000
    batch = PredictionBatch(
        ModelInputs(
            static,
            torch.zeros(2, len(layout.category_specs), dtype=torch.long),
            torch.zeros(2, 4, 1),
        ),
        PredictionContext(torch.full((2, 4, 4), 1000.0)),
    )
    prediction = predictor(batch)
    torch.testing.assert_close(
        prediction[:, 1:3], torch.tensor([[5000, 10000]]).float().repeat(2, 1) * BTUH_TO_KW
    )
    torch.testing.assert_close(prediction[:, [0, 4, 5, 6]], torch.ones(2, 4))
    torch.testing.assert_close(prediction[:, 3], torch.full((2,), 7.0))
    prediction.sum().backward()
    save_predictor(tmp_path / "predictor.pt", predictor, spec)
    restored, restored_spec = load_predictor(tmp_path / "predictor.pt")
    assert restored_spec == spec
    torch.testing.assert_close(restored(batch), prediction)
    legacy_spec = spec.model_copy(update={"capacity_sigmoid": ()})
    legacy = legacy_spec.build().eval()
    legacy.load_state_dict(predictor.state_dict(), strict=True)
    torch.testing.assert_close(legacy(batch)[:, 1:3], torch.full((2, 2), 7.0))


def test_fraction_loss_equalizes_capacity_gradients_and_preserves_power_assessment() -> None:
    layout = StaticLayout.build()
    predictor = (
        PredictorSpec(
            architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(16,))),
            targets=seven_targets(),
            layout=layout,
            dynamic_names=("weather",),
            history_steps=4,
            capacity_sigmoid=("delivered_heating", "delivered_cooling"),
        )
        .build()
        .eval()
    )
    predictor.outputs.scale.fill_(9)
    static = torch.zeros(4, layout.numeric_width)
    for mode in ("heating", "cooling"):
        static[:, layout.numeric_names.index(f"capacity.{mode}..btu_per_hr")] = torch.tensor(
            [10000, 20000, 0, 10000]
        )
    features = PredictionBatch(
        ModelInputs(
            static,
            torch.zeros(4, len(layout.category_specs), dtype=torch.long),
            torch.zeros(4, 4, 1),
        ),
        PredictionContext(torch.zeros(4, 4, 4)),
    )
    assert predictor.capacity_sigmoid is not None
    capacities = predictor.capacity_sigmoid.capacities(static)
    logits = torch.zeros(4, 2, requires_grad=True)
    thermal = logits.sigmoid() * capacities
    prediction = torch.cat((torch.zeros(4, 1), thermal, torch.zeros(4, 4)), dim=1)
    truth, valid = torch.zeros(4, 7), torch.ones(4, 7, dtype=torch.bool)
    truth[:, 1:3] = 0.75 * capacities
    truth[2, 1:3] = 5  # Undefined utilization even if a zero-capacity label is nonzero.
    truth[3, 1:3], valid[3, 1:3] = torch.nan, False
    batch = TrainingBatch(features, truth, valid, ExampleIndices(torch.arange(4), torch.zeros(4)))
    original_truth, original_valid, original_scale = (
        truth.clone(),
        valid.clone(),
        predictor.outputs.scale.clone(),
    )
    assessment_before = evaluate(predictor, [batch])
    loss = training_mse(predictor, prediction, batch, "capacity_fraction")
    torch.testing.assert_close(loss, torch.tensor(2 * 0.25**2 / 7))
    fraction_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    torch.testing.assert_close(fraction_grad[0], fraction_grad[1])
    torch.testing.assert_close(fraction_grad[2:], torch.zeros(2, 2))
    power_loss = training_mse(predictor, prediction, batch, "power")
    torch.testing.assert_close(
        power_loss, standardized_mse(prediction, truth, valid, original_scale)
    )
    power_grad = torch.autograd.grad(power_loss, logits)[0]
    torch.testing.assert_close(power_grad[1], 4 * power_grad[0])
    torch.testing.assert_close(truth, original_truth, equal_nan=True)
    assert torch.equal(valid, original_valid)
    assert torch.equal(predictor.outputs.scale, original_scale)
    assert evaluate(predictor, [batch]) == assessment_before
