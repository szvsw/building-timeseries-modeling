"""Consequential split, transform, residual reconstruction, and artifact contracts."""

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
from building_timeseries_modeling.ml.artifacts import PredictorSpec, load_predictor, save_predictor
from building_timeseries_modeling.ml.config import ArchitectureConfig, DenseStackConfig
from building_timeseries_modeling.ml.model import DenseBlock, TwoLinearBlock
from building_timeseries_modeling.ml.prediction import (
    OutputSpec,
    OutputTransform,
    TargetSpec,
    predict_sliding,
    standardized_mse,
)
from building_timeseries_modeling.ml.selection import FeatureSelection
from building_timeseries_modeling.ml.transforms import fit_transforms
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.splits import SplitSpec, WeatherHoldoutSpec, make_splits
from building_timeseries_modeling.training.loop import selection_score
from building_timeseries_modeling.training.residency import (
    GROUPS,
    EvaluationConfig,
    PumaUpgradeAssignment,
    RotatingPresentation,
    WindowBank,
    evaluation_states,
)


def test_neural_ablation_preserves_context_and_survives_save(tmp_path) -> None:
    layout = StaticLayout.build()
    selection = FeatureSelection(
        exclude_static=(layout.numeric_names[0],),
        exclude_categorical=(layout.category_specs[0].name,),
        exclude_dynamic=("omit",),
    )
    spec = PredictorSpec(
        architecture=ArchitectureConfig(backbone=DenseStackConfig(widths=(16,))),
        targets=TargetSpec(
            outputs=(
                OutputSpec(
                    name="electricity", source_column="e", unit="kW", prescribed="electricity"
                ),
            )
        ),
        layout=layout,
        dynamic_names=("keep", "omit"),
        history_steps=4,
        feature_selection=selection,
    )
    predictor = spec.build().eval()
    features = PredictionBatch(
        ModelInputs(
            torch.randn(2, layout.numeric_width),
            torch.zeros((2, len(layout.category_specs)), dtype=torch.long),
            torch.randn(2, 4, 2),
        ),
        PredictionContext(torch.zeros(2, 4, 4)),
    )
    expected = predictor(features).detach()
    for block in range(3):
        features.inputs.static[:, block * len(layout.numeric_columns)] = 1234
    features.inputs.categorical[:, 0] = 123456  # Must never reach the embedding.
    features.inputs.dynamic[:, :, 1] = 1234
    torch.testing.assert_close(predictor(features), expected, rtol=0, atol=0)
    features.context.prescribed_w[:, :, 0] = 1000
    torch.testing.assert_close(predictor(features), expected + 1)
    save_predictor(tmp_path / "ablated.pt", predictor, spec)
    restored, restored_spec = load_predictor(tmp_path / "ablated.pt")
    assert restored_spec.feature_selection == selection
    torch.testing.assert_close(restored(features), predictor(features), rtol=0, atol=0)
    invalid = spec.model_copy(
        update={"feature_selection": FeatureSelection(exclude_dynamic=("typo",))}
    )
    with pytest.raises(ValueError, match="Unknown"):
        invalid.build()


def test_dense_evaluation_deduplicates_physical_anchors_without_changing_weights() -> None:
    presentation = object.__new__(RotatingPresentation)
    presentation.device, presentation.output = "cpu", None
    presentation.evaluation = EvaluationConfig(window_steps=21, upgrade_copies=2)
    presentation.assignment = PumaUpgradeAssignment(groups={"first": (1,), "second": (2,)})
    presentation.evaluation_endpoints = torch.tensor([16, 20])
    presentation.rows = pd.DataFrame(
        {
            "role": ["validation_seen_weather"] * 3,
            "upgrade": [0, 1, 2],
        }
    )
    presentation.validation = WindowBank(
        torch.zeros(4, 21, 1),
        torch.tensor([100, 104, 100, 100]),
        torch.tensor([0, 0, 1, 2]),
        torch.tensor([33, 33, 34, 35]),
        torch.zeros(4, 21, 6),
        count=4,
    )
    presentation._prepare_evaluation_panels()
    assert sum(map(len, presentation.panels.values())) == 7
    base = "validation_seen_weather/baseline/0"
    assert presentation.panels[base].tolist() == [0, 1, 3]
    assert presentation.panel_weights[base] == 0.5
    assert sum(presentation.panel_weights.values()) == 1


def test_train_validation_only_and_distinct_fixed_upgrade_contexts() -> None:
    rows = pd.DataFrame(
        {
            "building_id": range(60),
            "weather_site_id": ["hold"] * 12 + ["seen"] * 48,
            "weather_content_id": ["hold"] * 12 + ["seen"] * 48,
            "state": ["MA"] * 60,
            "puma": [f"p{i // 2}" for i in range(60)],
            "upgrade": [0] * 60,
        }
    )
    split = make_splits(
        rows,
        SplitSpec(
            test_fraction=0,
            weather_holdout=WeatherHoldoutSpec(
                validation_groups=("hold",),
            ),
        ),
    )
    assigned = split.apply(rows)
    assert not assigned.role.str.startswith("test").any()
    assert (
        not set(assigned.loc[assigned.role.eq("train"), "weather_content_id"])
        & split.reserved_weather
    )
    states = evaluation_states(assigned.loc[assigned.role.ne("train")], 10, 2, GROUPS)
    assert states.groupby("building_id").upgrade.nunique().eq(3).all()
    assert states.loc[states.upgrade.eq(0)].building_id.nunique() == assigned.role.ne("train").sum()
    families = {upgrade: family for family, choices in GROUPS.items() for upgrade in choices}
    assert (
        states.loc[states.upgrade.ne(0)]
        .assign(family=lambda x: x.upgrade.map(families))
        .groupby("building_id")
        .family.nunique()
        .eq(2)
        .all()
    )
    pd.testing.assert_frame_equal(
        states,
        evaluation_states(
            assigned.loc[assigned.role.ne("train")],
            10,
            2,
            GROUPS,
        ),
    )


def test_selection_weights_weather_baseline_and_upgrade_families() -> None:
    results, weights = {}, {}
    for role, baseline, upgrade in (("seen", 2.0, 6.0), ("unseen", 10.0, 14.0)):
        key = f"validation_{role}_weather/baseline/0"
        results[key], weights[key] = {"normalized_mse": baseline}, 0.5
        for family, choices in GROUPS.items():
            for choice in choices:
                key = f"validation_{role}_weather/{family}/{choice}"
                results[key] = {"normalized_mse": upgrade}
                weights[key] = 0.5 / len(GROUPS) / len(choices)
    assert selection_score(results, weights) == pytest.approx(8.0)
    # A family with more applicable IDs cannot dilute the baseline or another family.
    key = "validation_seen_weather/envelope/11"
    results[key] = {"normalized_mse": 114.0}
    assert selection_score(results, weights) == pytest.approx(8.5)
    results[key] = {"normalized_mse": None}
    with pytest.raises(ValueError, match="Empty"):
        selection_score(results, weights)


def test_building_roles_and_content_alias_weather_exclusion() -> None:
    observations = pd.DataFrame(
        {
            "building_id": [1, 1, 2, 2, 3, 4],
            "weather_site_id": ["hold", "hold", "fit", "fit", "fit", "test"],
            "weather_content_id": ["historical", "future", "future", "other", "other", "test"],
        }
    )
    plan = make_splits(
        observations,
        SplitSpec(
            validation_fraction=0,
            test_fraction=0,
            excluded_building_ids=(3,),
            weather_holdout=WeatherHoldoutSpec(validation_groups=("hold",), test_groups=("test",)),
        ),
    )
    assigned = plan.apply(observations)
    assert assigned.loc[assigned.building_id.eq(1), "role"].eq("validation_unseen_weather").all()
    assert assigned.eligible.tolist() == [True, True, False, True, False, True]
    assert assigned.loc[2, "exclusion_reason"] == "reserved_weather"
    assert assigned.loc[2, "role"] == "train"


def test_channel_pooling_flags_missing_targets_and_infinity_rejection() -> None:
    dynamic = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    inputs = ModelInputs(
        torch.tensor([[2.0, 0.0, 1.0], [4.0, 1.0, 0.0]]),
        torch.zeros((2, 1), dtype=torch.long),
        dynamic,
    )
    features = PredictionBatch(inputs, PredictionContext(torch.zeros(2, 2, 4)))
    targets = torch.tensor([[1.0, float("nan")], [3.0, 5.0]])
    batch = TrainingBatch(
        features,
        targets,
        torch.isfinite(targets),
        ExampleIndices(torch.tensor([1, 2]), torch.tensor([4, 5])),
    )
    fitted = fit_transforms([batch], continuous_static=1)
    torch.testing.assert_close(fitted.inputs.dynamic_mean, torch.tensor([4.0, 5.0]))
    assert fitted.inputs.dynamic_scale.shape == (2,)
    transformed = fitted.inputs(inputs)
    torch.testing.assert_close(transformed.static[:, 1:], inputs.static[:, 1:])
    torch.testing.assert_close(fitted.target_mean, torch.tensor([2.0, 5.0]))
    dynamic[0, 0, 0] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        fit_transforms([batch], continuous_static=1)


def test_residual_mapping_aggregation_and_missing_target_gradients() -> None:
    spec = TargetSpec(
        outputs=(
            OutputSpec(
                name="gas",
                source_column="gas",
                unit="kW",
                source_factor=4,
                prescribed="natural_gas",
            ),
            OutputSpec(name="temperature", source_column="temperature", unit="degC"),
        )
    )
    labels = torch.ones(2, 5, 2)
    labels[0, -2, 0] = torch.nan
    mean, valid = spec.aggregate(labels)
    assert not valid[0, 0] and mean[1, 0] == 4
    decoder = OutputTransform(spec, torch.tensor([100.0, 20.0]), torch.tensor([2.0, 3.0]))
    prescribed = torch.zeros(2, 5, 4)
    prescribed[:, :, 1] = 500
    outputs = decoder(torch.zeros(2, 2), PredictionContext(prescribed))
    torch.testing.assert_close(outputs, torch.tensor([[0.5, 20.0], [0.5, 20.0]]))
    prediction = torch.zeros(2, 2, requires_grad=True)
    standardized_mse(prediction, mean, valid, torch.ones(2)).backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all() and prediction.grad[0, 0] == 0


@pytest.mark.parametrize("stride", [1, 2, 4, 10])
@pytest.mark.parametrize("block", ["single_linear", "two_linear"])
def test_portable_predictor_and_sliding_identity(tmp_path, stride: int, block) -> None:
    layout = StaticLayout.build()
    spec = PredictorSpec(
        architecture=ArchitectureConfig(
            backbone=DenseStackConfig(widths=(16, 16), block=block, residual="projected")
        ),
        targets=TargetSpec(
            mean_steps=2,
            outputs=(
                OutputSpec(
                    name="electricity", source_column="e", unit="kW", prescribed="electricity"
                ),
            ),
        ),
        layout=layout,
        dynamic_names=("a", "b"),
        history_steps=3,
    )
    predictor = spec.build().eval()
    batch = PredictionBatch(
        ModelInputs(
            torch.zeros(2, layout.numeric_width),
            torch.zeros(2, len(layout.category_specs), dtype=torch.long),
            torch.randn(2, 6, 2),
        ),
        PredictionContext(torch.rand(2, 6, 4)),
    )
    save_predictor(tmp_path / "predictor.pt", predictor, spec)
    loaded, restored_spec = load_predictor(tmp_path / "predictor.pt")
    assert spec == restored_spec
    previous = torch.load(tmp_path / "predictor.pt", weights_only=True)
    previous["spec"]["feature_contract"] = "resstock_physical_v1"
    torch.save(previous, tmp_path / "previous-contract.pt")
    with pytest.raises(ValueError, match="feature_contract"):
        load_predictor(tmp_path / "previous-contract.pt")
    outputs = list(
        predict_sliding(
            loaded,
            batch,
            observation_rows=torch.tensor([8, 9]),
            end_timesteps=torch.tensor([100, 900]),
            batch_size=3,
            stride=stride,
        )
    )
    values = torch.cat([x.values for x in outputs])
    assert torch.cat([x.indices.timesteps for x in outputs]).tolist() == (
        list(range(97, 101, stride)) + list(range(897, 901, stride))
    )
    per_window = len(range(2, 6, stride))
    assert torch.cat([x.indices.observation_rows for x in outputs]).tolist() == (
        [8] * per_window + [9] * per_window
    )
    with torch.inference_mode():
        for window in range(2):
            for offset, end in enumerate(range(2, 6, stride)):
                crop = PredictionBatch(
                    ModelInputs(
                        batch.inputs.static[window : window + 1],
                        batch.inputs.categorical[window : window + 1],
                        batch.inputs.dynamic[window : window + 1, end - 2 : end + 1],
                    ),
                    PredictionContext(
                        batch.context.prescribed_w[window : window + 1, end - 2 : end + 1]
                    ),
                )
                torch.testing.assert_close(
                    predictor(crop)[0], values[window * per_window + offset], atol=1e-6, rtol=1e-5
                )


@pytest.mark.parametrize("block_type", [DenseBlock, TwoLinearBlock])
@pytest.mark.parametrize("outgoing", [5, 3])
def test_residual_skip_preserves_signal_and_gradient(block_type, outgoing: int) -> None:
    block = block_type(5, outgoing, DenseStackConfig(residual="projected"))
    # With no learned correction, the complete block must retain its shortcut.
    with torch.no_grad():
        for parameter in block.body.parameters():
            parameter.zero_()
    values = torch.randn(4, 5, requires_grad=True)
    if outgoing == 5:
        expected = values
    else:
        assert isinstance(block.skip, torch.nn.Linear)
        expected = torch.nn.functional.linear(values, block.skip.weight)
    result = block(values)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    result.sum().backward()
    assert values.grad is not None and values.grad.abs().sum() > 0
    if isinstance(block.skip, torch.nn.Linear):
        assert block.skip.weight.grad is not None
        torch.testing.assert_close(
            block.skip.weight.grad, values.detach().sum(0).expand(outgoing, -1)
        )
