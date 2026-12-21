"""Portable inference state, intentionally separate from optimizer/run records."""

from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from ..resstock.encoding import StaticLayout
from .autoregressive import AutoregressiveConfig, AutoregressivePredictor
from .config import ArchitectureConfig
from .model import TimeseriesMLP
from .prediction import OutputTransform, Predictor, TargetSpec
from .selection import FeatureSelection
from .static_view import StaticView, StaticViewSpec
from .thermal import CapacitySigmoid, ThermalOutput
from .transforms import InputTransform


class PredictorSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal[1] = 1
    architecture: ArchitectureConfig
    targets: TargetSpec
    layout: StaticLayout
    dynamic_names: tuple[str, ...]
    history_steps: int = Field(gt=0)
    timestep_minutes: Literal[15] = 15
    calendar: Literal["2018_local_standard"] = "2018_local_standard"
    feature_contract: Literal["resstock_physical_v2"] = "resstock_physical_v2"
    feature_selection: FeatureSelection = FeatureSelection()
    capacity_sigmoid: tuple[ThermalOutput, ...] = ()
    static_view: StaticViewSpec | None = None
    autoregressive: AutoregressiveConfig | None = None

    def build(self) -> Predictor:
        view = StaticView(self.static_view, self.layout) if self.static_view else None
        static_width = (
            self.static_view.numeric_width if self.static_view else self.layout.numeric_width
        )
        dynamic_width = len(self.dynamic_names)
        selection = self.feature_selection
        numeric_names = (
            self.static_view.numeric_names
            if self.static_view
            else self.layout.numeric_names[: len(self.layout.numeric_columns)]
        )
        category_specs = (
            self.static_view.category_specs if self.static_view else self.layout.category_specs
        )
        numeric = selection.indices(numeric_names, selection.exclude_static)
        # A numeric field and its N/A/unknown flags are removed together.
        static_indices = [i + block * len(numeric_names) for block in range(3) for i in numeric]
        categorical = selection.indices(
            tuple(x.name for x in category_specs), selection.exclude_categorical
        )
        dynamic = selection.indices(self.dynamic_names, selection.exclude_dynamic)
        network = TimeseriesMLP(
            self.architecture,
            static_width=static_width,
            dynamic_channels=dynamic_width,
            history_steps=self.history_steps,
            category_sizes=[x.size for x in category_specs],
            outputs=len(self.targets.outputs),
            static_indices=static_indices,
            categorical_indices=categorical,
            dynamic_indices=dynamic,
        )
        inputs = InputTransform(
            torch.zeros(static_width),
            torch.ones(static_width),
            torch.zeros(dynamic_width),
            torch.ones(dynamic_width),
            static_view=view,
        )
        outputs = OutputTransform(
            self.targets,
            torch.zeros(len(self.targets.outputs)),
            torch.ones(len(self.targets.outputs)),
        )
        capacity = (
            CapacitySigmoid(self.layout.numeric_names, self.capacity_sigmoid)
            if self.capacity_sigmoid
            else None
        )
        if self.autoregressive is not None:
            return AutoregressivePredictor(network, inputs, outputs, capacity, self.autoregressive)
        return Predictor(network, inputs, outputs, capacity)


def save_predictor(path: Path, predictor: Predictor, spec: PredictorSpec) -> None:
    """Save JSON-compatible specification and tensors; no training-data paths."""
    torch.save(
        {
            "spec": spec.model_dump(mode="json"),
            "state": {key: value.detach().cpu() for key, value in predictor.state_dict().items()},
        },
        path,
    )


def load_predictor(path: Path, *, device: str = "cpu") -> tuple[Predictor, PredictorSpec]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = PredictorSpec.model_validate(payload["spec"])
    predictor = spec.build()
    predictor.load_state_dict(payload["state"], strict=True)
    return predictor.to(device).eval(), spec
