"""Named target aggregation and a differentiable physical-unit predictor."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn

from ..features import ExampleIndices, ModelInputs, PredictionBatch, PredictionContext
from .model import TimeseriesMLP
from .thermal import CapacitySigmoid
from .transforms import InputTransform

FUELS = ("electricity", "natural_gas", "propane", "fuel_oil")


class OutputSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    source_column: str
    unit: str
    source_factor: float = Field(default=1, gt=0, allow_inf_nan=False)
    prescribed: Literal["electricity", "natural_gas", "propane", "fuel_oil"] | None = None

    @model_validator(mode="after")
    def prescribed_units(self) -> Self:
        if self.prescribed is not None and self.unit != "kW":
            raise ValueError("Prescribed residual outputs use kW (context supplies W)")
        return self


class TargetSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mean_steps: int = Field(default=4, gt=0)
    outputs: tuple[OutputSpec, ...]

    @model_validator(mode="after")
    def unique(self) -> Self:
        if not self.outputs or len({x.name for x in self.outputs}) != len(self.outputs):
            raise ValueError("Provide distinct named outputs")
        return self

    def aggregate(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Source-unit interval labels [B,T,O] -> trailing means in physical units."""
        if values.shape[1] < self.mean_steps:
            raise ValueError("Not enough intervals for target aggregation")
        tail = values[:, -self.mean_steps :]
        valid = torch.isfinite(tail).all(1)
        factors = values.new_tensor([x.source_factor for x in self.outputs])
        mean = tail.mean(1) * factors
        return torch.where(valid, mean, torch.nan), valid


def seven_targets() -> TargetSpec:
    return TargetSpec(
        outputs=(
            OutputSpec(
                name="net_electricity",
                source_column="out.electricity.net.energy_consumption..kwh",
                unit="kW",
                source_factor=4,
                prescribed="electricity",
            ),
            OutputSpec(
                name="delivered_heating",
                source_column="out.load.heating.energy_delivered..kbtu",
                unit="kW",
                source_factor=4 * 0.2930710701722222,
            ),
            OutputSpec(
                name="delivered_cooling",
                source_column="out.load.cooling.energy_delivered..kbtu",
                unit="kW",
                source_factor=4 * 0.2930710701722222,
            ),
            OutputSpec(
                name="indoor_temperature",
                source_column="out.indoor_temperature.conditioned_space..c",
                unit="degC",
            ),
            OutputSpec(
                name="natural_gas",
                source_column="out.natural_gas.total.energy_consumption..kwh",
                unit="kW",
                source_factor=4,
                prescribed="natural_gas",
            ),
            OutputSpec(
                name="propane",
                source_column="out.propane.total.energy_consumption..kwh",
                unit="kW",
                source_factor=4,
                prescribed="propane",
            ),
            OutputSpec(
                name="fuel_oil",
                source_column="out.fuel_oil.total.energy_consumption..kwh",
                unit="kW",
                source_factor=4,
                prescribed="fuel_oil",
            ),
        )
    )


class OutputTransform(nn.Module):
    mean: Tensor
    scale: Tensor
    fuel_mapping: Tensor
    direct: Tensor

    def __init__(self, spec: TargetSpec, mean: Tensor, scale: Tensor):
        super().__init__()
        self.spec = spec
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        mapping = mean.new_zeros((4, len(spec.outputs)))
        for i, output in enumerate(spec.outputs):
            if output.prescribed is not None:
                mapping[FUELS.index(output.prescribed), i] = 0.001
        self.register_buffer("fuel_mapping", mapping)
        self.register_buffer(
            "direct", mean.new_tensor([o.prescribed is None for o in spec.outputs])
        )

    def forward(self, coordinates: Tensor, context: PredictionContext) -> Tensor:
        known = context.prescribed_w[:, -self.spec.mean_steps :].mean(1) @ self.fuel_mapping
        return coordinates * self.scale + self.mean * self.direct + known


class Predictor(nn.Module):
    def __init__(
        self,
        network: TimeseriesMLP,
        inputs: InputTransform,
        outputs: OutputTransform,
        capacity_sigmoid: CapacitySigmoid | None = None,
    ):
        super().__init__()
        if network.history_steps < outputs.spec.mean_steps:
            raise ValueError("Input context must cover the target aggregation")
        self.network, self.inputs, self.outputs = network, inputs, outputs
        self.capacity_sigmoid = capacity_sigmoid
        names = [output.name for output in outputs.spec.outputs]
        self.capacity_indices = (
            [names.index(name) for name in capacity_sigmoid.outputs] if capacity_sigmoid else []
        )
        for index in self.capacity_indices:
            output = outputs.spec.outputs[index]
            if output.unit != "kW" or output.prescribed is not None:
                raise ValueError("Capacity sigmoid requires direct thermal kW outputs")

    def forward(self, batch: PredictionBatch) -> Tensor:
        n = batch.inputs.static.shape[0]
        expected = (n, self.network.history_steps, self.network.dynamic_channels)
        if batch.inputs.dynamic.shape != expected:
            raise ValueError(f"Dynamic inputs must have shape {expected}")
        if batch.context.prescribed_w.shape != (n, self.network.history_steps, 4):
            raise ValueError("Prescribed context must align with the prediction history")
        coordinates = self.network(self.inputs(batch.inputs))
        prediction = self.outputs(coordinates, batch.context)
        if self.capacity_sigmoid is not None:
            prediction[:, self.capacity_indices] = self.capacity_sigmoid(
                coordinates[:, self.capacity_indices], batch.inputs.static
            )
        return prediction


def standardized_mse(prediction: Tensor, truth: Tensor, valid: Tensor, scale: Tensor) -> Tensor:
    errors = ((prediction - torch.where(valid, truth, 0)) / scale).square()
    errors = torch.where(valid, errors, 0)
    counts = valid.sum(0)
    return (errors.sum(0) / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


@dataclass(frozen=True)
class Predictions:
    values: Tensor
    indices: ExampleIndices


def predict_sliding(
    predictor: Predictor,
    windows: PredictionBatch,
    *,
    observation_rows: Tensor,
    end_timesteps: Tensor,
    batch_size: int = 2048,
    stride: int = 1,
) -> Iterator[Predictions]:
    """Predict full histories, advancing ``stride`` input timesteps per anchor.

    Windows are separate sequences: no context bridges a storage gap. Duplicate
    physical anchors in overlapping windows must be deduplicated by the caller
    when assembling a unique continuous output series.
    Output order is window-major. All buffers and the predictor share a device.
    Stride starts at each window's first complete history; it does not snap to
    wall-clock hours. Input histories retain their original timestep spacing.
    """
    inputs = windows.inputs
    n, steps, _ = inputs.dynamic.shape
    history = predictor.network.history_steps
    if steps < history or batch_size < 1:
        raise ValueError("Insufficient history or invalid batch size")
    if stride < 1:
        raise ValueError("Stride must be positive")
    if observation_rows.shape != (n,) or end_timesteps.shape != (n,):
        raise ValueError("Provide one observation and end timestep per window")
    if windows.context.prescribed_w.shape != (n, steps, 4):
        raise ValueError("Prescribed context must align with dynamic windows")
    per_window = (steps - history) // stride + 1
    predictor.eval()
    for start in range(0, n * per_window, batch_size):
        # Do not hold inference_mode across yield: it would affect the caller.
        with torch.inference_mode():
            flat = torch.arange(
                start, min(n * per_window, start + batch_size), device=inputs.dynamic.device
            )
            rows = flat.div(per_window, rounding_mode="floor")
            ends = flat.remainder(per_window) * stride + history - 1
            positions = ends[:, None] - torch.arange(history - 1, -1, -1, device=ends.device)
            batch = PredictionBatch(
                ModelInputs(
                    inputs.static[rows],
                    inputs.categorical[rows],
                    inputs.dynamic[rows[:, None], positions],
                ),
                PredictionContext(windows.context.prescribed_w[rows[:, None], positions]),
            )
            result = Predictions(
                predictor(batch),
                ExampleIndices(observation_rows[rows], end_timesteps[rows] - (steps - 1) + ends),
            )
        yield result
