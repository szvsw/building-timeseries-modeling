"""Hourly autoregression with parallel exogenous encoding and a small learned state."""

from dataclasses import dataclass
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor, nn

from ..features import ModelInputs, PredictionBatch, PredictionContext
from .model import TimeseriesMLP
from .prediction import OutputTransform, Predictor
from .thermal import CapacitySigmoid
from .transforms import InputTransform


class AutoregressiveConfig(BaseModel):
    """State width and hourly advancement of quarter-hour exogenous histories.

    Physical feedback uses all preceding outputs. With physical_feedback=False,
    a fused GRU carries hidden state only. Neither mode accepts teacher forcing
    or observed-state inputs. The current branch and state are trained jointly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    hidden_width: int = Field(default=128, gt=0)
    stride: Literal[4] = 4
    physical_feedback: bool = True


@dataclass(frozen=True)
class AutoregressiveState:
    """State after an output: hidden [B,K], previous physical predictions [B,O].

    State belongs to the same ordered buildings and immediately preceding hour.
    In hidden-only mode, previous is retained as an API output and is never read
    by the transition; only hidden carries information to the next prediction.
    The caller must reset it across gaps or building/state changes. No implicit
    detach occurs, so passing state between chunks retains its gradient graph.
    """

    hidden: Tensor
    previous: Tensor

    def detached(self) -> "AutoregressiveState":
        """Explicitly truncate a gradient graph when the caller intends to."""
        return AutoregressiveState(self.hidden.detach(), self.previous.detach())


@dataclass(frozen=True)
class AutoregressivePrediction:
    """Physical predictions [B,L,O] and state after the final hourly output."""

    values: Tensor
    state: AutoregressiveState


class AutoregressivePredictor(Predictor):
    """Predict hourly means from contiguous quarter-hour exogenous input.

    ``rollout`` accepts an ordinary PredictionBatch with static [B,F], categories
    [B,C], dynamic [B,T,D], and prescribed context [B,T,4]. For L outputs,
    T = history_steps + 4*(L-1). Each output uses only its trailing history.
    Static encoding occurs once per building; dynamic encoding, backbone, and
    current-only heads are vectorized across B*L. Physical-output feedback uses
    a small GRU cell and readout sequentially. Hidden-only mode executes the
    entire latent sequence with a fused GRU and vectorized readout.

    A cold run predicts its first output with the current-only branch and
    initializes hidden state from that same exogenous latent. Later outputs
    use hidden state and, when enabled, previous predicted physical outputs;
    truth is never supplied or substituted. Physical feedback is centered using the
    saved fitting mean and divided by the original per-target fitting scales.
    Known prescribed power remains present in the feedback physical values.

    ``forward`` retains the ordinary single-history Predictor interface and
    returns its cold current-only prediction. Use ``rollout`` for stateful
    prediction, including continuation of a previous contiguous chunk.
    """

    def __init__(
        self,
        network: TimeseriesMLP,
        inputs: InputTransform,
        outputs: OutputTransform,
        capacity_sigmoid: CapacitySigmoid | None = None,
        config: AutoregressiveConfig | None = None,
    ):
        super().__init__(network, inputs, outputs, capacity_sigmoid)
        config = config or AutoregressiveConfig()
        if outputs.spec.mean_steps != config.stride:
            raise ValueError("Autoregressive outputs must be nonoverlapping hourly means")
        self.autoregressive = config
        width = network.backbone.output_width
        count = len(outputs.spec.outputs)
        self.state_initializer = nn.Sequential(nn.Linear(width, config.hidden_width), nn.Tanh())
        self.recurrence = (
            nn.GRUCell(width + count, config.hidden_width)
            if config.physical_feedback
            else nn.GRU(width, config.hidden_width, batch_first=True)
        )
        self.state_readout = nn.Linear(config.hidden_width, count)
        # Starting behavior equals the current-only branch at every anchor.
        # Gradients train the readout immediately and reach the GRU thereafter.
        nn.init.zeros_(self.state_readout.weight)
        nn.init.zeros_(self.state_readout.bias)

    def _hidden_only(
        self,
        latent: Tensor,
        current: Tensor,
        known: Tensor,
        capacities: Tensor | None,
        state: AutoregressiveState | None,
    ) -> AutoregressivePrediction:
        """Fused latent recurrence; previous physical predictions are never read."""
        assert isinstance(self.recurrence, nn.GRU)
        if state is None:
            hidden = self.state_initializer(latent[:, 0])
            coordinates = current
            if latent.shape[1] > 1:
                encoded, final = self.recurrence(latent[:, 1:], hidden[None])
                coordinates = torch.cat(
                    (current[:, :1], current[:, 1:] + self.state_readout(encoded)), dim=1
                )
                hidden = final[0]
        else:
            encoded, final = self.recurrence(latent, state.hidden[None])
            coordinates = current + self.state_readout(encoded)
            hidden = final[0]
        values = coordinates * self.outputs.scale + self.outputs.mean * self.outputs.direct + known
        if capacities is not None:
            values = values.clone()
            values[:, :, self.capacity_indices] = (
                torch.sigmoid(coordinates[:, :, self.capacity_indices]) * capacities[:, None]
            )
        # Keep the common continuation/result structure. This output is exposed
        # for callers but is not an input to the hidden-only transition.
        return AutoregressivePrediction(values, AutoregressiveState(hidden, values[:, -1]))

    def rollout(
        self, batch: PredictionBatch, state: AutoregressiveState | None = None
    ) -> AutoregressivePrediction:
        """Advance all hourly anchors without detaching the recurrent graph.

        A continuation chunk includes the complete exogenous history for its
        first new anchor; that anchor must be one hour after ``state.previous``.
        Inputs do not contain identities/timestamps, so the caller owns that
        alignment. Every independent stored window starts with ``state=None``.
        """
        raw = batch.inputs
        if raw.dynamic.ndim != 3:
            raise ValueError("Dynamic sequence must have shape [B,T,D]")
        size, length, channels = raw.dynamic.shape
        history = self.network.history_steps
        if size < 1 or length < history or (length - history) % self.autoregressive.stride:
            raise ValueError("Sequence length must equal history_steps + stride*(outputs-1)")
        if channels != self.network.dynamic_channels or raw.static.shape[0] != size:
            raise ValueError("Static and dynamic dimensions must match the predictor")
        if raw.categorical.shape[0] != size:
            raise ValueError("Categories must align with sequence buildings")
        if batch.context.prescribed_w.shape != (size, length, 4):
            raise ValueError("Prescribed context must align with the dynamic sequence")
        latent, current = self.network.encode_sequence(self.inputs(raw), self.autoregressive.stride)
        count = current.shape[-1]
        if state is not None:
            if state.hidden.shape != (size, self.autoregressive.hidden_width):
                raise ValueError("Hidden state dimensions do not match this batch")
            if state.previous.shape != (size, count):
                raise ValueError("Previous physical predictions do not match this batch")
            if any(
                tensor.device != current.device or tensor.dtype != current.dtype
                for tensor in (state.hidden, state.previous)
            ):
                raise ValueError("State must share the prediction device and dtype")
        # Compute prescribed reconstruction and installed capacity once, outside
        # the recurrence; capacity validation otherwise synchronizes every hour.
        known = (
            batch.context.prescribed_w[:, history - self.outputs.spec.mean_steps :]
            .unfold(1, self.outputs.spec.mean_steps, self.autoregressive.stride)
            .mean(-1)
            @ self.outputs.fuel_mapping
        )
        capacities = (
            self.capacity_sigmoid.capacities(raw.static)
            if self.capacity_sigmoid is not None
            else None
        )
        if not self.autoregressive.physical_feedback:
            return self._hidden_only(latent, current, known, capacities, state)
        assert isinstance(self.recurrence, nn.GRUCell)
        center = self.outputs.mean * self.outputs.direct
        results = []
        for index in range(current.shape[1]):
            if state is None:
                hidden = self.state_initializer(latent[:, index])
                coordinates = current[:, index]
            else:
                previous = (state.previous - center) / self.outputs.scale
                hidden = self.recurrence(torch.cat((latent[:, index], previous), -1), state.hidden)
                coordinates = current[:, index] + self.state_readout(hidden)
            prediction = coordinates * self.outputs.scale + center + known[:, index]
            if capacities is not None:
                prediction = prediction.clone()
                prediction[:, self.capacity_indices] = (
                    torch.sigmoid(coordinates[:, self.capacity_indices]) * capacities
                )
            results.append(prediction)
            state = AutoregressiveState(hidden, prediction)
        assert state is not None
        return AutoregressivePrediction(torch.stack(results, 1), state)


def predict_sequence(predictor: Predictor, batch: PredictionBatch, *, steps: int) -> Tensor:
    """Predict the final L hourly bins in a common, potentially longer forcing window.

    Short-history models receive only H + 4*(L-1) trailing input samples.
    Feedforward hours are independent. Recurrent sequences always start cold.
    """
    raw = batch.inputs
    stride = predictor.outputs.spec.mean_steps
    history = predictor.network.history_steps
    span = history + stride * (steps - 1)
    if steps < 1 or raw.dynamic.ndim != 3 or raw.dynamic.shape[1] < span:
        raise ValueError("Sequence requires genuine forcing for every requested hour")
    if batch.context.prescribed_w.shape != (*raw.dynamic.shape[:2], 4):
        raise ValueError("Prescribed inputs must align with all forcing timesteps")
    forcing = ModelInputs(raw.static, raw.categorical, raw.dynamic[:, -span:])
    prescribed = batch.context.prescribed_w[:, -span:]
    if isinstance(predictor, AutoregressivePredictor):
        return predictor.rollout(PredictionBatch(forcing, PredictionContext(prescribed))).values
    _, coords = predictor.network.encode_sequence(predictor.inputs(forcing), stride)
    context = prescribed[:, history - stride :].reshape(coords.shape[0], steps, stride, 4)
    values = (
        coords * predictor.outputs.scale
        + predictor.outputs.mean * predictor.outputs.direct
        + context.mean(2) @ predictor.outputs.fuel_mapping
    )
    if predictor.capacity_sigmoid is not None:
        capacities = predictor.capacity_sigmoid.capacities(raw.static)
        values[..., predictor.capacity_indices] = (
            torch.sigmoid(coords[..., predictor.capacity_indices]) * capacities[:, None]
        )
    return values
