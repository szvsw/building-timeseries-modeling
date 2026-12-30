"""Label-free annual replay of recorded ResStock weather and activities."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from threading import RLock
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..features import ModelInputs, PredictionBatch, PredictionContext
from ..ml.artifacts import PredictorSpec
from ..ml.autoregressive import AutoregressivePredictor, predict_sequence
from ..ml.prediction import Predictor, seven_targets
from ..resstock.expansion import Activities
from ..resstock.physical import MODEL_CHANNELS
from ..resstock.preparation import ConstructionClimate
from ..resstock.weather import weather_at_quarters

if TYPE_CHECKING:
    from .recorded import RecordedYear

_HOURS = 8760
_QUARTERS = 4 * _HOURS
_HISTORY = 96
_PRECISION_LOCK = RLock()


@contextmanager
def _ieee(device: torch.device) -> Iterator[None]:
    """Match the original CUDA evaluator, restoring process-wide flags even on failure."""
    if device.type != "cuda":
        yield
        return
    with _PRECISION_LOCK:
        matmul, gru = torch.backends.cuda.matmul, cast(Any, torch.backends.cudnn.rnn)
        old = matmul.fp32_precision, gru.fp32_precision
        try:
            matmul.fp32_precision = gru.fp32_precision = "ieee"
            yield
        finally:
            matmul.fp32_precision, gru.fp32_precision = old


def _quarter_weather(hourly: Tensor, *, repeat: bool) -> Tensor:
    """Expand [B,8760,6] weather. Only meteorology interpolates before the first hour."""
    slots = torch.arange(len(hourly), device=hourly.device)
    q = torch.arange(_QUARTERS, device=hourly.device).expand(len(hourly), -1)
    values = weather_at_quarters(hourly, slots, q)
    previous = hourly[:, 23 if repeat else -1, :3]
    weight = torch.arange(1, 4, device=hourly.device)[:, None] / 4
    values[:, :3, :3] = previous[:, None] + weight * (hourly[:, :1, :3] - previous[:, None])
    return values


@torch.inference_mode()
def prepare_years(
    spec: PredictorSpec, years: Sequence[RecordedYear], device: str | torch.device = "cpu"
) -> PredictionBatch:
    """Expand a bounded group of case-years once for models with the same raw layout.

    Input activities are already in local standard time. Construction weather controls
    physical inputs, including demand response. Only the six operating weather channels
    follow the assigned scenario. Repeat January 1 as forcing history for all models.
    The returned device batch has 96 lead-in and 35,040 real quarter-hour intervals.
    """
    if not years or spec.dynamic_names != MODEL_CHANNELS or spec.targets != seven_targets():
        raise ValueError("Expected recorded years and the seven-target ResStock input layout")
    if any(len(y.state) != 1 or y.activities.shape != (_QUARTERS, 12) for y in years):
        raise ValueError("Each year needs one state and 35,040 rows of recorded activities")
    climate = ConstructionClimate.from_hourly(
        torch.as_tensor(
            np.stack([y.construction for y in years]), dtype=torch.float32, device=device
        )
    )
    rows = pd.concat([y.state for y in years], ignore_index=True)
    # Package-specific attributes can be absent in a different upgrade's row.
    # Preserve the metadata resolver's unknown status when combining packages.
    for name, dtype in rows.dtypes.items():
        if isinstance(name, str) and name.endswith("__status") and dtype != np.uint8:
            rows[name] = rows[name].fillna(2).astype(np.uint8)
    static = spec.layout.compile(
        rows,
        climate.monthly_temperature_c.cpu(),
        device=device,
        retain_source_rows=False,
    )
    slots = torch.arange(len(years), device=device)
    q = torch.arange(_QUARTERS, device=device).expand(len(years), -1)
    drivers = torch.as_tensor(
        np.stack([y.activities for y in years]), dtype=torch.float32, device=device
    )
    available = (torch.isfinite(drivers) & (drivers >= 0)).all(1)
    available[:, 11] &= (drivers[..., 11] <= 1).all(1)
    drivers = torch.where(available[:, None], drivers, 0)
    occupancy = torch.where(static.zero_occupants[:, None], 0.0, drivers[..., 11])
    physical = static.features.expand_model(
        Activities.from_raw(drivers[..., :11], occupancy, available),
        q,
        state_rows=slots,
        daily_mean_temperature_c=climate.daily_temperature_c,
    )
    weather = torch.as_tensor(
        np.stack([y.operating for y in years]), dtype=torch.float32, device=device
    )
    dynamic = torch.cat((_quarter_weather(weather, repeat=True), physical.values), dim=-1)
    if not bool(torch.isfinite(dynamic).all() & torch.isfinite(physical.prescribed_w).all()):
        raise ValueError("Incomplete annual forcing or prescribed loads")

    def pad(x: Tensor) -> Tensor:
        return torch.cat((x[:, :_HISTORY], x), dim=1)

    return PredictionBatch(
        ModelInputs(static.numeric, static.categories.long(), pad(dynamic)),
        PredictionContext(pad(physical.prescribed_w)),
    )


def _rollout(
    predictor: Predictor,
    batch: PredictionBatch,
    hours: int,
    chunk_hours: int,
    reset_every_hours: int | None = None,
    *,
    first_hour: int = 0,
) -> Tensor:
    """Run the final hours of the forcing, starting at zero-based model hour first_hour."""
    x = batch.inputs
    overlap = predictor.network.history_steps - 4
    offset = x.dynamic.shape[1] - 4 * hours - overlap
    if offset < 0:
        raise ValueError("Insufficient forcing history")
    result = x.dynamic.new_empty((len(x.static), hours, len(predictor.outputs.spec.outputs)))
    segment = 0
    while segment < hours:
        state = None
        stop = hours
        if reset_every_hours is not None:
            # A window can begin partway through a calendar-anchored reset interval.
            age = (first_hour + segment) % reset_every_hours
            stop = min(hours, segment + reset_every_hours - age)
        for start in range(segment, stop, chunk_hours):
            end = min(start + chunk_hours, stop)
            window = slice(offset + 4 * start, offset + 4 * end + overlap)
            inputs = ModelInputs(x.static, x.categorical, x.dynamic[:, window])
            context = PredictionContext(batch.context.prescribed_w[:, window])
            data = PredictionBatch(inputs, context)
            if isinstance(predictor, AutoregressivePredictor):
                forecast = predictor.rollout(data, state)
                result[:, start:end] = forecast.values
                state = forecast.state
            else:
                result[:, start:end] = predict_sequence(predictor, data, steps=end - start)
        segment = stop
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Nonfinite hourly prediction")
    return result


@torch.inference_mode()
def predict_years(
    predictor: Predictor,
    batch: PredictionBatch,
    *,
    chunk_hours: int = 168,
    reset_every_hours: int | None = None,
) -> NDArray[np.float32]:
    """Predict [case,8760,7] in physical units on CPU or CUDA, returning a CPU array.

    Use an evaluated predictor sharing the batch's device and static layout. Hour 1
    ends at 01:00 on January 1. Order and units follow seven_targets(). Each GRU
    starts cold per case. Optional resets occur before zero-based hours N, 2N, ...
    without altering forcing history. Chunk boundaries never trigger resets.
    """
    if type(chunk_hours) is not int or chunk_hours < 1:
        raise ValueError("chunk_hours must be a positive integer")
    if reset_every_hours is not None and (
        not isinstance(predictor, AutoregressivePredictor)
        or type(reset_every_hours) is not int
        or reset_every_hours < 1
    ):
        raise ValueError("Resets require a GRU and a positive integer cadence")
    if (
        predictor.training
        or predictor.outputs.spec != seven_targets()
        or predictor.network.history_steps not in (5, 33, 97)
    ):
        raise ValueError("Use an evaluated 1, 8 or 24 hour ResStock predictor")
    x = batch.inputs
    n = x.static.shape[0]
    if (
        n == 0
        or x.static.ndim != 2
        or x.categorical.ndim != 2
        or len(x.categorical) != n
        or x.dynamic.shape != (n, _HISTORY + _QUARTERS, predictor.network.dynamic_channels)
        or batch.context.prescribed_w.shape != (n, _HISTORY + _QUARTERS, 4)
        or x.dynamic.device != predictor.outputs.scale.device
        or x.dynamic.dtype != torch.float32
    ):
        raise ValueError("Expected an aligned, padded annual batch on the predictor device")
    with _ieee(x.dynamic.device):
        return _rollout(predictor, batch, _HOURS, chunk_hours, reset_every_hours).cpu().numpy()
