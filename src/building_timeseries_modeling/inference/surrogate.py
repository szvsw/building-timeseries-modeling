"""Hourly inference for prepared ResStock dwellings and household schedules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd
import torch
from torch import Tensor

from ..assets import resolve_asset
from ..features import ModelInputs, PredictionBatch, PredictionContext
from ..ml.artifacts import PredictorSpec, load_predictor
from ..ml.autoregressive import AutoregressivePredictor, predict_sequence
from ..ml.prediction import Predictor, seven_targets
from ..resstock.calendar import calendar_context
from ..resstock.encoding import CompiledStatic
from ..resstock.expansion import Activities
from ..resstock.physical import MODEL_CHANNELS
from ..resstock.preparation import ConstructionClimate
from ..resstock.schedules import ScheduleBatch
from ..resstock.weather import weather_at_quarters
from .buildings import Buildings
from .results import Predictions
from .schedules import Schedules
from .weather import Weather

type Boundary = Literal["repeat", "periodic"]
type Date = str | datetime
_ORIGIN = datetime(2018, 1, 1)
_HOUR = timedelta(hours=1)


def _hour(date: Date) -> int:
    stamp = datetime.fromisoformat(date) if isinstance(date, str) else date
    if (
        not isinstance(stamp, datetime)
        or stamp.tzinfo is not None
        or stamp.minute
        or stamp.second
        or stamp.microsecond
        or getattr(stamp, "nanosecond", 0)
    ):
        raise ValueError("Use whole hours in local standard time without a time zone")
    return (stamp - _ORIGIN) // _HOUR


def _forcing(weather: Weather, boundary: Boundary, device: torch.device) -> Tensor:
    """Interpolate the first three channels, holding the hourly solar values."""
    hourly = weather.hourly.to(device)
    quarters = torch.arange(35040, device=device)[None]
    values = weather_at_quarters(hourly, quarters[:, 0], quarters)
    previous = hourly[:, 23 if boundary == "repeat" else -1, :3]
    weight = torch.arange(1, 4, device=device)[:, None] / 4
    values[:, :3, :3] = previous[:, None] + weight * (hourly[:, :1, :3] - previous[:, None])
    return values[0]


def _expand(
    static: CompiledStatic,
    draws: ScheduleBatch,
    quarters: Tensor,
    clock: dict[str, Tensor],
    daily: Tensor,
    forcing: Tensor,
) -> PredictionBatch:
    """Expand only the needed intervals, keeping the full-year normalization."""
    rows = draws.building_rows
    parameters = {name: column[rows] for name, column in clock.items()}
    parts, loads = [], []
    for q in quarters.split(2688):
        positions = q.expand(len(rows), -1)
        playback = positions
        if draws.clock == "schedule_file":
            playback = calendar_context(parameters, positions).civil_quarters
        values = draws.fractions[torch.arange(len(rows), device=q.device)[:, None], playback]
        features = static.features.expand_model(
            Activities.from_raw(values[..., :11], values[..., 11], draws.available),
            positions,
            state_rows=rows,
            daily_mean_temperature_c=daily.expand(len(rows), -1),
            annual_means=draws.annual_means,
        )
        parts.append(torch.cat((forcing[q].expand(len(rows), -1, -1), features.values), dim=-1))
        loads.append(features.prescribed_w)
    dynamic, prescribed = torch.cat(parts, dim=1), torch.cat(loads, dim=1)
    if not (torch.isfinite(dynamic).all() & torch.isfinite(prescribed).all()):
        raise ValueError(
            "Unresolved physical inputs. Check equipment, dated outages and schedules."
        )
    return PredictionBatch(
        ModelInputs(static.numeric[rows], static.categories[rows].long(), dynamic),
        PredictionContext(prescribed),
    )


def _rollout(predictor: Predictor, batch: PredictionBatch, hours: int, chunk_hours: int) -> Tensor:
    """Each chunk sees its complete forcing history and the preceding GRU state."""
    x = batch.inputs
    overlap = predictor.network.history_steps - 4
    state = None
    chunks = []
    for start in range(0, hours, chunk_hours):
        end = min(start + chunk_hours, hours)
        window = slice(4 * start, 4 * end + overlap)
        inputs = ModelInputs(x.static, x.categorical, x.dynamic[:, window])
        context = PredictionContext(batch.context.prescribed_w[:, window])
        data = PredictionBatch(inputs, context)
        if isinstance(predictor, AutoregressivePredictor):
            forecast = predictor.rollout(data, state)
            chunks.append(forecast.values)
            state = forecast.state
        else:
            chunks.append(predict_sequence(predictor, data, steps=end - start))
    result = torch.cat(chunks, dim=1)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite hourly prediction")
    return result


@dataclass(frozen=True, eq=False)
class Surrogate:
    """A portable hourly predictor. Loading and prediction require no evaluation data."""

    predictor: Predictor
    spec: PredictorSpec

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> Surrogate:
        """Load a local predictor file or a named paper artifact."""
        predictor, spec = load_predictor(resolve_asset(path), device=device)
        if spec.targets != seven_targets() or spec.dynamic_names != MODEL_CHANNELS:
            raise ValueError("Expected the seven hourly ResStock outputs and physical inputs")
        return cls(predictor, spec)

    @torch.inference_mode()
    def predict(
        self,
        buildings: Buildings,
        schedules: Schedules,
        weather: Weather | None = None,
        *,
        start: Date = "2018-01-01",
        end: Date = "2019-01-01",
        warmup_hours: int | None = 24,
        boundary: Boundary = "repeat",
        batch_size: int = 8,
        chunk_hours: int = 168,
    ) -> Predictions:
        """Predict [start, end) on the fixed 2018 local-standard clock.

        Operating weather defaults to the building's reference weather. GRUs
        warm up on actual preceding hours, clipped to January 1. Forcing before
        January 1 repeats the first day unless boundary="periodic" is selected.
        Set warmup_hours=None to advance the GRU from January 1, matching
        the annual initialization. A finite warmup can give different results.
        The output remains on the model device. Only intermediate work is batched.
        """
        schedules.validate_for(buildings)
        weather = buildings.weather if weather is None else weather
        if weather.utc_offset_hours != buildings.weather.utc_offset_hours:
            raise ValueError("Operating weather and buildings require the same UTC offset")
        first, stop = _hour(start), _hour(end)
        if not 0 <= first < stop <= 8760:
            raise ValueError("Select a nonempty interval within the 2018 model year")
        if boundary not in ("repeat", "periodic"):
            raise ValueError("Choose boundary='repeat' or 'periodic'")
        if warmup_hours is None:
            warmup_hours = first
        if type(warmup_hours) is not int or warmup_hours < 0:
            raise ValueError("warmup_hours must be a nonnegative integer or None")
        if any(type(n) is not int or n < 1 for n in (batch_size, chunk_hours)):
            raise ValueError("batch_size and chunk_hours must be positive integers")

        recurrent = isinstance(self.predictor, AutoregressivePredictor)
        warmup = min(first, warmup_hours) if recurrent else 0
        begin = first - warmup
        device = self.predictor.outputs.scale.device
        # The first hourly mean ends at quarter 3. H97 starts 93 quarters before midnight.
        q = torch.arange(4 * begin + 4 - self.spec.history_steps, 4 * stop, device=device)
        quarters = torch.where(q < 0, q + (96 if boundary == "repeat" else 35040), q)
        rows = buildings.frame
        construction = ConstructionClimate.from_hourly(buildings.weather.hourly)
        static = self.spec.layout.compile(
            rows,
            construction.monthly_temperature_c.expand(len(rows), -1),
            device=device,
            retain_source_rows=False,
        )
        clock = {
            name: torch.as_tensor(rows[name].to_numpy(dtype="int64", copy=True), device=device)
            for name in ("dst_start_day", "dst_end_day")
        }
        daily = construction.daily_temperature_c.to(device)
        forcing = _forcing(weather, boundary, device)
        count = len(rows) * schedules.realizations
        values = forcing.new_empty((count, stop - first, 7))
        done = 0
        for draws in schedules.batches(batch_size=batch_size):
            batch = _expand(static, draws.to(device), quarters, clock, daily, forcing)
            output = _rollout(self.predictor, batch, stop - begin, chunk_hours)
            values[done : done + len(output)] = output[:, warmup:]
            done += len(output)
        if done != count:
            raise RuntimeError("Schedule count does not match the requested dwellings")

        return Predictions(
            values,
            pd.date_range(_ORIGIN + first * _HOUR, periods=stop - first, freq="h", name="hour"),
            weather.utc_offset_hours,
            buildings.building_ids,
            buildings.trials,
            schedules.realizations,
        )
