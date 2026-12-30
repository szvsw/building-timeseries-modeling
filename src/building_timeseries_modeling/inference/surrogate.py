"""Hourly inference for prepared ResStock dwellings and household schedules."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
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
from ..ml.autoregressive import AutoregressivePredictor
from ..ml.prediction import Predictor, seven_targets
from ..resstock.calendar import calendar_context
from ..resstock.encoding import CompiledStatic
from ..resstock.expansion import Activities
from ..resstock.physical import MODEL_CHANNELS, WEATHER_CHANNELS
from ..resstock.preparation import ConstructionClimate
from ..resstock.schedules import ScheduleBatch
from .buildings import Buildings
from .results import Predictions
from .rollout import _ieee, _quarter_weather, _rollout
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
    return _quarter_weather(hourly, repeat=boundary == "repeat")[0]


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

    def predict(
        self,
        buildings: Buildings,
        schedules: Schedules,
        weather: Weather | None = None,
        *,
        start: Date = "2018-01-01",
        end: Date = "2019-01-01",
        warmup_hours: int | None = 24,
        reset_every_hours: int | None = 101,
        boundary: Boundary = "repeat",
        batch_size: int | None = None,
        chunk_hours: int = 512,
    ) -> Predictions:
        """Predict [start, end) on the fixed 2018 local-standard clock.

        Operating weather defaults to the building's reference weather. Forcing
        before January 1 repeats the first day unless boundary="periodic" is selected.
        GRUs start cold at zero-based hours 0, 101, 202, ... by default. Set
        reset_every_hours=None for continuous state. Resets preserve forcing history.
        GRU warmup uses up to 24 preceding hours since the last reset or January 1.
        Set warmup_hours=None to match an annual run with the same reset policy.
        Feedforward models ignore both settings.
        Each batch holds up to 128 schedule realizations on CUDA or 32 on CPU.
        Reduce batch_size or chunk_hours to limit intermediate memory. The full
        output remains on the model device.
        """
        return self.predict_weather_scenarios(
            buildings,
            schedules,
            {"single": buildings.weather if weather is None else weather},
            start=start,
            end=end,
            warmup_hours=warmup_hours,
            reset_every_hours=reset_every_hours,
            boundary=boundary,
            batch_size=batch_size,
            chunk_hours=chunk_hours,
        )["single"]

    @torch.inference_mode()
    def predict_weather_scenarios[K](
        self,
        buildings: Buildings,
        schedules: Schedules,
        weather_by_name: Mapping[K, Weather],
        *,
        start: Date = "2018-01-01",
        end: Date = "2019-01-01",
        warmup_hours: int | None = 24,
        reset_every_hours: int | None = 101,
        boundary: Boundary = "repeat",
        batch_size: int | None = None,
        chunk_hours: int = 512,
    ) -> dict[K, Predictions]:
        """Predict the same buildings and activities under each named operating climate.

        All scenarios use the interval, local clock and rollout options of predict().
        Weather must share the buildings' UTC offset. Only the six weather series
        change. Location, sizing, schedule inputs and controls stay anchored to
        the prepared buildings. Each rollout has its own history and GRU state.

        Physical inputs are shared within each batch. Each key gets a separate
        Predictions object on the model device. For large inventories, split
        requests to bound total result memory across all scenarios.
        """
        schedules.validate_for(buildings)
        if not weather_by_name:
            raise ValueError("Provide at least one operating weather scenario")
        offset = buildings.weather.utc_offset_hours
        if any(w.utc_offset_hours != offset for w in weather_by_name.values()):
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
        if reset_every_hours is not None and (
            type(reset_every_hours) is not int or reset_every_hours < 1
        ):
            raise ValueError("reset_every_hours must be a positive integer or None")
        device = self.predictor.outputs.scale.device
        if batch_size is None:
            batch_size = 128 if device.type == "cuda" else 32
        if any(type(n) is not int or n < 1 for n in (batch_size, chunk_hours)):
            raise ValueError("batch_size and chunk_hours must be positive integers")

        recurrent = isinstance(self.predictor, AutoregressivePredictor)
        if not recurrent:
            reset_every_hours = None
        # Earlier state cannot affect the output after the most recent reset.
        available = first if reset_every_hours is None else first % reset_every_hours
        warmup = min(available, warmup_hours) if recurrent else 0
        begin = first - warmup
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
        forcings = {key: _forcing(w, boundary, device) for key, w in weather_by_name.items()}
        initial = next(iter(forcings.values()))
        count = len(rows) * schedules.realizations
        values = {key: initial.new_empty((count, stop - first, 7)) for key in forcings}
        done = 0
        for draws in schedules.batches(batch_size=batch_size):
            batch = _expand(static, draws.to(device), quarters, clock, daily, initial)
            size = len(draws.building_rows)
            for i, (key, forcing) in enumerate(forcings.items()):
                if i:
                    # This batch owns the buffer. Replace the entire weather history
                    # including lead-in and warmup, preserving all physical channels.
                    batch.inputs.dynamic[..., : len(WEATHER_CHANNELS)].copy_(forcing[quarters])
                with _ieee(device) if recurrent else nullcontext():
                    output = _rollout(
                        self.predictor,
                        batch,
                        stop - begin,
                        chunk_hours,
                        reset_every_hours,
                        first_hour=begin,
                    )
                values[key][done : done + size] = output[:, warmup:]
            done += size
        if done != count:
            raise RuntimeError("Schedule count does not match the requested dwellings")

        time = pd.date_range(_ORIGIN + first * _HOUR, periods=stop - first, freq="h", name="hour")
        return {
            key: Predictions(
                result,
                time,
                offset,
                buildings.building_ids,
                buildings.trials,
                schedules.realizations,
            )
            for key, result in values.items()
        }
