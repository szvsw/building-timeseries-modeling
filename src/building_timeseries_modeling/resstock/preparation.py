"""Explicit physical-state, activity, and weather bindings for compiled caches."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from torch import Tensor

from .encoding import CompiledStatic, StaticLayout
from .expansion import ACTIVITY_NAMES
from .weather import monthly_mean_temperature


@dataclass(frozen=True)
class ConstructionClimate:
    """Small complete climate summaries bound to retained physical/control inputs.

    These are not operating-weather histories. Monthly values control compiled
    coefficients; complete local-standard daily means drive retained DR schedules.
    No daily mean may be inferred from a short operating-weather window.
    """

    daily_temperature_c: Tensor
    monthly_temperature_c: Tensor

    def __post_init__(self) -> None:
        daily, monthly = self.daily_temperature_c, self.monthly_temperature_c
        if (
            daily.ndim != 2
            or daily.shape[1] != 365
            or monthly.shape != (len(daily), 12)
            or daily.device != monthly.device
            or not daily.is_floating_point()
            or not monthly.is_floating_point()
            or not bool(torch.isfinite(daily).all() & torch.isfinite(monthly).all())
        ):
            raise ValueError(
                "Construction climate requires finite [W,365] daily and [W,12] monthly means"
            )

    @classmethod
    def from_hourly(cls, values: Tensor) -> ConstructionClimate:
        if values.ndim != 3 or values.shape[1:] != (8760, 6):
            raise ValueError("Expected hourly construction weather [W,8760,6]")
        return cls(
            values[..., 0].reshape(-1, 365, 24).mean(-1), monthly_mean_temperature(values[..., 0])
        )


@dataclass(frozen=True)
class PreparedWeather:
    """Current-source annual weather, with an explicit construction-climate bank."""

    values: Tensor
    climate: ConstructionClimate

    @classmethod
    def from_hourly(cls, values: Tensor) -> PreparedWeather:
        if values.ndim != 3 or values.shape[1:] != (8760, 6):
            raise ValueError("Expected hourly weather [W,8760,6]")
        if not bool(torch.isfinite(values).all()):
            raise ValueError("Weather must be finite")
        return cls(values, ConstructionClimate.from_hourly(values))


@dataclass(frozen=True)
class PreparedObservations:
    """One reference triple per observed case; all indices are CPU integer vectors.

    Compiled rows are keyed by these triples, not just building/upgrade. Compiling
    multiple contexts may duplicate small static tensors but never annual weather.
    Activity statistics must describe the referenced full-year realization.
    """

    state_rows: Tensor
    activity_rows: Tensor
    construction_rows: Tensor

    def compile(
        self,
        states: pd.DataFrame,
        activity_statistics: pd.DataFrame,
        climate: ConstructionClimate,
        layout: StaticLayout,
        *,
        device: str = "cpu",
    ) -> CompiledStatic:
        indices = (self.state_rows, self.activity_rows, self.construction_rows)
        if any(x.device.type != "cpu" or x.ndim != 1 or x.dtype != torch.int64 for x in indices):
            raise ValueError("Observation references must be CPU int64 vectors")
        if len({len(x) for x in indices}) != 1:
            raise ValueError("Observation references must have equal length")
        for index, count in zip(
            indices,
            (len(states), len(activity_statistics), len(climate.monthly_temperature_c)),
            strict=True,
        ):
            if bool(((index < 0) | (index >= count)).any()):
                raise ValueError("Observation reference outside prepared inputs")
        rows = states.iloc[self.state_rows.numpy()].reset_index(drop=True).copy()
        statistics = activity_statistics.iloc[self.activity_rows.numpy()].reset_index(drop=True)
        if any(f"{name}.mean" not in statistics for name in ACTIVITY_NAMES):
            raise ValueError("Provide annual statistics for all activity channels")
        rows = rows.drop(
            columns=[
                f"{name}.{suffix}" for name in ACTIVITY_NAMES for suffix in ("mean", "status")
            ],
            errors="ignore",
        )
        for name in statistics:
            if name.endswith((".mean", ".status")):
                rows[name] = statistics[name]
        monthly = climate.monthly_temperature_c[
            self.construction_rows.to(climate.monthly_temperature_c.device)
        ]
        return layout.compile(rows, monthly.cpu(), device=device, retain_source_rows=False)
