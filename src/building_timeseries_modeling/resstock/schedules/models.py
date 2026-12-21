"""Explicit building facts, shared calendar windows, and joint trace outputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal, Self

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator
from torch import Tensor

from ..expansion import ACTIVITY_NAMES

EQUIPMENT = (
    "clothes_washer",
    "clothes_dryer",
    "dishwasher",
    "cooking_range",
    "plug_loads_other",
    "plug_loads_tv",
    "ceiling_fan",
)
type Equipment = Literal[
    "clothes_washer",
    "clothes_dryer",
    "dishwasher",
    "cooking_range",
    "plug_loads_other",
    "plug_loads_tv",
    "ceiling_fan",
]


class ScheduleLocation(BaseModel):
    """Caller-supplied lighting location and construction/control fan season.

    A PUMA alone does not specify coordinates, standard UTC offset, or fan months.
    Use a shared context deliberately, or supply one context per sampled dwelling.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    latitude: float = Field(ge=0, lt=90, allow_inf_nan=False)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    utc_offset_hours: float = Field(ge=-12, le=14, allow_inf_nan=False)
    ceiling_fan_months: tuple[StrictBool, ...] | None = None

    @model_validator(mode="after")
    def validate_months(self) -> Self:
        if self.ceiling_fan_months is not None and len(self.ceiling_fan_months) != 12:
            raise ValueError("ceiling_fan_months must contain twelve flags")
        return self


class ScheduleBuilding(ScheduleLocation):
    """Known inputs; equipment membership means present, omission means absent.

    Fan months are explicit seasonal controls, not operating weather. Pass twelve
    booleans when a fan is present. No equipment, household count, geography or
    weather facts are inferred from missing values.
    """

    occupants: StrictInt = Field(ge=0, le=32767)
    state: str = Field(min_length=2, max_length=2)
    equipment: frozenset[Equipment]

    @model_validator(mode="after")
    def validate_fan(self) -> Self:
        if "ceiling_fan" in self.equipment and self.ceiling_fan_months is None:
            raise ValueError("A present ceiling fan requires twelve explicit active-month flags")
        return self


@dataclass(frozen=True)
class ScheduleWindow:
    """Half-open [start,end), in the naive 2018 schedule-file calendar.

    Date-only endpoints mean midnight. Datetimes must align to 15 minutes.
    The output labels each interval by its end, matching quarter indices 0..35039.
    No timezone conversion or EnergyPlus DST playback is performed.
    """

    start: str
    end: str

    def indices(self) -> np.ndarray:
        a, b = datetime.fromisoformat(self.start), datetime.fromisoformat(self.end)
        if a.tzinfo is not None or b.tzinfo is not None:
            raise ValueError("Windows use naive schedule-file dates, without timezone offsets")
        origin, limit = datetime(2018, 1, 1), datetime(2019, 1, 1)
        if not origin <= a < b <= limit:
            raise ValueError("Require 2018-01-01 <= start < end <= 2019-01-01")
        first, last = (a - origin).total_seconds(), (b - origin).total_seconds()
        if first % 900 or last % 900:
            raise ValueError("Window endpoints must align to 15-minute boundaries")
        return np.arange(int(first / 900), int(last / 900), dtype=np.int64)


@dataclass(frozen=True)
class WindowSlice:
    window: ScheduleWindow
    start: int
    stop: int


@dataclass(frozen=True)
class ScheduleBatch:
    """Joint samples [realization,time,12], activities then occupancy.

    Fractions and all metadata tensors share a device. Each row corresponds to
    building_rows[i] and realization_ids[i]; quarter_indices identifies the year
    coordinates. Multiple windows concatenate in supplied order, including any
    overlaps. window_slices preserves their boundaries.

    annual_means is [realization,11], computed before cropping or float32 output
    conversion. available is [realization,12]. Absent equipment has zero array
    placeholders, false availability and NaN annual statistics. Vacant homes have
    known-zero occupancy and unavailable stochastic activities, matching the
    upstream decision to skip stochastic generation for zero occupants.
    Generated batches use the schedule-file clock. Supplied local-standard
    activities have already been played, with NaN for unavailable event counts.
    """

    fractions: Tensor
    annual_means: Tensor
    available: Tensor
    building_rows: Tensor
    realization_ids: Tensor
    quarter_indices: Tensor
    window_slices: tuple[WindowSlice, ...]
    annual_event_counts: Tensor
    clock: Literal["schedule_file", "local_standard"] = "schedule_file"

    @property
    def names(self) -> tuple[str, ...]:
        return (*ACTIVITY_NAMES, "occupants")

    @property
    def occupancy_fraction(self) -> Tensor:
        return self.fractions[..., 11]

    @property
    def full_load_hours(self) -> Tensor:
        return self.annual_means * 8760

    @property
    def normalization_valid(self) -> Tensor:
        """[realization,11]: available with a positive annual activity integral."""
        return self.available[:, :11] & (self.annual_means > 0)

    @property
    def rate_coefficients(self) -> Tensor:
        """Float64 [realization,11], in 1/hour: multiply raw fractions by these.

        A positive channel's coefficient is 1 / (8760 * annual_mean). Unavailable
        and zero-event channels return zero; retain available/normalization_valid
        to distinguish them. Annual energy/volume budgets are separate inputs.
        """
        return torch.where(self.normalization_valid, self.full_load_hours.reciprocal(), 0)

    @property
    def annual_normalized_activity(self) -> Tensor:
        """Rates [realization,time,11] in 1/hour; unavailable values stay zero."""
        return (
            self.fractions[..., :11] * self.rate_coefficients.to(self.fractions.dtype)[:, None, :]
        )

    @property
    def event_count_names(self) -> tuple[str, ...]:
        """Counts of actual annual triggers, not expected rates or latent starts."""
        return (
            "washer_power",
            "dishwasher_power",
            "cooking_power",
            "washer_water",
            "dishwasher_water",
        )

    @property
    def interval_ends(self) -> np.ndarray:
        return np.datetime64("2018-01-01T00:00", "m") + (
            self.quarter_indices.cpu().numpy() + 1
        ) * np.timedelta64(15, "m")

    def to(self, device: str | torch.device) -> ScheduleBatch:
        return replace(
            self,
            **{
                name: getattr(self, name).to(device)
                for name in (
                    "fractions",
                    "annual_means",
                    "available",
                    "building_rows",
                    "realization_ids",
                    "quarter_indices",
                    "annual_event_counts",
                )
            },
        )
