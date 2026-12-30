"""Reusable joint activity realizations for paired model and weather comparisons."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike, NDArray

from ..assets import schedule_directory
from ..resstock.encoding import CategorySpec
from ..resstock.expansion import ACTIVITY_NAMES
from ..resstock.sampling import SampleBatch
from ..resstock.schedules import (
    ScheduleBatch,
    ScheduleGenerator,
    ScheduleLocation,
    ScheduleResources,
    ScheduleWindow,
    WindowSlice,
)
from ..resstock.schedules.generator import _realization_ids
from ..resstock.static_state import _source
from ..resstock.weather import monthly_mean_temperature

if TYPE_CHECKING:
    from .buildings import Buildings


def _schedule_options(rows: pd.DataFrame) -> SampleBatch:
    """Use the same schedule decoder for sampled and user-supplied ResStock rows."""
    columns = []
    categories = []
    for name in (
        "in.occupants",
        "in.state",
        "in.clothes_washer_presence",
        "in.clothes_dryer",
        "in.dishwasher",
        "in.cooking_range",
        "in.ceiling_fan",
    ):
        source = "state" if name == "in.state" and name not in rows else name
        values, status = _source(rows, source)
        if status.ne(0).any():
            raise ValueError(f"Missing schedule input: {name}")
        labels = values.astype("string")
        if name == "in.occupants":
            labels = labels.str.removesuffix(".0")
        options = pd.Categorical(labels)
        categories.append(CategorySpec(name=name, categories=tuple(options.categories)))
        columns.append(options.codes.astype(np.int64) + 2)
    return SampleBatch(torch.from_numpy(np.column_stack(columns)), tuple(categories))


@dataclass(frozen=True, eq=False)
class Schedules:
    """Repeatable year-long household behavior, shared across HVAC and weather cases.

    Generated schedules keep the reference location and ceiling-fan season. Each
    pass regenerates the same joint traces in bounded CPU batches. The number of
    realizations is per dwelling per trial.
    """

    _households: object = field(repr=False)
    _source: ScheduleGenerator | ScheduleBatch = field(repr=False)
    seed: int | None
    realizations: int
    _realization_ids: NDArray[np.int64] | None = field(default=None, repr=False)
    _index: pd.Index | None = field(default=None, repr=False)

    @property
    def draw_ids(self) -> pd.DataFrame:
        """Random stream IDs per building row and realization, without generating activities.

        Rows match buildings.to_frame(). Select rows in the new request order
        and flatten their values to pass to buildings.schedules(realization_ids=...).
        Supplied activity traces have no random draws.
        """
        if self._index is None:
            raise ValueError("Supplied activities have no random draw IDs")
        ids = self._realization_ids
        if ids is None:
            ids = np.arange(len(self._index) * self.realizations, dtype=np.int64)
        else:
            ids = ids.copy()
        return pd.DataFrame(
            ids.reshape(-1, self.realizations),
            index=self._index,
            columns=pd.RangeIndex(self.realizations, name="schedule"),
        )

    @classmethod
    def generate(
        cls,
        buildings: Buildings,
        *,
        seed: int,
        realizations: int,
        realization_ids: ArrayLike | None = None,
    ) -> Schedules:
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if type(realizations) is not int or realizations <= 0:
            raise ValueError("realizations must be a positive integer")
        ids = None
        if realization_ids is not None:
            ids = _realization_ids(realization_ids, len(buildings._frame) * realizations)
        weather = buildings.weather
        monthly = monthly_mean_temperature(weather.hourly[..., 0])
        location = ScheduleLocation(
            latitude=weather.site.latitude,
            longitude=weather.site.longitude,
            utc_offset_hours=weather.utc_offset_hours,
            ceiling_fan_months=tuple((monthly[0] > (63 - 32) / 1.8).tolist()),
        )
        generator = ScheduleGenerator.from_samples(
            ScheduleResources.load(schedule_directory()),
            _schedule_options(buildings._frame),
            locations=location,
        )
        return cls(buildings._households, generator, seed, realizations, ids, buildings._row_index)

    @classmethod
    def from_frame(cls, buildings: Buildings, activities: pd.DataFrame) -> Schedules:
        """Supply 35,040 already played quarter-hour fractions for one dwelling.

        Include the eleven activity columns, occupants, and interval-ending
        date_time in 2018 local standard time. All twelve channels must be known.
        """
        if len(buildings.building_ids) != 1 or (buildings.trials or 1) != 1:
            raise ValueError("Supplied activities require a single dwelling and a single trial")
        names = [*ACTIVITY_NAMES, "occupants"]
        missing = set([*names, "date_time"]).difference(activities.columns)
        if missing or not activities.columns.is_unique:
            raise ValueError(f"Expected unique activity columns. Missing: {sorted(missing)}")
        expected = pd.date_range("2018-01-01 00:15", periods=35040, freq="15min")
        if not np.array_equal(pd.DatetimeIndex(activities["date_time"]), expected):
            raise ValueError("Expected a complete 2018 quarter-hourly local-standard year")
        values = activities[names].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Supply finite, dimensionless activity fractions in [0, 1]")
        year = ScheduleWindow("2018-01-01", "2019-01-01")
        batch = ScheduleBatch(
            fractions=torch.from_numpy(values).float()[None],
            annual_means=torch.from_numpy(values[:, :-1].mean(axis=0))[None],
            available=torch.ones((1, 12), dtype=torch.bool),
            building_rows=torch.tensor([0]),
            realization_ids=torch.tensor([0]),
            quarter_indices=torch.arange(35040),
            window_slices=(WindowSlice(year, 0, 35040),),
            annual_event_counts=torch.full((1, 5), torch.nan),
            clock="local_standard",
        )
        return cls(buildings._households, batch, None, 1)

    @property
    def clock(self) -> Literal["schedule_file", "local_standard"]:
        return self._source.clock if isinstance(self._source, ScheduleBatch) else "schedule_file"

    def validate_for(self, buildings: Buildings) -> None:
        """Require the original ordered household draws or their HVAC variants."""
        if self._households is not buildings._households:
            raise ValueError("Schedules must belong to these buildings or their HVAC variants")

    def batches(self, *, batch_size: int = 16) -> Iterator[ScheduleBatch]:
        """Yield annual CPU batches in trial, building, realization order."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(self._source, ScheduleBatch):
            yield self._source
        else:
            assert self.seed is not None
            yield from self._source.batches(
                samples_per_building=self.realizations,
                seed=self.seed,
                realization_ids=self._realization_ids,
                batch_size=batch_size,
            )
