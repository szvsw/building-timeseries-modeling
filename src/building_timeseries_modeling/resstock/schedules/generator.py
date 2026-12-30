"""Prepare building contexts once; generate bounded batches of annual realizations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from ..sampling import SampleBatch
from .inputs import buildings_from_samples
from .lighting import lighting_profile
from .models import (
    EQUIPMENT,
    ScheduleBatch,
    ScheduleBuilding,
    ScheduleLocation,
    ScheduleWindow,
    WindowSlice,
)
from .resources import ScheduleResources


def _realization_ids(values: ArrayLike, count: int) -> NDArray[np.int64]:
    """Validate and copy explicit random-stream IDs in request order."""
    supplied = np.asarray(values)
    if (
        supplied.dtype.kind not in "iu"
        or supplied.shape != (count,)
        or (supplied < 0).any()
        or (supplied > np.iinfo(np.int64).max).any()
    ):
        raise ValueError(f"Expected a flat array of {count} nonnegative int64 realization IDs")
    if len(np.unique(supplied)) != count:
        raise ValueError("Realization IDs must be unique within a request")
    return supplied.astype(np.int64)


class ScheduleGenerator:
    """Joint annual generation, then exact selection of shared date windows.

    Numerical generation uses the optional schedules (Numba) CPU runtime. device
    controls output placement only; CUDA does not currently accelerate generation.
    Stable (seed, realization_id) pairs own independent streams. Explicit IDs allow
    requests to be reordered or split without changing their individual traces.
    """

    def __init__(self, resources: ScheduleResources, buildings: Sequence[ScheduleBuilding]):
        if not buildings:
            raise ValueError("Provide at least one building")
        self.resources = resources
        self.buildings = tuple(buildings)
        dates = [date(2018, 1, 1) + timedelta(days=i) for i in range(365)]
        self._months = np.array([d.month - 1 for d in dates], dtype=np.int64)
        self._day_types = np.array([int(d.weekday() >= 5) for d in dates], dtype=np.int64)
        self._occupants = np.array([b.occupants for b in buildings], dtype=np.int64)
        self._equipment = np.array([[n in b.equipment for n in EQUIPMENT] for b in buildings])
        self._fan_months = np.array(
            [b.ceiling_fan_months or (False,) * 12 for b in buildings], dtype=float
        )
        locations = [(b.latitude, b.longitude, b.utc_offset_hours) for b in buildings]
        lighting = {
            location: lighting_profile(*location, resources.lighting_months)
            for location in dict.fromkeys(locations)
        }
        self._lighting = np.stack([lighting[location] for location in locations])
        missing = {b.state for b in buildings} - set(resources.states)
        if missing:
            raise ValueError(f"No pinned state/month timing distributions for {sorted(missing)}")
        self._leads = np.stack(
            [
                resources.shifts[resources.states.index(b.state), self._day_types, self._months]
                for b in buildings
            ]
        )
        availability = np.ones((len(buildings), 12), dtype=bool)
        availability[:, [0, 1, 2, 3, 4, 5, 7]] = self._equipment
        availability[:, 1] &= self._equipment[:, 0]
        availability[:, 8] = self._equipment[:, 0]
        availability[:, 9] = self._equipment[:, 2]
        availability[self._occupants == 0, :11] = False
        self._available = availability

    @classmethod
    def from_directory(
        cls, directory: Path, buildings: Sequence[ScheduleBuilding]
    ) -> ScheduleGenerator:
        return cls(ScheduleResources.load(directory), buildings)

    @classmethod
    def from_samples(
        cls,
        resources: ScheduleResources,
        samples: SampleBatch,
        *,
        locations: ScheduleLocation | Sequence[ScheduleLocation],
    ) -> ScheduleGenerator:
        """Prepare sampled dwelling facts plus explicit location/control contexts.

        building_rows in generated batches indexes the original sample row order.
        Resources and contexts are prepared once and reused for repeated draws.
        """
        return cls(resources, buildings_from_samples(samples, locations))

    def batches(
        self,
        *,
        samples_per_building: int = 1,
        seed: int = 0,
        realization_ids: ArrayLike | None = None,
        windows: Sequence[ScheduleWindow] | None = None,
        batch_size: int = 16,
        device: str | torch.device = "cpu",
    ) -> Iterator[ScheduleBatch]:
        """Building-major output; annual temporaries remain bounded by active workers.

        samples_per_building repeats each building this many times. IDs default to
        0..N-1 in that order; supply explicit unique IDs to preserve identities across
        changes in building order or request partitioning. Duplicate IDs are rejected
        to prevent accidentally identical schedules for repeated identical buildings.
        """
        try:
            from ._engine import generate_batch
        except ImportError as error:
            raise ImportError(
                "Schedule generation requires: uv sync --locked --extra schedules"
            ) from error
        if type(samples_per_building) is not int or samples_per_building <= 0:
            raise ValueError("samples_per_building must be a positive integer")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        count = len(self.buildings) * samples_per_building
        if realization_ids is None:
            identities = np.arange(count, dtype=np.int64)
        else:
            identities = _realization_ids(realization_ids, count)
        selections = (
            tuple(windows) if windows is not None else (ScheduleWindow("2018-01-01", "2019-01-01"),)
        )
        if not selections:
            raise ValueError("Provide at least one date window, or None for the full year")
        indices, spans = [], []
        offset = 0
        for window in selections:
            index = window.indices()
            indices.append(index)
            spans.append(WindowSlice(window, offset, offset + len(index)))
            offset += len(index)
        quarters = np.concatenate(indices)
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            rows = np.arange(start, stop, dtype=np.int64) // samples_per_building
            fractions, means, counts = generate_batch(
                rows,
                identities[start:stop],
                np.uint64(seed),
                self._occupants,
                self._equipment,
                self._fan_months,
                self._lighting,
                self._leads,
                self._day_types,
                self._months,
                self.resources.tables,
                quarters,
            )
            available = self._available[rows]
            means[~available[:, :11]] = np.nan
            yield ScheduleBatch(
                torch.from_numpy(fractions),
                torch.from_numpy(means),
                torch.from_numpy(available.copy()),
                torch.from_numpy(rows),
                torch.from_numpy(identities[start:stop].copy()),
                torch.from_numpy(quarters.copy()),
                tuple(spans),
                torch.from_numpy(counts),
            ).to(device)

    def sample(
        self,
        *,
        samples_per_building: int = 1,
        seed: int = 0,
        realization_ids: ArrayLike | None = None,
        windows: Sequence[ScheduleWindow] | None = None,
        batch_size: int = 16,
        device: str | torch.device = "cpu",
    ) -> ScheduleBatch:
        """Collect the complete requested output; use batches() to bound output memory."""
        chunks = list(
            self.batches(
                samples_per_building=samples_per_building,
                seed=seed,
                realization_ids=realization_ids,
                windows=windows,
                batch_size=batch_size,
                device=device,
            )
        )
        first = chunks[0]
        if len(chunks) == 1:
            return first
        return ScheduleBatch(
            torch.cat([b.fractions for b in chunks]),
            torch.cat([b.annual_means for b in chunks]),
            torch.cat([b.available for b in chunks]),
            torch.cat([b.building_rows for b in chunks]),
            torch.cat([b.realization_ids for b in chunks]),
            first.quarter_indices,
            first.window_slices,
            torch.cat([b.annual_event_counts for b in chunks]),
        )
