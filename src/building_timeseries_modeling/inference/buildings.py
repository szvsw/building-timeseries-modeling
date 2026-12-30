"""Physical dwelling states with a fixed construction climate and explicit HVAC edits."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from ..ml.thermal import BTUH_TO_KW
from ..resstock.rows import option_tables
from ..resstock.sampling import SampleBatch
from ..resstock.sizing import prepare_buildings, sizing_climate_from_hourly
from ..resstock.static_state import _source
from .schedules import Schedules
from .weather import Weather, assign_clocks

_PAPER_EXCLUSIONS = ("in.electric_vehicle_ownership", "in.has_pv")
_COOLING = "out.capacity.cooling..btu_per_hr"
_HEATING = "out.capacity.heating..btu_per_hr"
_BACKUP = "out.capacity.heat_pump_backup..btu_per_hr"
_PRIMARY_SIZE = "out.params.size_heating_system_primary..kbtu_per_hr"
_SECONDARY_SIZE = "out.params.size_heating_system_secondary..kbtu_per_hr"
_COOLING_SIZE = "out.params.size_cooling_system_primary..kbtu_per_hr"
_BACKUP_SIZE = "out.params.size_heat_pump_backup_primary..kbtu_per_hr"


def _prepare_rows(frame: pd.DataFrame, weather: Weather) -> pd.DataFrame:
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Provide nonempty building rows with unique columns")
    for name in _PAPER_EXCLUSIONS:
        values, status = _source(frame, name)
        if not (status.eq(0) & values.eq("No")).all():
            raise ValueError(f'The paper models exclude EVs and PV. Expected "No" for {name}.')

    rows = assign_clocks(frame.reset_index(drop=True), weather)
    # The sizing engine maps efficiencies to booleans. A small categorical
    # vocabulary can otherwise produce a categorical instead of a boolean mask.
    heating = "in.hvac_heating_efficiency"
    if heating in rows and isinstance(rows[heating].dtype, pd.CategoricalDtype):
        rows[heating] = rows[heating].astype(object)
    for mode in ("heating", "cooling"):
        days = f"in.{mode}_unavailable_days"
        period = f"in.{mode}_unavailable_period"
        durations, status = _source(rows, days)
        if not (status.eq(0) & durations.isin(option_tables()["option_maps"][days])).all():
            raise ValueError(f"Missing or unsupported HVAC availability in {days}")
        _, period_status = _source(rows, period)
        undated = ~durations.isin(["Never", "Year round"]) & period_status.ne(0)
        if not undated.any():
            continue
        # A duration alone cannot locate an outage on the model calendar.
        # Preserve it for inspection and apply ordinary controls on those rows.
        rows[f"sampled.{mode}_unavailable_days"] = rows[days]
        rows[days] = durations.mask(undated, "Never")
    return rows


def _capacity(frame: pd.DataFrame, column: str) -> Tensor:
    """Read source capacities in their own units, respecting explicit availability."""
    values, status = _source(frame, column)
    raw = values.mask(status.eq(1), 0).to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError(f"Expected known, finite, nonnegative installed capacity in {column}")
    return torch.from_numpy(raw)


@dataclass(frozen=True, eq=False)
class Buildings:
    """Resolved physical rows. Capacity tensors are [building] or [trial, building] in kW.

    Use ``samples.prepare(weather)`` to size sampled homes or ``Buildings.from_frame``
    for supplied systems. Switching operating weather during prediction leaves both
    the installed systems and the reference weather for controls unchanged.

    Dated and year-round HVAC outages apply as supplied. Partial durations without
    dates are retained under ``sampled.{mode}_unavailable_days`` and treated as
    ``Never`` for inference. Equipment presence and seasonal controls still apply.
    """

    _frame: pd.DataFrame = field(repr=False)
    weather: Weather
    building_ids: pd.Index
    trials: int | None = None
    # Shared by physical variants, never by independent draws with coincident IDs.
    _households: object = field(default_factory=object, repr=False)

    @classmethod
    def from_samples(cls, samples: SampleBatch, weather: Weather) -> Buildings:
        """Calculate fresh equipment sizes and descriptors in the reference climate."""
        rows = _prepare_rows(samples.to_frame(), weather)
        ids = samples.building_ids
        if ids is None:
            ids = pd.RangeIndex(len(rows), name="building")
        prepared = prepare_buildings(
            rows,
            capacities="calculate",
            descriptors="calculate",
            sizing_climate=sizing_climate_from_hourly(weather.hourly, [weather.site]),
        )
        return cls(prepared, weather, ids, samples.trials)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, weather: Weather) -> Buildings:
        """Use fully specified ResStock rows with installed capacities and descriptors.

        The frame index identifies dwellings. No sampling, sizing or descriptor
        replacement is performed. Omitting the EV or PV column assumes "No".
        Supplied values and their availability statuses must confirm that assumption.
        """
        if (
            isinstance(frame.index, pd.MultiIndex)
            or not frame.index.is_unique
            or frame.index.hasnans
        ):
            raise ValueError("Use a single index of unique, nonmissing building IDs")
        defaults = {
            name: "No"
            for name in _PAPER_EXCLUSIONS
            if name not in frame and name + "__status" not in frame
        }
        rows = _prepare_rows(frame.assign(**defaults) if defaults else frame, weather)
        for name in (
            _COOLING,
            _HEATING,
            _BACKUP,
            _PRIMARY_SIZE,
            _SECONDARY_SIZE,
            _COOLING_SIZE,
            _BACKUP_SIZE,
        ):
            _capacity(rows, name)
        return cls(rows, weather, frame.index.copy())

    @property
    def frame(self) -> pd.DataFrame:
        """Copy of the canonical rows in flat trial-major order, ready for compilation."""
        return self._frame.copy()

    @property
    def _row_index(self) -> pd.Index:
        return (
            self.building_ids
            if self.trials is None
            else pd.MultiIndex.from_product(
                [range(self.trials), self.building_ids], names=["trial", "building"]
            )
        )

    def to_frame(self) -> pd.DataFrame:
        """Inspect resolved facts with the original building IDs and trial labels."""
        rows = self.frame
        rows.index = self._row_index
        return rows

    def resize_hvac(self, *, weather: Weather) -> Buildings:
        """Recalculate all HVAC capacities, keeping the original descriptors and controls."""
        rows = prepare_buildings(
            self._frame,
            capacities="calculate",
            sizing_climate=sizing_climate_from_hourly(weather.hourly, [weather.site]),
        )
        return replace(self, _frame=rows)

    def _kw(self, column: str) -> Tensor:
        capacity = _capacity(self._frame, column) * BTUH_TO_KW
        if self.trials is not None:
            return capacity.reshape(self.trials, len(self.building_ids))
        return capacity

    @property
    def cooling_capacity_kw(self) -> Tensor:
        return self._kw(_COOLING)

    @property
    def heating_capacity_kw(self) -> Tensor:
        """Primary plus secondary heating, excluding heat-pump backup."""
        return self._kw(_HEATING)

    @property
    def primary_heating_capacity_kw(self) -> Tensor:
        return self._kw(_PRIMARY_SIZE) * 1000

    @property
    def secondary_heating_capacity_kw(self) -> Tensor:
        return self._kw(_SECONDARY_SIZE) * 1000

    @property
    def backup_capacity_kw(self) -> Tensor:
        """Heat-pump backup only."""
        return self._kw(_BACKUP)

    def with_capacities(
        self,
        *,
        cooling_kw: float | Tensor | None = None,
        primary_heating_kw: float | Tensor | None = None,
        secondary_heating_kw: float | Tensor | None = None,
        backup_kw: float | Tensor | None = None,
    ) -> Buildings:
        """Replace installed ratings only, in thermal kW. Absent equipment stays absent.

        Supply positive scalars or tensors matching the capacity properties. Each
        component changes independently, including heating and cooling on heat pumps.
        Equipment type, efficiency, conditioned fraction and schedules stay fixed.
        """
        rows = self.frame

        def updated(value: float | Tensor, installed: Tensor) -> tuple[Tensor, Tensor]:
            requested = torch.as_tensor(value, dtype=torch.float64, device="cpu").detach()
            if requested.ndim and requested.shape != installed.shape:
                raise ValueError(
                    f"Expected a scalar or capacities of shape {tuple(installed.shape)}"
                )
            if not torch.isfinite(requested).all() or (requested < 0).any():
                raise ValueError("Capacities must be finite and nonnegative")
            if ((installed > 0) & (requested == 0)).any():
                raise ValueError("Use positive capacities for existing equipment")
            changed = (installed > 0) & (requested != installed)
            return changed.flatten(), requested.expand_as(installed).flatten() / BTUH_TO_KW

        def write(column: str, mask: Tensor, values: Tensor) -> None:
            if mask.any():
                rows[column] = torch.where(mask, values, _capacity(rows, column)).numpy()

        if cooling_kw is not None:
            changed, cooling = updated(cooling_kw, self.cooling_capacity_kw)
            write(_COOLING, changed, cooling)
            write(_COOLING_SIZE, changed, cooling / 1000)
        if backup_kw is not None:
            changed, backup = updated(backup_kw, self.backup_capacity_kw)
            write(_BACKUP, changed, backup)
            write(_BACKUP_SIZE, changed, backup / 1000)
        changed_heating = torch.zeros(len(rows), dtype=torch.bool)
        if primary_heating_kw is not None:
            changed, primary = updated(primary_heating_kw, self.primary_heating_capacity_kw)
            write(_PRIMARY_SIZE, changed, primary / 1000)
            changed_heating |= changed
        if secondary_heating_kw is not None:
            changed, secondary = updated(secondary_heating_kw, self.secondary_heating_capacity_kw)
            write(_SECONDARY_SIZE, changed, secondary / 1000)
            changed_heating |= changed
        if changed_heating.any():
            total = _capacity(rows, _PRIMARY_SIZE) + _capacity(rows, _SECONDARY_SIZE)
            write(_HEATING, changed_heating, 1000 * total)
        return replace(self, _frame=rows)

    def schedules(
        self,
        *,
        seed: int = 43,
        realizations: int = 1,
        realization_ids: ArrayLike | None = None,
    ) -> Schedules:
        """Prepare one or more joint household schedules per dwelling per trial.

        Random streams default to consecutive IDs starting at zero. To preserve
        draws when reordering or splitting a population, supply a flat sequence
        of unique nonnegative int64 IDs in trial, building, realization order.
        The same seed, ID and schedule inputs reproduce a draw across calls.
        Inspect schedules.draw_ids for the assigned IDs by trial and building.
        """
        return Schedules.generate(
            self, seed=seed, realizations=realizations, realization_ids=realization_ids
        )

    def schedules_from_frame(self, activities: pd.DataFrame) -> Schedules:
        """Bind one complete year of local-standard quarter-hourly activities to a home."""
        return Schedules.from_frame(self, activities)
