"""Physical hourly predictions with explicit trial, dwelling and schedule identities."""

from dataclasses import dataclass
from datetime import timedelta
from importlib import import_module
from typing import Any

import pandas as pd
from torch import Tensor

QUANTITIES = (
    "electricity_kw",
    "delivered_heating_kw",
    "delivered_cooling_kw",
    "indoor_temperature_c",
    "natural_gas_kw",
    "propane_kw",
    "fuel_oil_kw",
)


@dataclass(frozen=True, eq=False)
class Predictions:
    """Named views of a single tensor on the model device.

    Intervals start at `time` in local standard time. For each quantity the
    axes are [trial, building, schedule, hour] with trial omitted for synthetic
    populations and schedule omitted for a single realization. A single home
    with several schedules and no stock trials has just [schedule, hour].
    """

    values: Tensor
    time: pd.DatetimeIndex
    utc_offset_hours: float
    building_ids: pd.Index
    trials: int | None
    realizations: int

    def __post_init__(self) -> None:
        shape = [len(index) for index in self._coordinates.values()]
        object.__setattr__(self, "values", self.values.reshape(*shape, len(QUANTITIES)))

    @property
    def interval_ends(self) -> pd.DatetimeIndex:
        return self.time + timedelta(hours=1)

    @property
    def _coordinates(self) -> dict[str, pd.Index]:
        coords: dict[str, pd.Index] = {}
        if self.trials is not None:
            coords["trial"] = pd.RangeIndex(self.trials)
        if self.trials is not None or self.realizations == 1 or len(self.building_ids) > 1:
            coords["building"] = self.building_ids
        if self.realizations > 1:
            coords["schedule"] = pd.RangeIndex(self.realizations)
        coords["hour"] = self.time
        return coords

    @property
    def dims(self) -> tuple[str, ...]:
        return tuple(self._coordinates)

    @property
    def electricity_kw(self) -> Tensor:
        """Net electricity including the prescribed household loads."""
        return self.values[..., 0]

    @property
    def delivered_heating_kw(self) -> Tensor:
        return self.values[..., 1]

    @property
    def delivered_cooling_kw(self) -> Tensor:
        return self.values[..., 2]

    @property
    def indoor_temperature_c(self) -> Tensor:
        return self.values[..., 3]

    @property
    def natural_gas_kw(self) -> Tensor:
        return self.values[..., 4]

    @property
    def propane_kw(self) -> Tensor:
        return self.values[..., 5]

    @property
    def fuel_oil_kw(self) -> Tensor:
        return self.values[..., 6]

    def to_frame(self) -> pd.DataFrame:
        """Transfer to CPU, keeping every dwelling ID even for a single home."""
        coords = self._coordinates
        if "building" not in coords:
            coords = {"building": self.building_ids, **coords}
        index = pd.MultiIndex.from_product(list(coords.values()), names=list(coords))
        return pd.DataFrame(
            self.values.cpu().reshape(-1, len(QUANTITIES)).numpy(),
            index=index,
            columns=pd.Index(QUANTITIES),
        )

    def to_xarray(self) -> Any:
        """Transfer to an xarray Dataset. Requires the optional xarray package."""
        xr = import_module("xarray")
        values = self.values.cpu().numpy()
        coords: dict[str, Any] = {
            name: index.to_numpy() for name, index in self._coordinates.items()
        }
        if "building" not in coords:
            coords["building"] = self.building_ids[0]
        return xr.Dataset(
            {name: (self.dims, values[..., i]) for i, name in enumerate(QUANTITIES)},
            coords=coords,
            attrs={
                "utc_offset_hours": self.utc_offset_hours,
                "clock": "local standard, hour start",
            },
        )
