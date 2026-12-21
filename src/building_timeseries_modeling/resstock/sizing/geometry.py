"""Release-specific dwelling geometry from canonical in.* facts only.

Derived from ResStock dfb702d's ResStockArguments and BuildResidentialHPXML
geometry.rb; see UPSTREAM_LICENSE.md. Numerical preparation is vectorized over
buildings. Attached/apartment constructors ignore garage options, as upstream.
All dimensions are in feet; areas are in ft2, never inferred from out.* columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from building_timeseries_modeling.resstock.rows import option_tables

FACADES = ("front", "back", "left", "right")
FOUNDATIONS = {
    "Slab": 0,
    "Ambient": 1,
    "Unheated Basement": 2,
    "Heated Basement": 3,
    "Vented Crawlspace": 4,
    "Unvented Crawlspace": 5,
    "Conditioned Crawlspace": 6,
}
FOUNDATION_LOCATIONS = (
    "conditioned space",
    "outside",
    "basement - unconditioned",
    "basement - conditioned",
    "crawlspace - vented",
    "crawlspace - unvented",
    "crawlspace - conditioned",
    "other housing unit",
)
ATTICS = {
    "None": 0,
    "Vented Attic": 1,
    "Unvented Attic": 2,
    "Finished Attic or Cathedral Ceilings": 4,
}
ATTIC_LOCATIONS = ("outside", "attic - vented", "attic - unvented", "other housing unit")


def source(rows: pd.DataFrame, name: str) -> pd.Series:
    if name not in rows:
        raise ValueError(f"Missing canonical geometry input: {name}")
    values = cast(pd.Series, rows[name])
    if bool(values.isna().any()) or (
        name + "__status" in rows and (rows[name + "__status"].to_numpy() != 0).any()
    ):
        raise ValueError(f"Unavailable canonical geometry input: {name}")
    return values.astype(str)


def lookup(rows: pd.DataFrame, name: str, table: dict[str, Any]) -> NDArray:
    values = source(rows, name)
    result = values.map(table)
    if result.isna().any():
        bad = np.unique(values.to_numpy()[result.isna().to_numpy()]).tolist()
        raise ValueError(f"Unsupported {name}: {bad}")
    return result.to_numpy()


@dataclass(frozen=True)
class GeometryBatch:
    """Prepared immutable arrays; facade arrays [N,4] ordered front/back/left/right.

    areas/lengths stay unrounded until surfaces with the same properties are
    consolidated. Rounding individual stories prematurely changes native loads.
    """

    cfa: NDArray[np.float64]
    floors: NDArray[np.int64]
    footprint: NDArray[np.float64]
    lengths: NDArray[np.float64]
    shared: NDArray[np.bool_]
    foundation: NDArray[np.int64]
    attic: NDArray[np.int64]
    foundation_height: NDArray[np.float64]
    rim_height: NDArray[np.float64]
    wwr: NDArray[np.float64]
    door_area: NDArray[np.float64]
    dwelling_type: NDArray[np.int64]
    garage_width: NDArray[np.float64]
    garage_inside_depth: NDArray[np.float64]
    garage_outside_depth: NDArray[np.float64]

    @property
    def foundation_area(self):
        return self.footprint - self.garage_width * self.garage_inside_depth

    @property
    def top_floor_area(self):
        return np.where(
            self.regular_floors > 1,
            self.footprint + self.garage_width * self.garage_outside_depth,
            self.foundation_area,
        )

    @property
    def garage_attic_height(self):
        return np.maximum(np.minimum(self.garage_width / 4, self.attic_height - 0.01 / 0.3048), 0)

    @property
    def garage_ridge_offset(self):
        # The pinned constructor omits the rim elevation from the garage ridge
        # when its single regular story has a conditioned attic. Retain that
        # offset: the sloped north triangle then remains an exterior wall.
        return np.where(
            (self.attic == 4) & (self.regular_floors == 1) & (self.garage_width > 0),
            self.rim_height,
            0,
        )

    @property
    def garage_north_wall_area(self):
        return np.where(
            self.garage_ridge_offset > 0,
            self.garage_width
            / 2
            * np.hypot(
                2 * self.garage_attic_height, self.garage_attic_height - self.garage_ridge_offset
            ),
            0,
        )

    @property
    def roof_area(self):
        intersection = self.garage_width * self.garage_attic_height
        main = self.footprint[:, None] / 2 - np.stack(
            [np.where(self.garage_ridge_offset > 0, 0, intersection), np.zeros_like(intersection)],
            1,
        )
        pitch = (
            2 * (self.garage_attic_height - self.garage_ridge_offset) / self.garage_width.clip(1)
        )
        annex = (self.garage_width * self.garage_outside_depth + intersection) / 2
        return (np.floor(main * np.sqrt(1.25) * 10 + 0.5) / 10).sum(1) + np.floor(
            annex * np.sqrt(1 + pitch**2) * 10 + 0.5
        ) / 10 * 2

    @property
    def first_floor_exterior_lengths(self):
        lengths = self.lengths.copy()
        lengths[:, 0] -= self.garage_width
        lengths[:, 3] -= self.garage_inside_depth
        return lengths

    @property
    def regular_floors(self):
        return self.floors - (self.attic == 4)

    @property
    def attic_height(self):
        # Attached/apartment roofs retain a fixed ridge orientation; detached
        # and manufactured roofs align their ridge along the longer dimension.
        return (
            np.where(np.isin(self.dwelling_type, [1, 2]), self.lengths[:, 2], self.lengths.min(1))
            / 4
        )

    @property
    def gable_area(self):
        ends = np.where(
            np.isin(self.dwelling_type, [1, 2]),
            2,
            np.where(self.lengths[:, 0] >= self.lengths[:, 2], 2, 0),
        )
        faces = np.arange(4)[None, :]
        area = np.where(
            (faces == ends[:, None]) | (faces == ends[:, None] + 1),
            self.lengths * self.attic_height[:, None] / 2,
            0,
        )
        area[:, 0] += self.garage_width * (self.garage_attic_height - self.garage_ridge_offset) / 2
        return area

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = np.array(getattr(self, name), copy=True, order="C")
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @classmethod
    def from_rows(cls, rows: pd.DataFrame) -> GeometryBatch:
        if rows.empty or rows.columns.has_duplicates:
            raise ValueError("Provide nonempty rows with unique canonical columns")
        tables = option_tables()
        types = lookup(
            rows,
            "in.geometry_building_type_recs",
            {
                k: v["dwelling_type"]
                for k, v in tables["option_maps"]["in.geometry_building_type_recs"].items()
            },
        ).astype(np.int64)
        keys = (
            source(rows, "in.geometry_floor_area")
            + "|"
            + pd.Series(types, index=rows.index).astype(str)
        )
        cfa = keys.map(
            {
                f"{area}|{t}": v
                for area, values in tables["floor_area_by_bin_and_type"].items()
                for t, v in values.items()
            }
        ).to_numpy(dtype=float)
        if not np.isfinite(cfa).all():
            raise ValueError("Unsupported canonical floor-area bin")
        building_floors = source(rows, "in.geometry_stories").to_numpy(dtype=float)
        if (
            not np.isfinite(building_floors).all()
            or ((building_floors < 1) | (building_floors != np.floor(building_floors))).any()
        ):
            raise ValueError("Stories must be positive integers")
        apartment = types == 2
        floors = np.where(apartment, 1, building_floors).astype(np.int64)
        foundation = lookup(rows, "in.geometry_foundation_type", FOUNDATIONS).astype(np.int64)
        attic_values = source(rows, "in.geometry_attic_type").copy()
        ignored_attic = (
            apartment
            & (building_floors > 1)
            & source(rows, "in.geometry_building_level_mf").isin(["Bottom", "Middle"]).to_numpy()
        )
        attic_values.iloc[np.flatnonzero(ignored_attic)] = "None"
        attic_mapped = attic_values.map(ATTICS)
        if attic_mapped.isna().any():
            raise ValueError("Unsupported active attic geometry")
        attic = attic_mapped.to_numpy(dtype=np.int64)
        level = source(rows, "in.geometry_building_level_mf").to_numpy()
        if (
            not np.isin(level, ["None", "Bottom", "Middle", "Top"]).all()
            or (apartment & (building_floors > 1) & (level == "None")).any()
        ):
            raise ValueError("Missing or invalid apartment vertical position")
        foundation[apartment & (building_floors > 1) & np.isin(level, ["Middle", "Top"])] = 7
        attic[apartment & (building_floors > 1) & np.isin(level, ["Bottom", "Middle"])] = 3
        shared = np.zeros((len(rows), 4), dtype=bool)
        attached = types == 1
        # These inputs are only needed for attached types; irrelevant None values
        # must not become missing active facts or invented household geometry.
        for mask, unit_col, location_col in (
            (
                apartment,
                "in.geometry_building_number_units_mf",
                "in.geometry_building_horizontal_location_mf",
            ),
            (
                attached,
                "in.geometry_building_number_units_sfa",
                "in.geometry_building_horizontal_location_sfa",
            ),
        ):
            if not mask.any():
                continue
            subset = rows.iloc[np.flatnonzero(mask)]
            units = source(subset, unit_col).to_numpy(dtype=float)
            location = source(subset, location_col).replace("Not Applicable", "None").to_numpy()
            if (
                not np.isfinite(units).all()
                or ((units < 1) | (units != np.floor(units))).any()
                or not np.isin(location, ["None", "Left", "Middle", "Right"]).all()
            ):
                raise ValueError("Invalid attached-unit arrangement")
            per_floor = units / building_floors[mask] if np.array_equal(mask, apartment) else units
            corridor = source(subset, "in.corridor").to_numpy()
            if not np.isin(
                corridor,
                [
                    "None",
                    "Not Applicable",
                    "Double Exterior",
                    "Double-Loaded Interior",
                    "Single Exterior Front",
                ],
            ).all():
                raise ValueError("Unsupported corridor arrangement")
            rear = ((per_floor >= 4) | ((per_floor == 2) & (location == "None"))) & np.isin(
                corridor, ["None", "Not Applicable", "Double Exterior", "Double-Loaded Interior"]
            )
            if np.array_equal(mask, attached):
                rear[:] = False
            width = per_floor / np.where(rear, 2, 1)
            location[width <= 1] = "None"
            if ((width > 1) & (location == "None")).any() or (
                (width <= 2) & (location == "Middle")
            ).any():
                raise ValueError("Incompatible attached-unit location")
            shared[mask, 0] = rear & (corridor == "Double-Loaded Interior")
            shared[mask, 1] = rear & (corridor != "Double-Loaded Interior")
            shared[mask, 2] = np.isin(location, ["Middle", "Right"])
            shared[mask, 3] = np.isin(location, ["Middle", "Left"])
        garage_width = lookup(
            rows, "in.geometry_garage", {"None": 0.0, "1 Car": 12.0, "2 Car": 24.0, "3 Car": 36.0}
        ).astype(float)
        garage_width = np.where(np.isin(types, [0, 3]), garage_width, 0)
        if ((garage_width > 0) & (foundation == 1)).any():
            raise ValueError("Native construction does not allow garages over ambient foundations")
        protrusion = (
            source(rows, "in.geometry_floor_area")
            .map({"0-499": 0.72, "500-749": 0.75})
            .fillna(0.5)
            .to_numpy(float)
        )
        inside_depth = np.where(garage_width > 0, 24 * (1 - protrusion), 0)
        outside_depth = np.where(garage_width > 0, 24 * protrusion, 0)
        inside = garage_width * inside_depth
        bonus = garage_width * outside_depth
        regular = floors - (attic == 4)
        footprint = (
            cfa + inside * (1 + (foundation == 3)) - bonus * (regular - 1 + (attic == 4))
        ) / np.where(apartment, 1, floors + (foundation == 3))
        aspect = np.where(np.isin(types, [1, 2]), 0.5556, 1.8)
        front = np.sqrt(footprint * aspect)
        side = footprint / front
        if ((garage_width >= front) | (inside_depth >= side)).any():
            raise ValueError("Garage dimensions do not fit the dwelling footprint")
        lengths = np.stack([front, front, side, side], axis=1)
        windows = source(rows, "in.window_areas").str.extract(r"^F(\d+) B(\d+) L(\d+) R(\d+)$")
        wwr = windows.to_numpy(dtype=float) / 100
        if not np.isfinite(wwr).all() or ((wwr < 0) | (wwr >= 1)).any():
            raise ValueError("Invalid facade window ratios")
        door_area = lookup(
            rows, "in.door_area", {"20 ft^2": 20.0, "30 ft^2": 30.0, "40 ft^2": 40.0}
        ).astype(float)
        height = np.take([0.0, 4.0, 8.0, 8.0, 4.0, 4.0, 4.0, 0.0], foundation)
        rim = np.where(np.isin(foundation, [2, 3, 4, 5, 6]), 9.25 / 12, 0.0)
        return cls(
            cfa,
            floors,
            footprint,
            lengths,
            shared,
            foundation,
            attic,
            height,
            rim,
            wwr,
            door_area,
            types,
            garage_width,
            inside_depth,
            outside_depth,
        )

    def summary(self) -> pd.DataFrame:
        """Geometry-only descriptors; no load calculation or native runtime."""
        outside = (~self.shared).astype(float)
        walls = self.lengths * self.regular_floors[:, None] * 8
        walls[:, 0] -= self.garage_width * 8
        walls[:, 2] += self.garage_outside_depth * (self.regular_floors - 1) * 8
        walls[:, 3] += (
            self.garage_outside_depth * (self.regular_floors - 1) - self.garage_inside_depth
        ) * 8
        walls += np.where((self.attic == 4)[:, None], self.gable_area, 0)
        window_walls = walls.copy()
        walls[:, 1] += self.garage_north_wall_area
        data = {
            "conditioned_floor_area_ft2": self.cfa,
            "footprint_ft2": self.foundation_area,
            "front_width_ft": self.lengths[:, 0],
            "side_depth_ft": self.lengths[:, 2],
            "exposed_perimeter_ft": (self.first_floor_exterior_lengths * outside).sum(axis=1),
            "conditioned_volume_ft3": self.cfa * 8
            + np.where(self.foundation == 6, self.foundation_area * self.foundation_height, 0),
        }
        for f, name in enumerate(FACADES):
            data[f"conditioned_wall_{name}_ft2"] = walls[:, f]
            data[f"exterior_conditioned_wall_{name}_ft2"] = walls[:, f] * outside[:, f]
            data[f"window_target_{name}_ft2"] = window_walls[:, f] * outside[:, f] * self.wwr[:, f]
        return pd.DataFrame(data)
