"""Tensorized canonical-row -> geometry -> Manual J -> equipment sizing.

Supported branches include apartments, multistory homes, garages, all canonical
foundations/attics, air/ground-source heat pumps, central/room/evaporative cooling,
primary/secondary heating, shared boilers/fan coils and canonical ventilation.
Unsupported rows raise explicitly.
No native runtime, per-building loop, HPXML, published outputs or file I/O in
calculate(). US customary units preserve the pinned source's arithmetic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from . import ground_source, heat_pumps, ventilation
from .ducts import duct_loads
from .envelope import WALL_TYPES, attic_temperatures, horizontal_loads, wall_cltd_base
from .equipment import central_cooling, cooling_fault_scale, single_curve
from .foundations import conditioned_loads, design_temperatures, partition_floor_loads
from .geometry import GeometryBatch, source
from .windows import prepare_windows


@lru_cache(maxsize=1)
def tables() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("tables.json").read_text())


def mapped(rows: pd.DataFrame, column: str, field: str, default: str | None = None) -> pd.Series:
    options = tables()["options"][column]
    values = source(rows, column)
    unknown = ~values.isin(options)
    if unknown.any():
        raise ValueError(f"Unsupported {column}: {np.unique(values.to_numpy()[unknown]).tolist()}")
    mapping = {key: entry.get(field, default) for key, entry in options.items()}
    result = values.map(mapping)
    if column in ("in.hvac_heating_efficiency", "in.hvac_cooling_efficiency"):
        shared = source(rows, "in.hvac_shared_efficiencies").map(
            {
                key: entry.get(field)
                for key, entry in tables()["options"]["in.hvac_shared_efficiencies"].items()
            }
        )
        result = shared.combine_first(result)
    if result.isna().any():
        raise ValueError(f"Missing mapped {column}/{field}")
    return result


def coverage(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-row eligibility, before calculation; no silent native fallback."""

    def column(name: str) -> pd.Series:
        return (
            cast(pd.Series, rows[name])
            if name in rows
            else pd.Series(None, index=rows.index, dtype=object)
        )

    allowed = {
        "in.geometry_building_type_recs": [
            "Multi-Family with 2 - 4 Units",
            "Multi-Family with 5+ Units",
            "Single-Family Detached",
            "Single-Family Attached",
            "Mobile Home",
        ],
        "in.geometry_building_level_mf": ["Middle", "Top", "Bottom", "None"],
        "in.geometry_garage": ["None", "1 Car", "2 Car", "3 Car"],
        "in.geometry_wall_type": ["Wood Frame", "Steel Frame", "Brick", "Concrete"],
        "in.hvac_cooling_type": [
            "Room AC",
            "Central AC",
            "None",
            "Ducted Heat Pump",
            "Non-Ducted Heat Pump",
            "Evaporative or Swamp Cooler",
        ],
        "in.hvac_heating_type_and_fuel": [
            "Electricity Baseboard",
            "Electricity ASHP",
            "Electricity MSHP",
            "Electricity GSHP",
            "Electricity Electric Furnace",
            "Electricity Electric Wall Furnace",
            "Natural Gas Fuel Furnace",
            "Propane Fuel Furnace",
            "Fuel Oil Fuel Furnace",
            "Other Fuel Fuel Furnace",
            "Natural Gas Fuel Wall/Floor Furnace",
            "Propane Fuel Wall/Floor Furnace",
            "Fuel Oil Fuel Wall/Floor Furnace",
            "Other Fuel Fuel Wall/Floor Furnace",
            "Natural Gas Fuel Boiler",
            "Fuel Oil Fuel Boiler",
            "Propane Fuel Boiler",
            "Electricity Electric Boiler",
            "Other Fuel Fuel Boiler",
            "Electricity Shared Heating",
            "Natural Gas Shared Heating",
            "Propane Shared Heating",
            "Fuel Oil Shared Heating",
            "Other Fuel Shared Heating",
            "None",
        ],
        "in.hvac_has_shared_system": [
            "None",
            "Heating Only",
            "Cooling Only",
            "Heating and Cooling",
        ],
        "in.hvac_secondary_heating_type": ["None", "Ducted Heating", "Non-Ducted Heating"],
        "in.hvac_has_ducts": ["No", "Yes"],
        "in.mechanical_ventilation": ["None", "Exhaust", "Supply", "ERV, 72%", "HRV, 60%"],
        "in.misc_gas_fireplace": ["None", "Gas Fireplace", "National Average"],
    }
    result = pd.DataFrame(index=rows.index)
    for name, choices in allowed.items():
        result[name] = rows[name].isin(choices) if name in rows else False
    for name in ("in.hvac_cooling_autosizing_factor", "in.hvac_heating_autosizing_factor"):
        result[name] = rows[name].isin(["None", "40% Oversized"]) if name in rows else False
    for name in allowed:
        if name + "__status" in rows:
            result[name] &= rows[name + "__status"].eq(0)
    apartment = column("in.geometry_building_type_recs").str.startswith("Multi-Family")
    stories = cast(pd.Series, pd.to_numeric(column("in.geometry_stories"), errors="coerce"))
    upper = (
        apartment & (stories > 1) & column("in.geometry_building_level_mf").isin(["Middle", "Top"])
    )
    lower = (
        apartment
        & (stories > 1)
        & column("in.geometry_building_level_mf").isin(["Middle", "Bottom"])
    )
    result["unit_stories"] = apartment | (stories >= 1)
    result["garage_foundation"] = ~(
        column("in.geometry_building_type_recs").isin(["Single-Family Detached", "Mobile Home"])
        & column("in.geometry_garage").ne("None")
        & column("in.geometry_foundation_type").eq("Ambient")
    )
    result["foundation_boundary"] = upper | column("in.geometry_foundation_type").isin(
        [
            "Slab",
            "Ambient",
            "Unheated Basement",
            "Vented Crawlspace",
            "Unvented Crawlspace",
            "Heated Basement",
            "Conditioned Crawlspace",
        ]
    )
    result["attic_boundary"] = lower | column("in.geometry_attic_type").isin(
        ["None", "Vented Attic", "Unvented Attic", "Finished Attic or Cathedral Ceilings"]
    )
    result["attic_geometry"] = (
        lower
        | ~column("in.geometry_attic_type").eq("Finished Attic or Cathedral Ceilings")
        | (~apartment & (stories > 1))
    )
    # Unvented encapsulated attics require an additional heat-balance calculation.
    roof_r = column("in.insulation_roof").map(
        {
            k: float(v["roof_assembly_r"])
            for k, v in tables()["options"]["in.insulation_roof"].items()
        }
    )
    ceiling_r = column("in.insulation_ceiling").map(
        {
            k: float(v["ceiling_assembly_r"])
            for k, v in tables()["options"]["in.insulation_ceiling"].items()
        }
    )
    roof_r, ceiling_r = roof_r.astype(float), ceiling_r.astype(float)
    result["attic_thermal_path"] = (
        lower
        | column("in.geometry_attic_type").isin(["None", "Finished Attic or Cathedral Ceilings"])
        | ((ceiling_r > 0) & (roof_r > 0))
    )
    ducted = (
        column("in.hvac_has_ducts").eq("Yes")
        | column("in.hvac_cooling_type").eq("Central AC")
        | column("in.hvac_heating_type_and_fuel").isin(
            [
                "Electricity Electric Furnace",
                "Natural Gas Fuel Furnace",
                "Propane Fuel Furnace",
                "Fuel Oil Fuel Furnace",
            ]
        )
    )
    result["duct_boundary"] = (
        ~ducted
        | column("in.duct_location").isin(["Living Space", "None"])
        | (
            column("in.duct_location").eq("Garage")
            & column("in.geometry_garage").ne("None")
            & column("in.geometry_building_type_recs").isin(
                ["Single-Family Detached", "Mobile Home"]
            )
        )
        | (
            ~upper
            & column("in.duct_location").eq("Heated Basement")
            & column("in.geometry_foundation_type").eq("Heated Basement")
        )
        | (
            ~upper
            & column("in.duct_location").eq("Crawlspace")
            & column("in.geometry_foundation_type").eq("Conditioned Crawlspace")
        )
        | (
            ~upper
            & column("in.duct_location").eq("Unheated Basement")
            & column("in.geometry_foundation_type").eq("Unheated Basement")
        )
        | (
            ~upper
            & column("in.duct_location").eq("Crawlspace")
            & column("in.geometry_foundation_type").isin(
                ["Vented Crawlspace", "Unvented Crawlspace"]
            )
        )
        | (
            column("in.duct_location").eq("Attic")
            & ~lower
            & column("in.geometry_attic_type").isin(["Vented Attic", "Unvented Attic"])
        )
        | (
            ~lower
            & column("in.duct_location").eq("Attic")
            & column("in.geometry_attic_type").eq("Finished Attic or Cathedral Ceilings")
        )
    )
    hp_type = column("in.hvac_heating_type_and_fuel").isin(
        ["Electricity ASHP", "Electricity MSHP", "Electricity GSHP"]
    )
    result["heat_pump_configuration"] = ~hp_type | column("in.hvac_heating_efficiency").isin(
        heat_pumps.fresh_options(tables()["options"]["in.hvac_heating_efficiency"])
    )
    result["shared_configuration"] = column("in.hvac_shared_efficiencies").isin(
        [
            "None",
            "Boiler Baseboards Heating Only, Electricity",
            "Boiler Baseboards Heating Only, Fuel",
            "Fan Coil Heating and Cooling, Electricity",
            "Fan Coil Heating and Cooling, Fuel",
            "Fan Coil Cooling Only",
        ]
    )
    secondary_ducted = column("in.hvac_secondary_heating_type").eq("Ducted Heating")
    primary_ducted = (
        column("in.hvac_heating_efficiency")
        .map(
            {
                k: v.get("heating_system_type") == "Furnace"
                or (
                    v.get("heat_pump_type") not in (None, "none")
                    and v.get("heat_pump_is_ducted") == "true"
                )
                for k, v in tables()["options"]["in.hvac_heating_efficiency"].items()
            }
        )
        .fillna(False)
    )
    result["secondary_distribution"] = ~(secondary_ducted & primary_ducted)
    result["supported"] = result.all(axis=1)
    return result


def round_source(x: Tensor, digits: int = 0) -> Tensor:
    """Ruby rounding for nonnegative areas/loads; signed values handled too."""
    factor = 10**digits
    return torch.sign(x) * torch.floor(x.abs() * factor + 0.5) / factor


@dataclass(frozen=True)
class SizingClimate:
    """Prepared climate facts [C,8], reusable across buildings via integer indices.

    Fields: latitude degrees, elevation ft, heating/cooling design F,
    daily-range class 0/1/2, design humidity difference grains/lb, indoor cooling
    wetbulb F at 75F and native 50%/45% design RH, pressure psi. These are climate
    facts, not building outputs. Setpoints follow native Manual J defaults 70F/75F.
    Duct calculations additionally require [C,3] outdoor humidity ratio (lb/lb),
    indoor enthalpy (Btu/lb) and indoor air density (lb/ft3). Humidity difference
    can be negative in dry climates, as in the source calculation.
    Foundation ducts also use [C,4] ground min/max F, outdoor density (lb/ft3),
    and the source's annual-average vented-crawlspace ACH.
    """

    values: Tensor
    duct_values: Tensor | None = None  # [C,3]: outdoor humidity, indoor enthalpy/density
    foundation_values: Tensor | None = None  # [C,4]: ground min/max F, outside density, vented ACH
    degree_day_ratio: Tensor | None = None  # [C], HDD65F / CDD50F, for heat-pump ACCA allowance
    ventilation_wsf: Tensor | None = None  # [C], annual weather/shielding factor
    ground_water: Tensor | None = None  # [C,2], GSHP entering water temperatures H/C, F

    def to(self, device: str | torch.device) -> SizingClimate:
        """Move the small climate bank without rereading weather."""
        return replace(
            self,
            **{
                name: None if value is None else value.to(device=device, dtype=torch.float32)
                for name, value in vars(self).items()
            },
        )

    @classmethod
    def from_records(cls, records: list[dict[str, float]], *, device: str = "cpu") -> SizingClimate:
        if not records:
            raise ValueError("Provide at least one sizing climate")
        names = (
            "latitude",
            "elevation_ft",
            "heating_f",
            "cooling_f",
            "daily_range_class",
            "humidity_difference",
            "indoor_wetbulb_f",
            "pressure_psi",
        )
        x = torch.tensor(
            [[r[n] for n in names] for r in records], dtype=torch.float32, device=device
        )
        if not torch.isfinite(x).all() or not torch.isin(x[:, 4], x.new_tensor([0, 1, 2])).all():
            raise ValueError("Invalid design climate")
        if (x[:, 7] <= 0).any():
            raise ValueError("Invalid pressure")
        extra_names = ("outdoor_humidity_ratio", "indoor_enthalpy", "indoor_air_density")
        extra = None
        if any(any(n in r for n in extra_names) for r in records):
            extra = torch.tensor(
                [[r[n] for n in extra_names] for r in records], dtype=torch.float32, device=device
            )
            if (
                not torch.isfinite(extra).all()
                or (extra[:, 0] < 0).any()
                or (extra[:, 2] <= 0).any()
            ):
                raise ValueError("Invalid duct design climate")
        foundation_names = (
            "ground_heating_f",
            "ground_cooling_f",
            "outside_air_density",
            "vented_crawl_ach",
        )
        foundation = None
        if any(any(n in r for n in foundation_names) for r in records):
            foundation = torch.tensor(
                [[r[n] for n in foundation_names] for r in records],
                dtype=torch.float32,
                device=device,
            )
            if (
                not torch.isfinite(foundation).all()
                or (foundation[:, 2] <= 0).any()
                or (foundation[:, 3] < 0).any()
            ):
                raise ValueError("Invalid foundation design climate")
        ratio = None
        if all("hdd65_cdd50_ratio" in r for r in records):
            ratio = torch.tensor(
                [r["hdd65_cdd50_ratio"] for r in records], dtype=torch.float32, device=device
            )
        wsf = None
        if all("weather_shielding_factor" in r for r in records):
            wsf = x.new_tensor([r["weather_shielding_factor"] for r in records])
            if not torch.isfinite(wsf).all() or (wsf <= 0).any():
                raise ValueError("Invalid ventilation weather shielding factor")
        water = None
        if all("gshp_heating_water_f" in r and "gshp_cooling_water_f" in r for r in records):
            water = x.new_tensor(
                [[r["gshp_heating_water_f"], r["gshp_cooling_water_f"]] for r in records]
            )
            if not torch.isfinite(water).all():
                raise ValueError("Invalid ground-source entering water temperatures")
        return cls(x, extra, foundation, ratio, wsf, water)


@dataclass(frozen=True)
class SizingResult:
    capacities_btuh: Tensor  # [B,3]: heating, cooling, heat-pump backup
    components_btuh: Tensor  # [B,26], names below
    geometry_ft2: Tensor  # [B,4,3]: gross wall, windows, door, by facade
    hourly_fenestration_btuh: Tensor  # [B,12]
    secondary_heating_btuh: Tensor  # [B], distinct from heat-pump backup

    @property
    def heating_capacity_btuh(self) -> Tensor:
        return self.capacities_btuh[:, 0]

    @property
    def cooling_capacity_btuh(self) -> Tensor:
        return self.capacities_btuh[:, 1]

    @property
    def backup_capacity_btuh(self) -> Tensor:
        return self.capacities_btuh[:, 2]

    @property
    def primary_heating_btuh(self) -> Tensor:
        return self.heating_capacity_btuh - self.secondary_heating_btuh

    @property
    def window_area_ft2(self) -> Tensor:
        return self.geometry_ft2[:, :, 1].sum(1)

    COMPONENTS = (
        "hdl_windows",
        "hdl_walls",
        "hdl_doors",
        "hdl_infil",
        "cdl_sens_windows",
        "cdl_sens_walls",
        "cdl_sens_doors",
        "cdl_sens_infil",
        "cdl_lat_infil",
        "cdl_sens_intgains",
        "cdl_lat_intgains",
        "cdl_sens_aedexcursion",
        "hdl_total",
        "hdl_roofs",
        "cdl_sens_roofs",
        "hdl_ceilings",
        "cdl_sens_ceilings",
        "hdl_slabs",
        "hdl_ducts",
        "cdl_sens_ducts",
        "cdl_lat_ducts",
        "hdl_floors",
        "cdl_sens_floors",
        "hdl_vent",
        "cdl_sens_vent",
        "cdl_lat_vent",
    )

    def to_source_frame(self, index: pd.Index) -> pd.DataFrame:
        """Coherent capacity aliases in existing feature-schema units.

        Internal/public capacities are Btu/h; primary/secondary size aliases are
        kBtu/h. The heating total includes secondary heating, excludes HP backup.
        Export does not claim these generated facts came from a publication.
        """
        values = {
            "out.capacity.heating..btu_per_hr": self.heating_capacity_btuh,
            "out.capacity.cooling..btu_per_hr": self.cooling_capacity_btuh,
            "out.capacity.heat_pump_backup..btu_per_hr": self.backup_capacity_btuh,
            "out.params.size_heating_system_primary..kbtu_per_hr": self.primary_heating_btuh / 1000,
            "out.params.size_heating_system_secondary..kbtu_per_hr": self.secondary_heating_btuh
            / 1000,
            "out.params.size_cooling_system_primary..kbtu_per_hr": self.cooling_capacity_btuh
            / 1000,
            "out.params.size_heat_pump_backup_primary..kbtu_per_hr": self.backup_capacity_btuh
            / 1000,
        }
        return pd.DataFrame(
            {name: value.detach().cpu().numpy() for name, value in values.items()}, index=index
        )


@dataclass(frozen=True)
class SizingInputs:
    values: Tensor  # [B,P], typed scalar preparation
    windows: Tensor  # [B,S,5]: area, depth, shade top/bottom, facade index
    geometry: Tensor  # [B,4,3]: gross exterior conditioned wall, windows, doors
    names: tuple[str, ...]
    constants: dict[str, Tensor]  # small release-specific tables on same device

    @classmethod
    def from_rows(cls, rows: pd.DataFrame, *, device: str = "cpu") -> SizingInputs:
        supported = coverage(rows)
        if not supported["supported"].to_numpy().all():
            bad = {
                c: int((~supported[c]).sum())
                for c in supported
                if c != "supported" and not supported[c].to_numpy().all()
            }
            raise ValueError(f"Unsupported sizing branches: {bad}")
        g = GeometryBatch.from_rows(rows)
        p: dict[str, np.ndarray] = {}
        p.update(heat_pumps.prepare(rows, tables()["options"]))

        def number(name: str, column: str, field: str, default: str | None = None) -> None:
            p[name] = mapped(rows, column, field, default).to_numpy(dtype=float)

        p["cfa"] = g.cfa
        p["footprint"] = np.round(g.foundation_area, 1)
        p["floors"] = g.floors.astype(float)
        p["infiltration_volume"] = g.cfa * 8 + np.where(g.foundation == 6, g.foundation_area * 4, 0)
        # HPXML inferred height subtracts the rounded crawl slab volume, then
        # includes exposed conditioned foundation walls and the assumed 9-in rim.
        p["infiltration_height"] = (
            g.floors
            * (p["infiltration_volume"] - np.where(g.foundation == 6, p["footprint"] * 4, 0))
            / g.cfa
        )
        p["infiltration_height"] += np.where(
            np.isin(g.foundation, [3, 6]), 1 + (g.rim_height > 0) * 0.75, 0
        )
        p["vent_type"] = (
            source(rows, "in.mechanical_ventilation")
            .map({"None": 0, "Exhaust": 1, "Supply": 2, "HRV, 60%": 3, "ERV, 72%": 4})
            .to_numpy(float)
        )
        number(
            "vent_sre", "in.mechanical_ventilation", "mech_vent_sensible_recovery_efficiency", "0"
        )
        number("vent_tre", "in.mechanical_ventilation", "mech_vent_total_recovery_efficiency", "0")
        stories = source(rows, "in.geometry_stories").to_numpy(dtype=float)
        level = source(rows, "in.geometry_building_level_mf").to_numpy()
        p["estimated_story"] = np.where(
            g.dwelling_type == 2,
            np.where(
                level == "Middle", (stories - 1) / 2 + 1, np.where(level == "Top", stories, 1)
            ),
            1,
        )
        p["estimated_story"] += np.where(
            (g.foundation == 1) & np.isin(g.dwelling_type, [1, 2]), 0.25 / g.floors, 0.0
        )
        number("floor_r", "in.insulation_floor", "floor_over_foundation_assembly_r")
        unconditioned = np.isin(g.foundation, [2, 4, 5])
        p["floor_r"] = np.where((g.foundation == 1) | unconditioned, p["floor_r"], 1.0)
        p["floor_area"] = np.where(g.foundation == 1, p["footprint"], 0.0)
        p["foundation"] = g.foundation.astype(float)
        p["foundation_height"] = g.foundation_height
        p["foundation_short_side"] = np.min(
            np.floor(g.lengths * np.maximum(g.foundation_height[:, None], 1) * 10 + 0.5)
            / 10
            / np.maximum(g.foundation_height[:, None], 1),
            axis=1,
        )
        p["foundation_floor_area"] = np.where(unconditioned, p["footprint"], 0.0)
        p["foundation_perimeter"] = (
            np.floor((g.first_floor_exterior_lengths * ~g.shared).sum(1) * 10 + 0.5) / 10
        )
        p["foundation_wall_area"] = (
            np.floor(g.lengths * g.foundation_height[:, None] * 10 + 0.5) / 10 * ~g.shared
        ).sum(1)
        p["foundation_rim_area"] = (
            np.floor(g.lengths * g.rim_height[:, None] * 10 + 0.5) / 10 * ~g.shared
        ).sum(1)
        number(
            "foundation_insulation_r",
            "in.insulation_foundation_wall",
            "foundation_wall_insulation_r",
        )
        number("rim_exterior_r", "in.insulation_rim_joist", "rim_joist_continuous_exterior_r")
        number("rim_interior_r", "in.insulation_rim_joist", "rim_joist_continuous_interior_r")
        number("rim_assembly_r", "in.insulation_rim_joist", "rim_joist_assembly_interior_r")
        p["rim_r"] = (
            mapped(rows, "in.geometry_wall_exterior_finish", "exterior_finish_r").to_numpy(
                dtype=float
            )
            + p.pop("rim_exterior_r")
            + np.where(
                p["rim_interior_r"] > 0, (p["rim_interior_r"] + 2.5 + p["rim_assembly_r"]) / 2, 2.5
            )
        )
        p.pop("rim_interior_r")
        p.pop("rim_assembly_r")
        p["fireplace"] = source(rows, "in.misc_gas_fireplace").ne("None").to_numpy(dtype=float)
        number(
            "heat_factor",
            "in.hvac_heating_autosizing_factor",
            "heating_system_heating_autosizing_factor",
            "1",
        )
        number(
            "cool_factor",
            "in.hvac_cooling_autosizing_factor",
            "cooling_system_cooling_autosizing_factor",
            "1",
        )
        number("roof_r", "in.insulation_roof", "roof_assembly_r")
        number("ceiling_r", "in.insulation_ceiling", "ceiling_assembly_r")
        p["ceiling_r"] = np.where(np.isin(g.attic, [1, 2]), p["ceiling_r"], 1.0)
        p["attic_roof_area"] = g.roof_area
        p["attic_gable_area"] = (np.floor(g.gable_area * 10 + 0.5) / 10 * ~g.shared).sum(1)
        p["roof_area"] = np.where(
            g.attic == 0,
            np.round(g.top_floor_area, 1),
            np.where(g.attic == 4, p["attic_roof_area"], 0),
        )
        p["ceiling_area"] = np.where(np.isin(g.attic, [1, 2]), np.round(g.top_floor_area, 1), 0)
        p["attic_volume_floor_area"] = p["ceiling_area"] + np.where(
            g.regular_floors == 1, g.garage_width * 24, 0
        )
        p["garage_wall_area"] = (
            np.floor(g.garage_width * 8 * 10 + 0.5) / 10
            + np.floor(g.garage_inside_depth * 8 * 10 + 0.5) / 10
        )
        p["garage_under_conditioned"] = (g.floors > 1).astype(float)
        p["garage_floor_area"] = np.where(g.floors > 1, g.garage_width * 24, 0)
        number("garage_floor_r", "in.insulation_floor", "floor_over_garage_assembly_r")
        p["garage_floor_r"] = np.where(p["garage_floor_area"] > 0, p["garage_floor_r"], 1)
        p["slab_perimeter"] = np.where(g.foundation == 0, p["foundation_perimeter"], 0)
        p["ground_k"] = source(rows, "in.ground_thermal_conductivity").to_numpy(dtype=float)
        for name, field in (
            ("slab_under_width", "slab_under_insulation_width"),
            ("slab_under_r", "slab_under_insulation_r"),
            ("slab_perimeter_depth", "slab_perimeter_insulation_depth"),
            ("slab_perimeter_r", "slab_perimeter_insulation_r"),
        ):
            number(name, "in.insulation_slab", field)
        roof_type = mapped(rows, "in.roof_material", "roof_material_type")
        roof_color = mapped(rows, "in.roof_material", "roof_color")
        tile = roof_type.eq("slate or tile shingles").to_numpy()
        wood = roof_type.eq("wood shingles or shakes").to_numpy()
        asphalt = roof_type.eq("asphalt or fiberglass shingles").to_numpy()
        dark = roof_color.isin(["dark", "medium dark"]).to_numpy()
        reflective = roof_color.eq("reflective").to_numpy()
        p["roof_multiplier"] = np.where(
            dark,
            np.where(tile | wood, 0.83, 1.0),
            np.where(reflective, np.where(asphalt | wood, 0.83, 0.65), np.where(tile, 0.65, 0.83)),
        )
        barrier = (
            mapped(rows, "in.radiant_barrier", "radiant_barrier_attic_location")
            .ne("none")
            .to_numpy()
        )
        attic_base = np.where(
            asphalt,
            np.where(dark, 130.0, 120.0),
            np.where(
                wood,
                120.0,
                np.where(
                    tile,
                    np.where(dark, 110.0, np.where(reflective, 95.0, 105.0)),
                    np.where(dark, 130.0, np.where(reflective, 95.0, 120.0)),
                ),
            ),
        )
        attic_base = np.where(
            barrier,
            np.where(
                tile,
                np.where(reflective, 95.0, np.where(dark, 105.0, 100.0)),
                np.where(reflective & ~asphalt & ~wood, 95.0, attic_base - 10),
            ),
            attic_base,
        )
        p["attic_temperature"] = np.where(g.attic == 2, np.where(barrier, 130.0, 150.0), attic_base)
        p["vented_encapsulated"] = ((g.attic == 1) & (p["ceiling_r"] < p["roof_r"])).astype(float)
        p["unvented_encapsulated"] = ((g.attic == 2) & (p["ceiling_r"] < p["roof_r"])).astype(float)
        number("bedrooms", "in.bedrooms", "geometry_unit_num_bedrooms")
        number("occupants", "in.occupants", "geometry_unit_num_occupants")
        refrigerated = sum(
            source(rows, column).ne("None").to_numpy(dtype=int)
            for column in ("in.refrigerator", "in.misc_extra_refrigerator", "in.misc_freezer")
        )
        p["internal_base"] = np.where(refrigerated > 1, 3600.0, 2400.0)
        p["heat_present"] = (
            source(rows, "in.hvac_heating_type_and_fuel").ne("None").to_numpy(dtype=float)
        )
        p["cool_present"] = source(rows, "in.hvac_cooling_type").ne("None").to_numpy(dtype=float)
        number("orientation", "in.orientation", "geometry_unit_orientation")
        number("wall_r", "in.insulation_wall", "wall_assembly_r")
        number("continuous_r", "in.insulation_wall", "wall_continuous_exterior_r", "0")
        number("finish_r", "in.geometry_wall_exterior_finish", "exterior_finish_r")
        p["wall_r"] += p.pop("continuous_r") + p.pop("finish_r")
        p["wall_kind"] = (
            mapped(rows, "in.insulation_wall", "wall_type").map(WALL_TYPES).to_numpy(dtype=float)
        )
        p["brick"] = (
            mapped(rows, "in.geometry_wall_exterior_finish", "wall_siding_type")
            .eq("brick veneer")
            .to_numpy(dtype=float)
        )
        colors = mapped(rows, "in.geometry_wall_exterior_finish", "wall_color")
        p["wall_multiplier"] = colors.map(
            {"light": 0.65, "medium": 0.83, "medium dark": 1.0, "dark": 1.0}
        ).to_numpy(dtype=float)
        number("window_u", "in.windows", "window_ufactor")
        number("window_shgc", "in.windows", "window_shgc")
        storm = mapped(rows, "in.windows", "window_storm_type", "none")
        if ((storm != "none").to_numpy() & (p["window_u"] < 0.45)).any():
            raise ValueError("Storm-window base U-factor must be at least 0.45")
        if not storm.isin(["none", "clear", "low-e"]).all():
            raise ValueError("Unsupported storm glazing")
        clear, low_e = storm.eq("clear").to_numpy(), storm.eq("low-e").to_numpy()
        p["window_u"] = np.where(
            clear,
            0.3565 * p["window_u"] + 0.1533,
            np.where(low_e, 0.234 * p["window_u"] + 0.1532, p["window_u"]),
        )
        p["window_shgc"] *= np.where(clear, 0.9, np.where(low_e, 0.8, 1.0))
        # These authoritative option mappings also catch stale derived type labels
        # when a counterfactual edits efficiency/system options inconsistently.
        heating_type = mapped(rows, "in.hvac_heating_efficiency", "heating_system_type", "none")
        heating_type = heating_type.replace(
            {"Shared Boiler w/ Baseboard": "Boiler", "Shared Boiler w/ Ductless Fan Coil": "Boiler"}
        )
        cooling_type = mapped(rows, "in.hvac_cooling_efficiency", "cooling_system_type", "none")
        if not heating_type.isin(
            ["none", "ElectricResistance", "WallFurnace", "FloorFurnace", "Boiler", "Furnace"]
        ).all():
            raise ValueError("Unsupported authoritative heating-system option")
        if not cooling_type.isin(
            [
                "none",
                "room air conditioner",
                "central air conditioner",
                "mini-split",
                "evaporative cooler",
            ]
        ).all():
            raise ValueError("Unsupported authoritative cooling-system option")
        hp = p["hp"] > 0
        if not np.array_equal(
            heating_type.ne("none") | hp, p["heat_present"] > 0
        ) or not np.array_equal(cooling_type.ne("none") | hp, p["cool_present"] > 0):
            raise ValueError("System type labels and equipment options disagree")
        p["central"] = (
            cooling_type.eq("central air conditioner").to_numpy(dtype=float) + p["hp_ducted"]
        )
        p["mini_ac"] = cooling_type.eq("mini-split").to_numpy(dtype=float)
        p["evaporative"] = cooling_type.eq("evaporative cooler").to_numpy(dtype=float)
        p["furnace"] = heating_type.eq("Furnace").to_numpy(dtype=float) + p["hp_ducted"]
        p["heat_supply_delta"] = np.where(hp, 35.0, 50.0)
        p["heat_factor"] = np.where(hp, 1, p["heat_factor"])
        p["cool_factor"] = np.where(hp, 1, p["cool_factor"])
        compressor = mapped(
            rows, "in.hvac_cooling_efficiency", "cooling_system_cooling_compressor_type", "auto"
        )
        p["compressor"] = compressor.map(
            {"auto": 0.0, "single stage": 0.0, "two stage": 1.0, "variable speed": 2.0}
        ).to_numpy(dtype=float)
        p["compressor"] = np.where(hp, p["hp_compressor"], p["compressor"])
        number(
            "actual_flow",
            "in.hvac_system_single_speed_ac_airflow",
            "cooling_system_actual_cfm_per_ton",
            "400",
        )
        number(
            "rated_flow",
            "in.hvac_system_single_speed_ac_airflow",
            "cooling_system_rated_cfm_per_ton",
            "400",
        )
        p["flow_defect"] = (p.pop("actual_flow") - p["rated_flow"]) / p.pop("rated_flow")
        number(
            "charge",
            "in.hvac_system_single_speed_ac_charge",
            "cooling_system_frac_manufacturer_charge",
            "1",
        )
        p["charge"] -= 1
        expected_cooling = cooling_type.map(
            {
                "none": "None",
                "room air conditioner": "Room AC",
                "central air conditioner": "Central AC",
                "mini-split": "Central AC",
                "evaporative cooler": "Evaporative or Swamp Cooler",
            }
        )
        expected_cooling = expected_cooling.where(
            ~hp, np.where(p["hp_ducted"] > 0, "Ducted Heat Pump", "Non-Ducted Heat Pump")
        )
        if not expected_cooling.equals(source(rows, "in.hvac_cooling_type")):
            raise ValueError("Cooling family label disagrees with authoritative efficiency option")
        p["duct_attic"] = (
            source(rows, "in.duct_location").eq("Attic").to_numpy() & np.isin(g.attic, [1, 2])
        ).astype(float)
        p["duct_foundation"] = (
            source(rows, "in.duct_location").isin(["Unheated Basement", "Crawlspace"]).to_numpy()
            & unconditioned
        ).astype(float)
        p["duct_garage"] = source(rows, "in.duct_location").eq("Garage").to_numpy(dtype=float)
        for side, diameter, rectangular, fraction in (
            ("s", 6.0, 0.25, 0.27),
            ("r", 14.0, 1.0, 0.05),
        ):
            field = "supply" if side == "s" else "return"
            number(
                "duct_leak_" + side,
                "in.duct_leakage_and_insulation",
                f"ducts_{field}_leakage_to_outside_value",
            )
            number(
                "duct_r_" + side, "in.duct_leakage_and_insulation", f"ducts_{field}_insulation_r"
            )
            nominal = p.pop("duct_r_" + side)
            thickness = nominal / 2.8
            r_round = (
                0.3429 * diameter**0.1974
                + 2.8 * (diameter / 2) * np.log(1 + 2 * thickness / diameter)
                + 0.667 * diameter / (diameter + 2 * thickness)
            )
            effective = 1 / (rectangular / (0.333 + nominal + 0.667) + (1 - rectangular) / r_round)
            effective = np.where(nominal <= 0, 1.7, np.floor(effective * 100 + 0.5) / 100)
            p["duct_ua_" + side] = (
                fraction
                * p["cfa"]
                * (p["duct_attic"] + p["duct_foundation"] + p["duct_garage"])
                / effective
            )
            total_floors = g.floors + (g.foundation == 3)
            primary = np.where(p["duct_attic"] > 0, total_floors, g.floors)
            p["duct_ua_" + side] *= np.where(primary > 1, 0.75, 1.0)
            if side == "r":
                p["duct_ua_" + side] *= np.minimum(total_floors, 5)
        p["duct_regain"] = 0.1 * p["duct_attic"] + 0.05 * p["duct_garage"]
        floor_insulated = p["floor_r"] > 4
        # Source regain uses the harmonic average of nominal insulation across
        # all connected foundation walls, including uninsulated shared walls.
        wall_insulated = (p["foundation_insulation_r"] > 4) & ~g.shared.any(axis=1)
        regain = np.where(
            g.foundation == 2,
            np.where(floor_insulated, 0.30, np.where(wall_insulated, 0.75, 0.50)),
            np.where(
                g.foundation == 4,
                np.where(
                    floor_insulated,
                    np.where(wall_insulated, 0.17, 0.12),
                    np.where(wall_insulated, 0.66, 0.50),
                ),
                np.where(
                    floor_insulated,
                    np.where(wall_insulated, 0.30, 0.16),
                    np.where(wall_insulated, 0.76, 0.60),
                ),
            ),
        )
        p["duct_regain"] += p["duct_foundation"] * regain
        number("shade", "in.interior_shading", "window_interior_shading_summer")
        number("door_r", "in.doors", "door_rvalue")
        number("ach50", "in.infiltration", "air_leakage_value")
        number(
            "cool_fraction",
            "in.hvac_cooling_partial_space_conditioning",
            "cooling_system_fraction_cool_load_served",
            "0",
        )
        p["heat_fraction"] = p["heat_present"] * p["hp_heat_fraction"]
        p["cool_fraction"] = np.where(hp, p["hp_cool_fraction"], p["cool_fraction"])
        secondary_type = mapped(
            rows, "in.hvac_secondary_heating_efficiency", "heating_system_2_type", "none"
        )
        if not secondary_type.isin(
            [
                "none",
                "ElectricResistance",
                "SpaceHeater",
                "Fireplace",
                "Boiler",
                "Furnace",
                "WallFurnace",
            ]
        ).all():
            raise ValueError("Unsupported secondary heating efficiency")
        expected_secondary = secondary_type.map(
            {"none": "None", "Furnace": "Ducted Heating"}
        ).fillna("Non-Ducted Heating")
        if not expected_secondary.equals(source(rows, "in.hvac_secondary_heating_type")):
            raise ValueError("Secondary heating type and efficiency disagree")
        if (secondary_type.ne("none").to_numpy() & (p["heat_present"] == 0)).any():
            raise ValueError("Secondary heat requires a primary heating system, as upstream does")
        number(
            "secondary_fraction",
            "in.hvac_secondary_heating_partial_space_conditioning",
            "heating_system_2_fraction_heat_load_served",
            "0",
        )
        p["secondary_fraction"] *= secondary_type.ne("none").to_numpy()
        p["secondary_furnace"] = secondary_type.eq("Furnace").to_numpy(float)
        p["fireplace"] = np.maximum(p["fireplace"], secondary_type.eq("Fireplace").to_numpy(float))
        p["heat_fraction"] = np.minimum(p["heat_fraction"], 1 - p["secondary_fraction"])
        distribution_fraction = np.maximum(
            np.maximum(
                p["furnace"] * p["heat_fraction"], p["secondary_furnace"] * p["secondary_fraction"]
            ),
            p["central"] * p["cool_fraction"],
        )
        distribution_present = (p["furnace"] + p["secondary_furnace"] + p["central"]) > 0
        if (distribution_present & (distribution_fraction <= 0)).any():
            raise ValueError("Air distribution requires positive conditioned floor area served")
        for side in ("s", "r"):
            p["duct_ua_" + side] *= distribution_fraction

        geometry, windows, wall = prepare_windows(g, rows, tables()["options"])
        conditioned_foundation = np.isin(g.foundation, [3, 6])
        foundation_boundary = (
            np.floor(g.lengths * g.foundation_height[:, None] * 10 + 0.5)
            + np.floor(g.lengths * g.rim_height[:, None] * 10 + 0.5)
        ) / 10
        foundation_boundary = np.where(conditioned_foundation[:, None], foundation_boundary, 0)
        p["a_ext"] = (
            np.floor(
                (
                    (
                        ((wall + foundation_boundary) * ~g.shared).sum(1)
                        + p["footprint"] * (g.foundation != 7)
                        + np.where(g.attic == 4, p["roof_area"], p["footprint"] * (g.attic != 3))
                    )
                    / (
                        (wall + foundation_boundary).sum(1)
                        + p["footprint"]
                        + np.where(g.attic == 4, p["roof_area"], p["footprint"])
                    )
                )
                * 1e5
                + 0.5
            )
            / 1e5
        )
        p["a_ext"] = np.where(np.isin(g.dwelling_type, [0, 3]), 1.0, p["a_ext"])
        values = np.stack(list(p.values()), axis=1)
        if not np.isfinite(values).all() or not np.isfinite(geometry).all():
            raise ValueError("Nonfinite preparation inputs")
        if (p["wall_r"] <= 0).any() or (p["door_r"] <= 0).any() or (p["window_u"] <= 0).any():
            raise ValueError("Positive envelope R/U values required")
        if any((p[name] <= 0).any() for name in ("roof_r", "ceiling_r", "floor_r", "ground_k")):
            raise ValueError(
                "Positive roof/ceiling/floor R-values and ground conductivity required"
            )
        if (p["ach50"] < 0).any() or (p["bedrooms"] < 0).any() or (p["occupants"] < 0).any():
            raise ValueError("Nonnegative leakage and occupant counts required")
        constants = {
            k: torch.tensor(v, dtype=torch.float32, device=device)
            for k, v in tables()["manual_j"].items()
        }
        return cls(
            torch.tensor(values, dtype=torch.float32, device=device),
            torch.tensor(windows, dtype=torch.float32, device=device),
            torch.tensor(geometry, dtype=torch.float32, device=device),
            tuple(p),
            constants,
        )

    def calculate(self, climate: SizingClimate, climate_rows: Tensor) -> SizingResult:
        if climate_rows.shape != (len(self.values),) or climate_rows.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Provide one integer sizing climate index per building")
        if climate_rows.device != self.values.device or climate.values.device != self.values.device:
            raise ValueError("Building and climate tensors must share a device")
        if ((climate_rows < 0) | (climate_rows >= len(climate.values))).any():
            raise ValueError("Sizing climate index outside climate bank")
        if climate.values.dtype != self.values.dtype:
            raise ValueError("Sizing requires float32 building and climate tensors")
        result = self._calculate(climate, climate_rows)
        assert isinstance(result, SizingResult)
        if not torch.isfinite(result.capacities_btuh).all() or (result.capacities_btuh < 0).any():
            raise ValueError("Sizing produced nonfinite or negative capacities")
        return result

    def _calculate(
        self, climate: SizingClimate, climate_rows: Tensor, *, heat_only: bool = False
    ) -> SizingResult | Tensor:
        """All arithmetic is batched; loops below enumerate fixed fields only."""
        if climate_rows.shape != (len(self.values),) or climate_rows.dtype != torch.int64:
            raise ValueError("Provide int64 climate row indices [B]")
        if climate.values.device != self.values.device or climate_rows.device != self.values.device:
            raise ValueError("Building and climate tensors must share a device")
        p = {n: self.values[:, i] for i, n in enumerate(self.names)}
        c = climate.values[climate_rows]
        lat, elev, heat_f, cool_f, dr, grains, wetbulb, pressure = c.unbind(1)
        htd, ctd = (70 - heat_f).clamp_min(0), (cool_f - 75).clamp_min(0)
        acf = 1 - 0.0000308 * elev
        wall, window, door = self.geometry.unbind(-1)
        window_area, depth, shade_top, shade_bottom, facade = self.windows.unbind(-1)
        net = wall - window - door
        u = 1 / p["wall_r"]
        base = wall_cltd_base(u, p["wall_kind"], p["brick"]) * p["wall_multiplier"]
        adjustment = u.new_tensor([4.0, 0.0, -5.0])[dr.long()]
        cltd = torch.where(
            ctd >= 10,
            base + (cool_f - 95 + adjustment),
            (base + (ctd - 20 - adjustment)).clamp_min(0),
        )
        # Native computes each surface's heat-transfer multiplier before area.
        heat_wall = (net * (u * htd)[:, None]).sum(1)
        cool_wall = (net * (u * cltd)[:, None]).sum(1)
        foundation_heat, foundation_cool, foundation_slab = conditioned_loads(
            p, htd, ctd, cool_f, adjustment
        )
        heat_wall = heat_wall + foundation_heat
        cool_wall = cool_wall + foundation_cool
        garage_heat = heat_f + 5 * p["garage_under_conditioned"]
        garage_cool = (
            cool_f
            + u.new_tensor([22.0, 17.0, 12.0])[dr.long()]
            - 11 * p["garage_under_conditioned"]
        )
        garage_wall_ua = p["garage_wall_area"] / p["wall_r"]
        heat_wall = heat_wall + garage_wall_ua * (70 - garage_heat)
        cool_wall = cool_wall + garage_wall_ua * (garage_cool - 75)
        heat_door = door.sum(1) / p["door_r"] * htd
        cool_door = door.sum(1) / p["door_r"] * (ctd + u.new_tensor([15.0, 11.0, 6.0])[dr.long()])
        heat_window = window.sum(1) * p["window_u"] * htd
        # Solar factors: interpolate climate latitude, then index facade azimuths.
        azimuth = torch.remainder(
            p["orientation"][:, None] + u.new_tensor([0.0, 180.0, 90.0, 270.0]) - 180, 360
        )
        direction = round_source(azimuth / 45).long().gather(1, facade.long())
        b = torch.arange(len(u), device=u.device)[:, None]

        def interpolate(name: str, latitude_name: str) -> Tensor:
            axis = self.constants[latitude_name]
            table = self.constants[name]
            x = lat.clamp(axis[0], axis[-1])
            i = (torch.searchsorted(axis, x, right=True) - 1).clamp(0, len(axis) - 2)
            f = (x - axis[i]) / (axis[i + 1] - axis[i])
            lo, hi = table[:, i].movedim(1, 0), table[:, i + 1].movedim(1, 0)
            shape = (len(u),) + (1,) * (lo.ndim - 1)
            return lo + (hi - lo) * f.reshape(shape)

        psf = interpolate("psf", "psf_lats")
        avg_slm = interpolate("slm_avg", "alm_avg_lats")
        hour_slm = interpolate("slm_hr", "slm_hr_lats")
        slm = torch.cat([avg_slm[..., None], hour_slm.repeat_interleave(3, dim=-1)], -1)
        # [B,4,13]: first ALP, then the 12 hourly AFL calculations.
        no_shade = torch.cat(
            [self.constants["clf_avg_nois"][:, None], self.constants["clf_hr_nois"][:, :12]], 1
        )
        has_shade = torch.cat(
            [self.constants["clf_avg_is"][:, None], self.constants["clf_hr_is"][:, :12]], 1
        )
        clf = torch.where((p["shade"] < 1)[:, None, None], has_shade[None], no_shade[None])
        hourly_dt = torch.cat(
            [ctd[:, None], ctd[:, None] + self.constants["hta"][dr.long(), :12]], 1
        )
        solar_scale = p["window_shgc"] * p["shade"] / 0.87
        htm = (
            psf[..., None] * clf * solar_scale[:, None, None]
            + p["window_u"][:, None, None] * hourly_dt[:, None, :]
        )
        direct = htm[b, direction]
        north = htm[:, 4, :][:, None, :]
        shaded = (
            (slm[b, direction] * depth[..., None] - shade_top[..., None])
            / (shade_bottom - shade_top).clamp_min(1e-9)[..., None]
        ).clamp(0, 1)
        shaded = torch.where(depth[..., None] > 0, shaded, 0.0)
        window_load = ((direct * (1 - shaded) + north * shaded) * window_area[..., None]).sum(1)
        cool_window, hourly = window_load[:, 0], window_load[:, 1:]
        excursion = (hourly.max(1).values - 1.3 * hourly.mean(1)).clamp_min(0)
        # Blower-door method, unit-total ACH50, 8-ft unit, normal/suburban class 4.
        sla = p["ach50"] * 0.283316 * 4**0.65 / (50**0.65 * 60 * 144 / 8)
        ela_in2 = sla * p["infiltration_volume"] / 8 * p["a_ext"] * 144
        estimated_story = p["estimated_story"]
        wind_scale = estimated_story**0.22
        cfm_heat = (
            ela_in2
            * (
                0.015 * p["floors"] * htd + 0.00384 * p["floors"] ** 0.4 * (15 * wind_scale) ** 2
            ).sqrt()
        )
        cfm_cool = (
            ela_in2
            * (
                0.015 * p["floors"] * ctd + 0.00384 * p["floors"] ** 0.4 * (7.5 * wind_scale) ** 2
            ).sqrt()
        )
        cfm_heat = cfm_heat + 20 * p["fireplace"]
        heat_vent = torch.zeros_like(cfm_heat)
        sens_vent, lat_vent = heat_vent.clone(), heat_vent.clone()
        if (p["vent_type"] > 0).any():
            if climate.ventilation_wsf is None:
                raise ValueError("Mechanical ventilation requires annual weather shielding factors")
            cfm_heat, cfm_cool, vh, vs, vl = ventilation.airflows(
                p, climate.ventilation_wsf[climate_rows], cfm_heat, cfm_cool
            )
            heat_vent, sens_vent, lat_vent = (
                1.1 * acf * vh * htd,
                1.1 * acf * vs * ctd,
                0.68 * acf * vl * grains,
            )
        heat_infil = 1.1 * acf * cfm_heat * htd
        cool_infil = 1.1 * acf * cfm_cool * ctd
        latent_infil = 0.68 * acf * cfm_cool * grains
        people = torch.maximum(p["bedrooms"] + 1, p["occupants"])
        internal_sensible = p["internal_base"] + 230 * people
        internal_latent = 200 * people
        attic_heat, attic_cool = attic_temperatures(
            p,
            heat_f,
            cool_f,
            adjustment,
            None
            if climate.foundation_values is None
            else climate.foundation_values[climate_rows, 2],
        )
        heat_roof, cool_roof, heat_ceiling, cool_ceiling, heat_slab = horizontal_loads(
            p, htd, ctd, cool_f, adjustment, attic_heat, attic_cool
        )
        heat_slab = heat_slab + foundation_slab
        heating = (
            heat_window + heat_wall + heat_door + heat_infil + heat_roof + heat_ceiling + heat_slab
        )
        sensible = cool_window + cool_wall + cool_door + cool_infil + internal_sensible + excursion
        heat_floor = p["floor_area"] / p["floor_r"] * htd
        cool_floor = p["floor_area"] / p["floor_r"] * (ctd - 5 + adjustment)
        partition_heat, partition_cool = partition_floor_loads(p, htd, ctd)
        heat_floor = heat_floor + partition_heat
        cool_floor = cool_floor + partition_cool
        heat_floor = heat_floor + p["garage_floor_area"] / p["garage_floor_r"] * (70 - garage_heat)
        cool_floor = cool_floor + p["garage_floor_area"] / p["garage_floor_r"] * (garage_cool - 75)
        heating = heating + heat_floor + heat_vent
        sensible = sensible + cool_roof + cool_ceiling + cool_floor + sens_vent
        latent = latent_infil + internal_latent + lat_vent
        shr = (sensible / (sensible + latent)).clamp_max(1)
        supply_delta = 75 - (54 + 80 * (shr - 0.8).clamp(0, 0.05))
        heat_duct = torch.zeros_like(heating)
        secondary_duct = torch.zeros_like(heating)
        sens_duct = torch.zeros_like(heating)
        lat_duct = torch.zeros_like(heating)
        needs_duct = ((p["central"] > 0) | (p["furnace"] > 0) | (p["secondary_furnace"] > 0)) & (
            (p["duct_attic"] > 0)
            | (p["duct_foundation"] > 0)
            | (p["duct_garage"] > 0)
            | (p["duct_leak_s"] > 0)
            | (p["duct_leak_r"] > 0)
        )
        if needs_duct.any():
            if climate.duct_values is None:
                raise ValueError(
                    "Duct sizing requires prepared humidity/enthalpy/density climate facts"
                )
            ambient_cool = torch.where(p["duct_attic"] > 0, attic_cool, cool_f)
            ambient_heat = torch.where(p["duct_attic"] > 0, attic_heat, heat_f)
            ambient_heat = torch.where(p["duct_garage"] > 0, garage_heat, ambient_heat)
            ambient_cool = torch.where(p["duct_garage"] > 0, garage_cool, ambient_cool)
            if ((p["duct_foundation"] > 0) & needs_duct).any():
                if climate.foundation_values is None:
                    raise ValueError(
                        "Foundation ducts require ground/density/ventilation climate facts"
                    )
                foundation_heat, foundation_cool = design_temperatures(
                    p, heat_f, cool_f, climate.foundation_values[climate_rows]
                )
                ambient_heat = torch.where(p["duct_foundation"] > 0, foundation_heat, ambient_heat)
                ambient_cool = torch.where(p["duct_foundation"] > 0, foundation_cool, ambient_cool)
            dh, ds, dl = duct_loads(
                (heating * p["furnace"] * p["heat_fraction"])[needs_duct],
                (sensible * p["central"] * p["cool_fraction"])[needs_duct],
                (latent * p["central"] * p["cool_fraction"])[needs_duct],
                supply_delta[needs_duct],
                acf[needs_duct],
                grains[needs_duct],
                ambient_heat[needs_duct],
                ambient_cool[needs_duct],
                {n: v[needs_duct] for n, v in p.items()},
                climate.duct_values[climate_rows][needs_duct],
            )
            heat_duct[needs_duct], sens_duct[needs_duct], lat_duct[needs_duct] = dh, ds, dl
            secondary = needs_duct & (p["secondary_furnace"] > 0) & (p["secondary_fraction"] > 0)
            if secondary.any():
                parameters = {n: v[secondary] for n, v in p.items()}
                parameters["heat_supply_delta"] = torch.full_like(
                    parameters["heat_supply_delta"], 50
                )
                zero = torch.zeros_like(heating[secondary])
                secondary_duct[secondary], _, _ = duct_loads(
                    (heating * p["secondary_fraction"])[secondary],
                    zero,
                    zero,
                    supply_delta[secondary],
                    acf[secondary],
                    grains[secondary],
                    ambient_heat[secondary],
                    ambient_cool[secondary],
                    parameters,
                    climate.duct_values[climate_rows][secondary],
                )
        served_heating = heating * p["heat_fraction"] + heat_duct
        secondary_capacity = heating * p["secondary_fraction"] + secondary_duct
        heat_duct = heat_duct + secondary_duct
        heating = heating + heat_duct
        if heat_only:
            return served_heating
        # Room AC single-speed capacity-temperature curve; gross == net for room AC.
        curve = (
            3.68637657
            - 0.098352478 * wetbulb
            + 0.000956357 * wetbulb**2
            + 0.005838141 * cool_f
            - 0.0000127 * cool_f**2
            - 0.000131702 * wetbulb * cool_f
        )
        cooling_capacity = (sensible + latent) * p["cool_fraction"] / curve
        cooling_capacity = torch.where(
            p["evaporative"] > 0, (sensible + latent) * p["cool_fraction"], cooling_capacity
        )
        mini = p["mini_ac"] > 0
        if mini.any():
            variable = (
                curve
                / single_curve(torch.full_like(wetbulb, 67), cool_f)
                * (1 + (1 - 1.033) / (95 - 82) * (cool_f - 95))
            )
            cap = (sensible + latent)[mini] * p["cool_fraction"][mini] / variable[mini]
            scale = cooling_fault_scale(
                cap,
                cap * 400 / 12000,
                cool_f[mini],
                p["compressor"][mini],
                p["charge"][mini],
                p["flow_defect"][mini],
            )
            cooling_capacity[mini] = cap * scale
        central = (p["central"] > 0) & (p["cool_fraction"] > 0) & (p["hp"] == 0)
        if central.any():

            def selected(x: Tensor) -> Tensor:
                return x[central]

            cap, _, _ = central_cooling(
                selected(sensible * p["cool_fraction"] + sens_duct),
                selected(latent * p["cool_fraction"] + lat_duct),
                selected(wetbulb),
                selected(cool_f),
                selected(pressure),
                selected(acf),
                selected(supply_delta),
                selected(p["compressor"]),
                selected(p["charge"]),
                selected(p["flow_defect"]),
            )
            cooling_capacity = cooling_capacity.clone()
            cooling_capacity[central] = cap
        capacities = torch.stack(
            [
                served_heating * p["heat_factor"],
                cooling_capacity * p["cool_present"] * p["cool_factor"],
                torch.zeros_like(heating),
            ],
            1,
        )
        hp = (p["hp"] > 0) & (p["hp_ground"] == 0)
        if hp.any():
            if climate.degree_day_ratio is None:
                raise ValueError("Heat pumps require shared HDD65F/CDD50F climate ratios")
            alternate = served_heating.clone()
            locked = hp & (p["hp_lockout"] > heat_f)
            if locked.any():
                selected_climate = c[locked].clone()
                selected_climate[:, 2] = p["hp_lockout"][locked]
                alternate_climate = SizingClimate(
                    selected_climate,
                    None
                    if climate.duct_values is None
                    else climate.duct_values[climate_rows][locked],
                    None
                    if climate.foundation_values is None
                    else climate.foundation_values[climate_rows][locked],
                    ventilation_wsf=None
                    if climate.ventilation_wsf is None
                    else climate.ventilation_wsf[climate_rows][locked],
                )
                sub = SizingInputs(
                    self.values[locked],
                    self.windows[locked],
                    self.geometry[locked],
                    self.names,
                    self.constants,
                )
                alternate_load = sub._calculate(
                    alternate_climate,
                    torch.arange(int(locked.sum()), device=c.device),
                    heat_only=True,
                )
                assert isinstance(alternate_load, Tensor)
                alternate[locked] = alternate_load
            capacities[hp] = heat_pumps.capacities(
                {n: v[hp] for n, v in p.items()},
                served_heating[hp],
                alternate[hp],
                (sensible * p["cool_fraction"] + sens_duct)[hp],
                (latent * p["cool_fraction"] + lat_duct)[hp],
                wetbulb[hp],
                cool_f[hp],
                heat_f[hp],
                pressure[hp],
                acf[hp],
                supply_delta[hp],
                climate.degree_day_ratio[climate_rows][hp],
            )
        ground = p["hp_ground"] > 0
        if ground.any():
            if climate.ground_water is None:
                raise ValueError(
                    "Ground-source heat pumps require shared entering water temperatures"
                )
            capacities[ground] = ground_source.capacities(
                {n: v[ground] for n, v in p.items()},
                served_heating[ground],
                (sensible * p["cool_fraction"] + sens_duct)[ground],
                (latent * p["cool_fraction"] + lat_duct)[ground],
                wetbulb[ground],
                cool_f[ground],
                heat_f[ground],
                pressure[ground],
                acf[ground],
                supply_delta[ground],
                climate.ground_water[climate_rows][ground],
            )
        components = torch.stack(
            [
                heat_window,
                heat_wall,
                heat_door,
                heat_infil,
                cool_window,
                cool_wall,
                cool_door,
                cool_infil,
                latent_infil,
                internal_sensible,
                internal_latent,
                excursion,
                heating,
                heat_roof,
                cool_roof,
                heat_ceiling,
                cool_ceiling,
                heat_slab,
                heat_duct,
                sens_duct,
                lat_duct,
                heat_floor,
                cool_floor,
                heat_vent,
                sens_vent,
                lat_vent,
            ],
            1,
        )
        capacities = round_source(capacities)
        capacities[:, 0] += round_source(secondary_capacity)
        return SizingResult(
            capacities,
            round_source(components),
            self.geometry[:, :, :3],
            round_source(hourly),
            round_source(secondary_capacity),
        )
