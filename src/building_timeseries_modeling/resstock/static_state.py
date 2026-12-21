"""Canonical source statuses and structural applicability, independent of upgrades."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd

STATUS_SUFFIX = "__status"
UNKNOWN_TOKENS = ("Not Available", "unknown", "Void")


def update_state(rows: pd.DataFrame, changes: Mapping[str, Any]) -> pd.DataFrame:
    """Edit canonical facts, invalidating dependent facts only on changed rows.

    This is a physical counterfactual, not an intervention/package interpreter.
    Explicit replacement facts win. We retain installed HVAC capacities for
    geometry/envelope edits; equipment replacement requires new size facts or
    leaves them unknown. No autosizing or surface geometry is invented.
    """
    result = rows.assign(**changes).copy(deep=True)
    roots = {name.removesuffix(STATUS_SUFFIX) for name in changes}
    for name in roots:
        if name in changes and name + STATUS_SUFFIX not in changes:
            result = result.drop(columns=[name + STATUS_SUFFIX], errors="ignore")

    changed: dict[str, pd.Series] = {}
    for name in roots:
        before, bs = _source(rows, name)
        after, ss = _source(result, name)
        equal = before.eq(after).fillna(False) | (before.isna() & after.isna())
        changed[name] = ~equal | bs.ne(ss)

    def any_changed(names) -> pd.Series:
        mask = pd.Series(False, index=result.index)
        for name in names:
            if name in changed:
                mask |= changed[name]
        return mask

    def invalidate(names, mask: pd.Series) -> None:
        for name in names:
            if name in result and name not in roots:
                value, status = _source(result, name)
                result[name] = value.mask(mask)
                result[name + STATUS_SUFFIX] = status.mask(mask, 2).astype(np.uint8)

    def derive(name: str, value: Any, mask: pd.Series) -> None:
        if name not in roots and mask.any():
            previous, status = _source(result, name)
            result[name] = previous.mask(mask, value)
            result[name + STATUS_SUFFIX] = status.mask(mask, 0).astype(np.uint8)

    geometric = any_changed(
        n
        for n in roots
        if n.startswith("in.geometry_")
        or n in {"in.window_areas", "in.door_area", "in.corridor", "in.eaves", "in.overhangs"}
    )
    dimensions = [
        n
        for n in result
        if n.startswith("out.params.")
        and ("area" in n or "perimeter" in n)
        and not n.endswith(STATUS_SUFFIX)
    ]
    invalidate(
        [
            *dimensions,
            "in.air_leakage_to_outside_ach50",
            "in.sqft..ft2",
            "in.geometry_space_combination",
        ],
        geometric,
    )
    invalidate(["in.air_leakage_to_outside_ach50"], any_changed(["in.infiltration"]))
    classifications = [f"in.geometry_building_type_{kind}" for kind in ("recs", "acs", "height")]
    unit_counts = [f"in.geometry_building_number_units_{kind}" for kind in ("mf", "sfa")]
    invalidate(
        [
            *classifications,
            *unit_counts,
            "in.geometry_building_level_mf",
            "in.geometry_building_horizontal_location_mf",
            "in.geometry_building_horizontal_location_sfa",
        ],
        any_changed([*classifications, *unit_counts]),
    )
    stories = ["in.geometry_stories", "in.geometry_stories_low_rise", "in.geometry_story_bin"]
    invalidate([*stories, "in.geometry_building_type_height"], any_changed(stories))
    invalidate(["in.geometry_wall_type"], any_changed(["in.insulation_wall"]))
    invalidate(["in.insulation_wall"], any_changed(["in.geometry_wall_type"]))
    invalidate(
        ["out.params.flow_rate_mechanical_ventilation..cfm"],
        any_changed(["in.mechanical_ventilation"]),
    )

    replacement = any_changed(
        [
            "in.hvac_heating_type",
            "in.hvac_heating_efficiency",
            "in.heating_fuel",
            "in.hvac_heating_type_and_fuel",
            "in.hvac_cooling_type",
            "in.hvac_cooling_efficiency",
        ]
    )
    invalidate(
        [
            n
            for n in result
            if not n.endswith(STATUS_SUFFIX)
            and (
                n.startswith(
                    ("in.hvac_system_", "in.hvac_shared_", "in.hvac_has_", "in.hvac_secondary_")
                )
                or n in {"in.duct_location", "in.duct_leakage_and_insulation"}
                or n.startswith("out.capacity.")
                or (n.startswith("out.params.size_") and "water_heater" not in n)
                or n == "in.hvac_detailed_performance_data"
                or n.startswith("out.params.hvac_geothermal_")
                or n == "out.params.duct_unconditioned_surface_area..ft2"
            )
        ],
        replacement,
    )
    for mode in ("heating", "cooling"):
        typ, efficiency = f"in.hvac_{mode}_type", f"in.hvac_{mode}_efficiency"
        system = any_changed(
            [typ, efficiency]
            + (["in.heating_fuel", "in.hvac_heating_type_and_fuel"] if mode == "heating" else [])
        )
        invalidate([typ, efficiency, f"in.hvac_{mode}_autosizing_factor"], system)
        # Explicit absence is enough to resolve the dependent efficiency option.
        derive(efficiency, "None", system & _source(result, typ)[0].eq("None"))
        derive(typ, "None", system & _source(result, efficiency)[0].eq("None"))
        if mode == "heating":
            invalidate(["in.heating_fuel", "in.hvac_heating_type_and_fuel"], system)
            heat = _source(result, efficiency)[0].astype("string")
            hp = system & heat.str.contains("ASHP|MSHP|GSHP", na=False)
            ductless = heat.str.startswith("MSHP,", na=False)
            hp_type = pd.Series("Ducted Heat Pump", index=result.index).mask(
                ductless, "Non-Ducted Heat Pump"
            )
            derive(typ, hp_type, hp)
            derive("in.heating_fuel", "Electricity", hp)
            # Heat-pump cooling shares the same physical machine and ratings.
            derive("in.hvac_cooling_type", hp_type, hp)
            derive("in.hvac_cooling_efficiency", hp_type, hp)
            old_cooling = _source(rows, "in.hvac_cooling_efficiency")[0]
            was_hp = old_cooling.isin(["Ducted Heat Pump", "Non-Ducted Heat Pump"])
            invalidate(
                ["in.hvac_cooling_type", "in.hvac_cooling_efficiency"], system & was_hp & ~hp
            )
    invalidate(
        [
            "out.params.size_heating_system_secondary..kbtu_per_hr",
            "out.capacity.heating..btu_per_hr",
        ],
        any_changed(n for n in roots if n.startswith("in.hvac_secondary_")),
    )
    for mode in ("heating", "cooling"):
        invalidate(
            [
                f"out.params.size_{mode}_system_primary..kbtu_per_hr",
                f"out.capacity.{mode}..btu_per_hr",
                "out.params.size_heat_pump_backup_primary..kbtu_per_hr",
                "out.capacity.heat_pump_backup..btu_per_hr",
            ],
            any_changed([f"in.hvac_{mode}_autosizing_factor"]),
        )
    invalidate(
        [
            "in.duct_location",
            "in.duct_leakage_and_insulation",
            "out.params.duct_unconditioned_surface_area..ft2",
        ],
        any_changed(["in.hvac_has_ducts"]),
    )
    invalidate(
        ["out.params.duct_unconditioned_surface_area..ft2"], any_changed(["in.duct_location"])
    )
    secondary = [
        f"in.hvac_secondary_heating_{part}"
        for part in ("type", "fuel", "efficiency", "partial_space_conditioning")
    ]
    invalidate(secondary, any_changed(secondary[:3]))
    water = any_changed(["in.water_heater_efficiency", "in.water_heater_fuel"])
    invalidate(
        ["out.params.size_water_heater..gal", "in.water_heater_efficiency", "in.water_heater_fuel"],
        water,
    )
    water_option = _source(result, "in.water_heater_efficiency")[0].astype("string")
    for prefix, fuel in (
        ("Electric", "Electricity"),
        ("Natural Gas", "Natural Gas"),
        ("Propane", "Propane"),
        ("Fuel Oil", "Fuel Oil"),
    ):
        derive("in.water_heater_fuel", fuel, water & water_option.str.startswith(prefix, na=False))
    return result


def _source(frame: pd.DataFrame, name: str) -> tuple[pd.Series, pd.Series]:
    value = (
        cast(pd.Series, frame[name]).astype(object)
        if name in frame
        else pd.Series(None, index=frame.index, dtype=object)
    )
    value = value.mask(value.isna() | value.isin(["", *UNKNOWN_TOKENS]))
    status = pd.Series(np.where(value.notna(), 0, 2), index=frame.index, dtype=np.uint8)
    if name + STATUS_SUFFIX in frame:
        explicit = cast(pd.Series, frame[name + STATUS_SUFFIX])
        if not explicit.isin([0, 1, 2]).all():
            raise ValueError(f"Invalid semantic status: {name}")
        status = explicit.astype(np.uint8)
        if (status.eq(0) & value.isna()).any():
            raise ValueError(f"Available source value is missing: {name}")
    return cast(pd.Series, value.where(status.eq(0))), status


def apply_applicability(rows: pd.DataFrame) -> pd.DataFrame:
    """Apply structural absence rules to effective source rows, preserving zeros.

    Literal categorical ``None`` is a known option. It becomes not-applicable
    only for dependent facts. Missing prerequisites never establish absence.
    Source statuses supplied by the caller are retained unless structural absence
    is established. A mutation must clear obsolete dependency statuses first.
    """
    result = rows.copy(deep=True)

    def get(name: str) -> pd.Series:
        return _source(result, name)[0]

    absent: dict[str, pd.Series] = {}

    def mark(names: list[str], condition: pd.Series) -> None:
        for name in names:
            if name not in result:
                result[name] = pd.Series(None, index=result.index, dtype=object)
            absent[name] = absent.get(
                name, pd.Series(False, index=result.index)
            ) | condition.fillna(False)

    heating = get("in.hvac_heating_efficiency").astype("string")
    mark(
        [
            "out.params.hvac_geothermal_loop_borehole_trench_count",
            "out.params.hvac_geothermal_loop_borehole_trench_length..ft",
        ],
        heating.notna() & ~heating.str.startswith("GSHP,", na=False),
    )
    mark(
        [
            "in.duct_location",
            "in.duct_leakage_and_insulation",
            "out.params.duct_unconditioned_surface_area..ft2",
        ],
        get("in.hvac_has_ducts").isin([False, "No", "False", "None"]),
    )
    for mode in ("heating", "cooling"):
        mark(
            [
                f"in.hvac_{mode}_autosizing_factor",
                f"out.capacity.{mode}..btu_per_hr",
                f"out.params.size_{mode}_system_primary..kbtu_per_hr",
            ],
            get(f"in.hvac_{mode}_efficiency").eq("None"),
        )
    level = get("in.geometry_building_level_mf")
    mark(["in.insulation_roof", "in.insulation_ceiling"], level.isin(["Bottom", "Middle"]))
    mark(
        [f"in.insulation_{part}" for part in ("floor", "foundation_wall", "slab", "rim_joist")],
        level.isin(["Middle", "Top"]),
    )
    for name, mask in absent.items():
        _, status = _source(result, name)
        result[name + STATUS_SUFFIX] = status.mask(mask, 1).astype(np.uint8)
        # Preserve source tokens. Status, rather than a destructive overwrite,
        # controls feature availability and permits later parent-state edits.
    return result
