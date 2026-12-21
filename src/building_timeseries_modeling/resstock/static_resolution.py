"""Resolve released 2025.1 selected states without importing the old pipeline.

Published upgrade rows repeat baseline ``in.*`` choices. Only non-None row-specific
``upgrade.*`` interventions replace those choices; installed ``out.params.*`` and
``out.capacity.*`` descriptors always come from the selected row. The small set of
package repairs below is adapted from timestep metadata's audited resolver.

This is preparation work. Resident expansion neither joins rows nor runs these
rules. Values keep their source units and tokens; encoding belongs to the static
feature adapter. Status codes are 0 available, 1 not applicable, 2 unknown.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from .static_state import STATUS_SUFFIX, UNKNOWN_TOKENS, _source

INVALID_OVERRIDE_FIELDS = {
    "heating_fuel",
    "hvac_heating_type_and_fuel",
    "hvac_detailed_performance_data",
}
HVAC_PACKAGES = {1, 2, 4, 5, 6, 7, 8, 18, 31, 32}


def _indexed(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.set_index("bldg_id", drop=True) if "bldg_id" in frame else frame
    if result.index.name != "bldg_id" or result.index.has_duplicates or result.index.hasnans:
        raise ValueError("Metadata requires unique nonmissing bldg_id keys")
    if result.columns.has_duplicates:
        raise ValueError("Metadata requires unique source column names")
    return result


def _present(value: pd.Series) -> pd.Series:
    return value.notna() & value.ne("None")


def resolve_selected_rows(
    baseline: pd.DataFrame, selected: pd.DataFrame, *, upgrade: int
) -> pd.DataFrame:
    """Resolve one released upgrade table in selected-row order.

    Align by unique ``bldg_id``, never table order. Baseline and selected inputs
    are untouched. This does not execute arbitrary upgrade measures or size new
    equipment. Unchanged duct/secondary choices survive equipment replacement;
    installed sizes still come only from the selected publication. Only input and
    selected physical descriptor columns are returned, never energy/response
    outputs. For already-effective BuildStock choices, use the direct static-row
    adapter instead of passing a published upgrade table as effective inputs.
    Inferred applicability is applied later by the feature compiler; source
    payloads remain available when a canonical parent state changes.
    """
    if (
        isinstance(upgrade, bool)
        or not isinstance(upgrade, (int, np.integer))
        or not 0 <= upgrade <= 32
    ):
        raise ValueError("Upgrade must be an integer within the released 0..32 states")
    baseline, selected = _indexed(baseline), _indexed(selected)
    if not selected.index.isin(baseline.index).all():
        raise ValueError("Selected state lacks a baseline row")
    base = baseline.reindex(selected.index)
    if "upgrade" in selected and not selected.upgrade.eq(upgrade).all():
        raise ValueError("Selected row upgrade differs from requested state")
    if "completed_status" in selected and not selected.completed_status.eq("Success").all():
        raise ValueError("Unsuccessful states cannot be resolved as available metadata")
    if upgrade and "applicability" in selected and not selected.applicability.eq(True).all():
        raise ValueError("Inapplicable states cannot be resolved as available metadata")
    values: dict[str, pd.Series] = {}
    statuses: dict[str, pd.Series] = {}

    def override(name: str) -> tuple[pd.Series, pd.Series, pd.Series]:
        column = "upgrade." + name
        value, status = _source(selected, column)
        raw = (
            cast(pd.Series, selected[column])
            if column in selected
            else pd.Series(None, index=selected.index, dtype=object)
        )
        changed = _present(value) | raw.isin(UNKNOWN_TOKENS)
        if column + STATUS_SUFFIX in selected:
            changed |= status.ne(0)
        return value, status, changed

    for column in base:
        if not column.startswith("in.") or column.endswith(STATUS_SUFFIX):
            continue
        value, status = _source(base, column)
        name = column.removeprefix("in.")
        if upgrade and name not in INVALID_OVERRIDE_FIELDS:
            replacement, replacement_status, changed = override(name)
            value, status = (
                value.mask(changed, replacement),
                status.mask(changed, replacement_status),
            )
        values[column], statuses[column] = value, status
    # An explicitly supplied intervention can fill a missing baseline column.
    for column in selected:
        if not column.startswith("upgrade.") or column.endswith(STATUS_SUFFIX):
            continue
        name = column.removeprefix("upgrade.")
        target = "in." + name
        if upgrade and target not in values and name not in INVALID_OVERRIDE_FIELDS:
            value, status, changed = override(name)
            values[target] = value.where(changed)
            statuses[target] = status.where(changed, 2).astype(np.uint8)
    for column in selected:
        if column.startswith(("out.params.", "out.capacity.")) and not column.endswith(
            STATUS_SUFFIX
        ):
            values[column], statuses[column] = _source(selected, column)

    def get(name: str) -> pd.Series:
        column = "in." + name
        return values[column] if column in values else _source(base, column)[0]

    def assign(name: str, mask: pd.Series, value: Any) -> None:
        column = "in." + name
        previous = values.get(column, pd.Series(None, index=selected.index, dtype=object))
        status = statuses.get(column, pd.Series(2, index=selected.index, dtype=np.uint8))
        replacement = (
            value if isinstance(value, pd.Series) else pd.Series(value, index=selected.index)
        )
        changed = mask.fillna(False)
        values[column] = previous.mask(changed, replacement)
        statuses[column] = status.mask(changed, np.where(replacement.notna(), 0, 2)).astype(
            np.uint8
        )

    if upgrade:
        spec, _, replacement = override("hvac_heating_efficiency")
        heat = get("hvac_heating_efficiency").astype("string")
        hp = replacement & heat.str.contains("ASHP|MSHP|GSHP", na=False)
        mshp, gshp = heat.str.contains("MSHP", na=False), heat.str.contains("GSHP", na=False)
        assign("heating_fuel", hp, "Electricity")
        assign(
            "hvac_heating_type_and_fuel",
            hp,
            pd.Series("Electricity ASHP", index=selected.index)
            .mask(mshp, "Electricity MSHP")
            .mask(gshp, "Electricity GSHP"),
        )
        hp_type = pd.Series("Ducted Heat Pump", index=selected.index).mask(
            mshp, "Non-Ducted Heat Pump"
        )
        for name in ("hvac_heating_type", "hvac_cooling_type", "hvac_cooling_efficiency"):
            assign(name, hp, hp_type)
        if upgrade == 1:
            assign("heating_fuel", replacement, "Natural Gas")
            assign("hvac_heating_type_and_fuel", replacement, "Natural Gas Fuel Furnace")
            assign("hvac_heating_type", replacement, "Ducted Heating")
            was_hp = _source(base, "in.hvac_cooling_efficiency")[0].isin(
                ["Ducted Heat Pump", "Non-Ducted Heat Pump"]
            )
            for name in ("hvac_cooling_type", "hvac_cooling_efficiency"):
                assign(name, replacement & was_hp, "None")
        if upgrade in {2, 6}:
            fuel = get("heating_fuel").astype("string")
            kind = heat.str.extract(r"^(Fuel (?:Furnace|Boiler|Wall/Floor Furnace)),", expand=False)
            assign(
                "hvac_heating_type_and_fuel",
                replacement & kind.notna() & fuel.notna(),
                fuel + " " + kind,
            )
        if upgrade == 5:
            assign(
                "hvac_heating_efficiency",
                heat.str.startswith("Dual-Fuel ASHP, SEER 15.2, 7.8 HSPF2", na=False),
                heat.str.replace("SEER 15.2", "SEER2 15.2", regex=False),
            )
        detail, _, detail_changed = override("hvac_detailed_performance_data")
        assign(
            "hvac_detailed_performance_data",
            detail_changed if upgrade == 4 else replacement,
            detail if upgrade == 4 else None,
        )
        if upgrade in HVAC_PACKAGES:
            coverage_only = override("hvac_cooling_partial_space_conditioning")[0].eq(
                "100% Conditioned"
            )
            unresolved = (~_present(spec) & ~coverage_only).fillna(True)
            for name in (
                "heating_fuel",
                "hvac_heating_type",
                "hvac_heating_type_and_fuel",
                "hvac_heating_efficiency",
                "hvac_cooling_type",
                "hvac_cooling_efficiency",
            ):
                assign(name, unresolved, None)
        # An explicitly unavailable replacement is still a change. It cannot
        # carry the baseline equipment identity into a newly selected state.
        for name in (
            "heating_fuel",
            "hvac_heating_type",
            "hvac_heating_type_and_fuel",
            "hvac_cooling_type",
            "hvac_cooling_efficiency",
        ):
            assign(name, replacement & spec.isna(), None)
        cooling, _, cooling_replacement = override("hvac_cooling_efficiency")
        cooling = cooling.astype("string")
        assign("hvac_cooling_type", cooling_replacement & cooling.isna(), None)
        for prefix, kind in (("AC,", "Central AC"), ("Room AC", "Room AC")):
            assign("hvac_cooling_type", cooling.str.startswith(prefix, na=False), kind)
        # ApplyUpgrade merges intervention arguments over the original building.
        # Duct location/leakage and secondary equipment are independent inputs:
        # replacing the primary machine does not erase them. set_hvac_systems
        # does reset replacement sizing factors/defects to source defaults.
        old_hp = (
            _source(base, "in.hvac_heating_efficiency")[0]
            .astype("string")
            .str.contains("ASHP|MSHP|GSHP", na=False)
        )
        cooling_changed = cooling_replacement | (replacement & (hp | old_hp))
        any_replacement = replacement | cooling_replacement
        for mode, changed in (("heating", replacement), ("cooling", cooling_changed)):
            known = get(f"hvac_{mode}_efficiency").notna()
            assign(
                f"hvac_{mode}_autosizing_factor",
                changed,
                pd.Series("None", index=selected.index).where(known),
            )
        for machine, changed in (("ac", cooling_changed), ("ashp", replacement & (hp | old_hp))):
            for part in ("airflow", "charge"):
                assign(
                    f"hvac_system_single_speed_{machine}_{part}",
                    changed,
                    pd.Series("None", index=selected.index).where(get("hvac_cooling_type").notna()),
                )

        heat_type, cool_type = get("hvac_heating_type"), get("hvac_cooling_type")
        secondary = get("hvac_secondary_heating_type")
        ducted = (
            heat_type.isin(["Ducted Heating", "Ducted Heat Pump"])
            | cool_type.isin(["Central AC", "Ducted Heat Pump"])
            | secondary.eq("Ducted Heating")
        )
        known = ducted | (heat_type.notna() & cool_type.notna() & secondary.notna())
        assign(
            "hvac_has_ducts",
            any_replacement & ~override("hvac_has_ducts")[2],
            pd.Series(np.where(ducted, "Yes", "No"), index=selected.index).where(known),
        )
        heat, cool = get("hvac_heating_efficiency"), get("hvac_cooling_efficiency")
        shared_heat, shared_cool = heat.eq("Shared Heating"), cool.eq("Shared Cooling")
        shared = pd.Series("None", index=selected.index)
        shared = shared.mask(shared_heat, "Heating Only").mask(shared_cool, "Cooling Only")
        shared = shared.mask(shared_heat & shared_cool, "Heating and Cooling")
        assign("hvac_has_shared_system", any_replacement, shared.where(heat.notna() & cool.notna()))
        assign(
            "hvac_shared_efficiencies",
            any_replacement & shared.eq("None") & heat.notna() & cool.notna(),
            "None",
        )
        assign(
            "hvac_has_zonal_electric_heating",
            replacement,
            pd.Series(
                np.where(heat.eq("Electric Baseboard, 100% Efficiency"), "Yes", "No"),
                index=selected.index,
            ).where(heat.notna()),
        )
        reduction, _, use = override("infiltration_reduction")
        absolute = override("infiltration")[2]
        if (use & absolute).any():
            raise ValueError("Simultaneous absolute and relative infiltration interventions")
        if use.any():
            allowed = {"13%": 0.13, "25%": 0.25, "30%": 0.30}
            if (use & reduction.notna() & ~reduction.isin(allowed)).any():
                raise ValueError("Unsupported infiltration reduction")
            original = _source(base, "in.infiltration")[0].astype("string")
            numeric = cast(
                pd.Series,
                pd.to_numeric(
                    original.str.extract(r"^([\d.]+) ACH50$", expand=False), errors="coerce"
                ),
            )
            if (use & original.notna() & numeric.isna()).any():
                raise ValueError("Relative infiltration requires an ACH50 source option")
            reduced = numeric * (1 - reduction.map(allowed))
            labels = {v: f"{v:.12g} ACH50" for v in cast(pd.Series, reduced[use]).dropna().unique()}
            assign("infiltration", use, reduced.map(labels))
        infiltration_changed = (use | absolute) & get("infiltration").ne(
            _source(base, "in.infiltration")[0]
        ).fillna(True)
        assign(
            "air_leakage_to_outside_ach50",
            infiltration_changed & ~override("air_leakage_to_outside_ach50")[2],
            None,
        )
        if upgrade == 9:
            assign(
                "water_heater_fuel",
                get("water_heater_efficiency").astype("string").str.contains("Heat Pump", na=False),
                "Electricity",
            )
    output: dict[str, Any] = {
        "bldg_id": selected.index.to_numpy(),
        "upgrade": np.full(len(selected), upgrade, dtype=np.int16),
    }
    for name, value in values.items():
        output[name] = value.reset_index(drop=True)
        output[name + STATUS_SUFFIX] = statuses[name].to_numpy(dtype=np.uint8)
    return pd.DataFrame(output)
