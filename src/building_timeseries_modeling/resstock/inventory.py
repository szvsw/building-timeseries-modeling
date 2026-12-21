"""Common building eligibility before splitting, normalization, or source loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from .static_state import _source

INVENTORY_CONTRACT = "mixed-resstock-building-inventory-v1"


def approved_exclusions(path: Path, *, release: str = "2025.1-AMY2018") -> pd.DataFrame:
    """Import explicit whole-building exclusions, never infer them from absence.

    The input is the frozen timestep inventory with its approved physical-quality,
    baseline-source, and whole-building weather exclusions. Historical split roles
    and state-specific exclusions are not new building assignments.
    """
    document = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for key, reason in document["quarantine"].items():
        if not key.startswith(release + "/") or not reason:
            raise ValueError("Invalid release or missing quarantine reason")
        records.append((int(key.split("/")[-1]), "physical_quality_quarantine", str(reason)))
    for key, reason in document["baseline_exclusions"].items():
        if not reason:
            raise ValueError("Missing baseline-source exclusion reason")
        records.append((int(key), "baseline_source_exclusion", str(reason)))
    for row in document["weather_excluded_buildings"]:
        if (
            row["reason"].get("scope") != "whole_building_all_states_and_weather"
            or row["building_key"] != f"{release}/{row['bldg_id']}"
        ):
            raise ValueError("Weather exclusion lacks a matching whole-building binding")
        records.append(
            (
                int(row["bldg_id"]),
                "approved_weather_exclusion",
                json.dumps(row["reason"], sort_keys=True),
            )
        )
    result = pd.DataFrame(records, columns=pd.Index(["building_id", "category", "reason"]))
    if result.duplicated(["building_id", "category"]).any():
        raise ValueError("Duplicate approved exclusion")
    return result


def construction_aliases(crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Map published raw AMY CSV hashes to the existing normalized AMY groups.

    This is a provenance alias for the full current AMY sources. It does not claim
    numerical equivalence to future EPWs or establish operating-weather holdouts.
    """
    columns = [
        "county",
        "amy_weather_group_id",
        "amy_weather_content_hash",
        "amy_weather_sha256",
        "amy_weather_uri",
    ]
    rows = crosswalk.loc[crosswalk.available.eq(True), columns].copy()
    if rows.isna().to_numpy().any() or rows.county.duplicated().any():
        raise ValueError("Incomplete or duplicate available AMY crosswalk")
    if not rows.amy_weather_group_id.eq("amy2018-" + rows.amy_weather_content_hash).all():
        raise ValueError("Canonical AMY ID and normalized content fingerprint disagree")
    if rows.groupby("amy_weather_sha256").amy_weather_group_id.nunique().gt(1).any():
        raise ValueError("One raw construction CSV maps to multiple canonical AMYs")
    return rows.rename(
        columns={
            "amy_weather_sha256": "construction_weather_id",
            "amy_weather_group_id": "construction_amy_id",
            "amy_weather_content_hash": "normalized_meteorology_hash",
            "amy_weather_uri": "source_uri",
        }
    ).assign(alias_scope="published_amy_csv_provenance")


@dataclass(frozen=True)
class ObservationEligibility:
    admitted: pd.DataFrame
    excluded: pd.DataFrame


@dataclass(frozen=True)
class BuildingInventory:
    """One row per common building; eligibility is independent of experimental role.

    Baseline EV/PV/unknown ownership and approved exclusions propagate to every
    state and source. Current-only availability never implies a quality problem.
    Window/target coverage and selected-state support are later admission checks.
    """

    release: str
    rows: pd.DataFrame
    exclusions: pd.DataFrame
    weather_aliases: pd.DataFrame

    def filter_observations(self, observations: pd.DataFrame) -> ObservationEligibility:
        """Apply whole-building and EV-upgrade exclusions with explicit rejected rows.

        Call before metadata compilation or pool assembly. This does not assign
        roles or replace omitted cases. Selected-state EV/PV/unknown checks still
        apply when the full state is resolved.
        """
        if not {"bldg_id", "upgrade"}.issubset(observations):
            raise ValueError("Observation eligibility requires building and upgrade IDs")
        if any(name in observations for name in ("building_eligible", "eligibility_reasons")):
            raise ValueError("Observations already have eligibility annotations")
        upgrades = observations.upgrade.to_numpy(dtype=float)
        if (
            not np.isfinite(upgrades).all()
            or (upgrades != np.floor(upgrades)).any()
            or ((upgrades < 0) | (upgrades > 32)).any()
        ):
            raise ValueError("Unsupported observation upgrade ID")
        lookup = cast(
            pd.DataFrame, self.rows[["building_id", "eligible", "exclusion_reasons"]]
        ).rename(
            columns={
                "building_id": "bldg_id",
                "eligible": "building_eligible",
                "exclusion_reasons": "eligibility_reasons",
            }
        )
        rows = observations.merge(
            lookup, on="bldg_id", how="left", validate="many_to_one", sort=False
        )
        if rows.building_eligible.isna().any():
            raise ValueError("Observation building outside frozen inventory")
        ev_upgrade = rows.upgrade.between(19, 23)
        rows.loc[ev_upgrade, "eligibility_reasons"] = (
            rows.loc[ev_upgrade, "eligibility_reasons"] + "|ev_upgrade"
        ).str.strip("|")
        keep = rows.building_eligible & ~ev_upgrade
        return ObservationEligibility(
            rows.loc[keep].reset_index(drop=True), rows.loc[~keep].reset_index(drop=True)
        )


def build_inventory(
    current: pd.DataFrame,
    future: pd.DataFrame,
    baseline: pd.DataFrame,
    geography: pd.DataFrame,
    aliases: pd.DataFrame,
    exclusions: pd.DataFrame,
    *,
    release: str = "2025.1-AMY2018",
) -> BuildingInventory:
    """Reconcile whole-building source union without inspecting any target values.

    ``current`` supplies bldg_id/puma; ``future`` adds construction_weather_id.
    Both contain one row per building. ``baseline`` contains publication success
    and EV/PV ownership (including statuses, if present). Geographic facts and AMY
    groups are required even for excluded buildings so accounting stays explicit.
    """
    for name, frame in (
        ("current", current),
        ("future", future),
        ("baseline", baseline),
        ("geography", geography),
    ):
        if frame.bldg_id.isna().any() or frame.bldg_id.duplicated().any():
            raise ValueError(f"Missing/duplicate {name} building IDs")
        ids = frame.bldg_id.to_numpy(dtype=float)
        if not np.isfinite(ids).all() or (ids != np.floor(ids)).any() or (ids < 0).any():
            raise ValueError(f"Invalid {name} building IDs")
    rows = current[["bldg_id", "puma"]].merge(
        future[["bldg_id", "puma", "construction_weather_id"]],
        on="bldg_id",
        how="outer",
        suffixes=("_current", "_future"),
        validate="one_to_one",
        indicator=True,
    )
    if (
        rows.loc[rows._merge.eq("both"), "puma_current"]
        .ne(rows.loc[rows._merge.eq("both"), "puma_future"])
        .any()
    ):
        raise ValueError("Current/future PUMA membership conflict")
    rows["source_current"] = rows._merge.ne("right_only")
    rows["source_future"] = rows._merge.ne("left_only")
    rows["puma"] = rows.puma_current.fillna(rows.puma_future)
    rows = rows.drop(columns=["puma_current", "puma_future", "_merge"])
    geo = cast(
        pd.DataFrame,
        geography[
            ["bldg_id", "in.state", "in.county", "in.puma", "in.ashrae_iecc_climate_zone_2004"]
        ],
    ).rename(
        columns={
            "in.state": "state",
            "in.county": "county",
            "in.puma": "geographic_puma",
            "in.ashrae_iecc_climate_zone_2004": "climate_zone",
        }
    )
    rows = rows.merge(geo, on="bldg_id", how="left", validate="one_to_one")
    if (
        rows[["state", "county", "climate_zone", "puma", "geographic_puma"]].isna().to_numpy().any()
        or not rows.puma.eq(rows.geographic_puma).all()
    ):
        raise ValueError("Missing or conflicting building geography")
    rows = rows.drop(columns="geographic_puma").merge(
        aliases[["county", "construction_amy_id"]], on="county", how="left", validate="many_to_one"
    )
    if rows.construction_amy_id.isna().any():
        raise ValueError("Building lacks a canonical construction AMY")
    raw_aliases = aliases[["construction_weather_id", "construction_amy_id"]].drop_duplicates()
    resolved = rows.loc[rows.source_future].merge(
        raw_aliases,
        on="construction_weather_id",
        how="left",
        suffixes=("", "_future"),
        validate="many_to_one",
    )
    if (
        resolved.construction_amy_id_future.isna().any()
        or not resolved.construction_amy_id.eq(resolved.construction_amy_id_future).all()
    ):
        raise ValueError("Future construction weather lacks a matching canonical AMY alias")
    ownership = baseline.set_index("bldg_id").reindex(rows.bldg_id).reset_index()
    absent_baseline = ~ownership.bldg_id.isin(baseline.bldg_id)
    for name in ("in.electric_vehicle_ownership__status", "in.has_pv__status"):
        if name in ownership:
            ownership.loc[absent_baseline, name] = 2
    ev, ev_status = _source(ownership, "in.electric_vehicle_ownership")
    pv, pv_status = _source(ownership, "in.has_pv")
    known = ev_status.eq(0) & pv_status.eq(0) & ev.isin(["Yes", "No"]) & pv.isin(["Yes", "No"])
    flags = {
        "baseline_ev": ev.eq("Yes").fillna(False).to_numpy(),
        "baseline_pv": pv.eq("Yes").fillna(False).to_numpy(),
        "unknown_ev_pv": ~known.to_numpy(),
        "baseline_metadata_unavailable": ~ownership.completed_status.eq("Success")
        .fillna(False)
        .to_numpy(),
    }
    for category, records in exclusions.groupby("category", sort=True):
        flags[str(category)] = rows.bldg_id.isin(records.building_id).to_numpy()
    rows["exclusion_reasons"] = ""
    for category, mask in flags.items():
        rows[category] = mask
        rows.loc[mask, "exclusion_reasons"] += category + "|"
    rows["exclusion_reasons"] = rows.exclusion_reasons.str.rstrip("|")
    rows["eligible"] = rows.exclusion_reasons.eq("")
    rows["building_id"] = rows.bldg_id
    rows["building_key"] = release + ":" + rows.bldg_id.astype(str)
    rows = rows.drop(columns="bldg_id").sort_values("building_id").reset_index(drop=True)
    return BuildingInventory(release, rows, exclusions.copy(), aliases.copy())
