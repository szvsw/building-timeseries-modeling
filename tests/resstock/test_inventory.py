"""Eligibility must follow buildings across sources without treating absence as zero."""

import pandas as pd
import pytest

from building_timeseries_modeling.resstock.inventory import build_inventory, construction_aliases


def inputs():
    current = pd.DataFrame({"bldg_id": range(1, 7), "puma": "P"})
    future = pd.DataFrame({"bldg_id": range(2, 8), "puma": "P", "construction_weather_id": "raw"})
    baseline = pd.DataFrame(
        {
            "bldg_id": range(1, 8),
            "completed_status": "Success",
            "in.electric_vehicle_ownership": ["No", "Yes", "No", None, "No", "No", "No"],
            "in.has_pv": ["No", "No", "Yes", "No", "No", "No", "No"],
        }
    )
    geography = pd.DataFrame(
        {
            "bldg_id": range(1, 8),
            "in.state": "DC",
            "in.county": "county",
            "in.puma": "P",
            "in.ashrae_iecc_climate_zone_2004": "4A",
        }
    )
    aliases = construction_aliases(
        pd.DataFrame(
            {
                "county": ["county"],
                "available": [True],
                "amy_weather_group_id": ["amy2018-normalized"],
                "amy_weather_content_hash": ["normalized"],
                "amy_weather_sha256": ["raw"],
                "amy_weather_uri": ["published.csv"],
            }
        )
    )
    exclusions = pd.DataFrame(
        {
            "building_id": [5, 6],
            "category": ["physical_quality_quarantine", "approved_weather_exclusion"],
            "reason": ["approved physical", "approved weather"],
        }
    )
    return current, future, baseline, geography, aliases, exclusions


def test_source_union_and_exclusions_apply_to_every_observation() -> None:
    inventory = build_inventory(*inputs())
    assert inventory.rows.loc[inventory.rows.eligible, "building_id"].tolist() == [1, 7]
    assert not inventory.rows.loc[inventory.rows.building_id.eq(1), "source_future"].item()
    # Every variant of baseline EV/PV/unknown and quarantined IDs remains excluded.
    observations = pd.DataFrame(
        [
            {"bldg_id": b, "upgrade": u, "source": s}
            for b in range(1, 8)
            for u in (0, 4, 20)
            for s in ("current", "future")
        ]
    )
    filtered = inventory.filter_observations(observations)
    assert set(filtered.admitted.bldg_id) == {1, 7}
    assert set(filtered.admitted.upgrade) == {0, 4}
    assert len(filtered.admitted) == 8
    assert filtered.excluded.eligibility_reasons.str.len().gt(0).all()
    with pytest.raises(ValueError, match="outside frozen inventory"):
        inventory.filter_observations(pd.DataFrame({"bldg_id": [99], "upgrade": [0]}))


def test_unknown_ownership_and_conflicting_weather_or_geography_never_pass() -> None:
    args = list(inputs())
    args[2]["in.has_pv__status"] = 0
    args[2].loc[0, "in.has_pv__status"] = 2
    inventory = build_inventory(*args)
    assert not inventory.rows.loc[inventory.rows.building_id.eq(1), "eligible"].item()
    args = list(inputs())
    args[1].loc[0, "construction_weather_id"] = "unknown future construction"
    with pytest.raises(ValueError, match="canonical AMY alias"):
        build_inventory(*args)
    args = list(inputs())
    args[1].loc[0, "puma"] = "wrong"
    with pytest.raises(ValueError, match="PUMA membership conflict"):
        build_inventory(*args)
