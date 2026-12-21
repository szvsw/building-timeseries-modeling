"""Pinned option ratings and bedroom-dependent DHW defaults, batched on CPU.

EF and UEF are different standards. Do not convert or relabel one as the other.
Source: dfb702d options_lookup.tsv and defaults.rb/get_water_heater_tank_volume.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from .static_state import _source


@lru_cache(maxsize=1)
def equipment_options() -> dict:
    return json.loads(Path(__file__).with_name("equipment_options.json").read_text())["options"]


def water_heater_facts(rows: pd.DataFrame) -> pd.DataFrame:
    """Rating, standard and nominal tank volume; preserve unknown input status."""
    labels, status = _source(rows, "in.water_heater_efficiency")
    options = equipment_options()["in.water_heater_efficiency"]

    def field(name: str) -> pd.Series:
        return labels.map({k: v.get(name) for k, v in options.items()})

    standard = field("water_heater_efficiency_type").map(
        {"EnergyFactor": "EF", "UniformEnergyFactor": "UEF"}
    )
    rating = cast(pd.Series, pd.to_numeric(field("water_heater_efficiency"), errors="coerce"))
    raw_volume = field("water_heater_tank_volume")
    volume = cast(pd.Series, pd.to_numeric(raw_volume, errors="coerce"))
    bedrooms, bedroom_status = _source(rows, "in.bedrooms")
    beds = cast(pd.Series, pd.to_numeric(bedrooms, errors="coerce"))
    # Default bathrooms = bedrooms/2 + 0.5; table 8 of 2014 BA HSP.
    electric = field("water_heater_fuel_type").eq("electricity")
    default_volume = pd.Series(
        np.where(
            electric,
            np.select([beds <= 2, beds == 3, beds == 4, beds == 5], [30, 50, 50, 66], default=80),
            np.select([beds <= 2, beds <= 4], [30, 40], default=50),
        ),
        index=rows.index,
        dtype=float,
    ).where(bedroom_status.eq(0) & beds.ge(0) & beds.eq(np.floor(beds)))
    volume = volume.where(raw_volume.ne("auto"), default_volume)
    available = status.eq(0)
    return pd.DataFrame(
        {
            "rating_standard": standard.where(available),
            "rating_value": rating.where(available),
            "tank_volume_gal": volume.where(available),
        },
        index=rows.index,
    )


def resolve_rating(
    rows: pd.DataFrame,
    name: str,
    value: pd.Series,
    status: pd.Series,
    water: pd.DataFrame | None,
) -> tuple[pd.Series, pd.Series]:
    """Fill source-defined ratings without rewriting canonical equipment labels."""
    if water is not None and name.removeprefix("water_heater_efficiency_") in water.columns:
        replacement = water[name.removeprefix("water_heater_efficiency_")]
        use = status.eq(2) & replacement.notna()
        return value.where(~use, replacement), status.mask(use, 0)
    if not name.startswith(
        ("hvac_heating_efficiency_", "hvac_cooling_efficiency_")
    ) or not name.endswith(("rating_value", "rating_standard")):
        return value, status
    mode = "heating" if name.startswith("hvac_heating") else "cooling"
    labels, ls = _source(rows, f"in.hvac_{mode}_efficiency")
    shared, ss = _source(rows, "in.hvac_shared_efficiencies")
    active = labels.eq(f"Shared {mode.title()}") & ls.eq(0) & ss.eq(0)
    options = equipment_options()["in.hvac_shared_efficiencies"]
    if mode == "heating" and "cooling_rating" in name:
        # A shared boiler is not a heat pump; its associated cooling is separate.
        return value.mask(active), status.mask(active, 1)
    key = f"{mode}_system_{mode}_efficiency"
    replacement = shared.map({k: v.get(key) for k, v in options.items()})
    if name.endswith("standard"):
        replacement = shared.map(
            {
                k: ("AFUE_percent" if mode == "heating" else v.get(key + "_type"))
                if key in v
                else None
                for k, v in options.items()
            }
        )
    else:
        replacement = cast(pd.Series, pd.to_numeric(replacement, errors="coerce"))
        if mode == "heating":
            replacement *= 100
    use = active & status.eq(2) & replacement.notna()
    return value.where(~use, replacement), status.mask(use, 0)
