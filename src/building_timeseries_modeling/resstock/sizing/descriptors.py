"""Vectorized reported building facts, matching pinned UpgradeCosts definitions.

Reported exterior area is not necessarily a thermal boundary. Keep report
selection and surface consolidation separate from the load calculation.
"""

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ..equipment_ratings import water_heater_facts
from .engine import SizingClimate, SizingInputs, tables
from .geometry import GeometryBatch, source
from .ventilation import fan_flow
from .windows import prepare_windows


def rounded(values, digits=1):
    scale = 10**digits
    return np.floor(values * scale + 0.5) / scale


def geometry_descriptors(rows: pd.DataFrame, g: GeometryBatch | None = None) -> pd.DataFrame:
    """Enclosure reports in source ft²/ft units; no weather or installed sizes."""
    if g is None:
        g = GeometryBatch.from_rows(rows)
    surfaces, _, _ = prepare_windows(g, rows, tables()["options"])
    exterior_conditioned = surfaces[:, :, 0].sum(1)
    garage_partitions = rounded(g.garage_width * 8) + rounded(g.garage_inside_depth * 8)
    garage_exterior = (g.garage_width + g.garage_outside_depth + 24 * (g.garage_width > 0)) * 8
    attic_gables = (rounded(g.gable_area) * ~g.shared).sum(1)
    exterior = (
        exterior_conditioned + garage_exterior + np.where(np.isin(g.attic, [1, 2]), attic_gables, 0)
    )
    slab = np.where(np.isin(g.foundation, [0, 2, 3, 4, 5, 6]), rounded(g.foundation_area), 0)
    rim = rounded(g.lengths * g.rim_height[:, None]).sum(1)
    foundation_wall = (rounded(g.lengths * g.foundation_height[:, None]) * ~g.shared).sum(1)
    foundation_wall = np.where(np.isin(g.foundation, [2, 3, 4, 5, 6]), foundation_wall, 0)
    roof = np.where(
        g.attic == 0,
        rounded(g.footprint + g.garage_width * g.garage_outside_depth),
        np.where(g.attic == 3, 0, g.roof_area),
    )

    def lights_enabled(name: str):
        labels = source(rows, name)
        if not labels.isin(["None", "95% Usage", "100% Usage"]).all():
            raise ValueError(f"Unsupported lighting usage: {name}")
        return labels.ne("None").to_numpy()

    lighting = g.cfa * lights_enabled("in.lighting_interior_use")
    lighting += g.garage_width * 24 * lights_enabled("in.lighting_other_use")
    perimeter = rounded((g.first_floor_exterior_lengths * ~g.shared).sum(1))
    result = {
        "window_area..ft2": surfaces[:, :, 1].sum(1),
        "door_area..ft2": surfaces[:, :, 2].sum(1),
        "wall_area_above_grade_conditioned..ft2": exterior_conditioned + garage_partitions,
        "wall_area_above_grade_exterior..ft2": exterior,
        "wall_area_below_grade..ft2": foundation_wall,
        "rim_joist_area_above_grade_exterior..ft2": rim,
        "floor_area_attic..ft2": np.where(np.isin(g.attic, [1, 2]), rounded(g.top_floor_area), 0),
        "floor_area_foundation..ft2": slab,
        "floor_area_lighting..ft2": lighting,
        "roof_area..ft2": roof,
        "slab_perimeter_exposed_conditioned..ft": np.where(
            np.isin(g.foundation, [0, 3, 6]), perimeter, 0
        ),
    }
    return pd.DataFrame({"out.params." + k: v for k, v in result.items()}, index=rows.index)


def building_descriptors(
    rows: pd.DataFrame,
    inputs: SizingInputs,
    climate: SizingClimate | None,
    climate_rows: Tensor | None,
) -> pd.DataFrame:
    """Complete reported geometry, airflow, distribution and DHW descriptors.

    Climate is necessary only for an installed whole-building ventilation fan.
    Installed HVAC capacities are never read or modified by this operation.
    """
    g = GeometryBatch.from_rows(rows)
    result = geometry_descriptors(rows, g)
    p = dict(zip(inputs.names, inputs.values.unbind(1), strict=True))
    result["in.air_leakage_to_outside_ach50"] = (p["ach50"] * p["a_ext"]).cpu().numpy()
    fan = torch.zeros_like(p["cfa"])
    if bool((p["vent_type"] > 0).any()):
        if climate is None or climate.ventilation_wsf is None or climate_rows is None:
            raise ValueError("Mechanical ventilation descriptors require a sizing climate with WSF")
        fan = fan_flow(p, climate.ventilation_wsf[climate_rows])
    result["out.params.flow_rate_mechanical_ventilation..cfm"] = fan.cpu().numpy()
    floors = g.floors + (g.foundation == 3)
    location = source(rows, "in.duct_location").to_numpy()
    attic = (location == "Attic") & np.isin(g.attic, [1, 2])
    outside = (
        attic | (location == "Garage") | ((location == "Unheated Basement") & (g.foundation == 2))
    )
    outside |= (location == "Crawlspace") & np.isin(g.foundation, [4, 5, 6])
    fraction = (
        torch.maximum(
            torch.maximum(
                p["furnace"] * p["heat_fraction"], p["secondary_furnace"] * p["secondary_fraction"]
            ),
            p["central"] * p["cool_fraction"],
        )
        .cpu()
        .numpy()
    )
    primary = np.where(np.where(attic, floors, g.floors) > 1, 0.75, 1.0)
    area = (0.27 + 0.05 * np.minimum(floors, 5)) * g.cfa * fraction * primary * outside
    result["out.params.duct_unconditioned_surface_area..ft2"] = area
    water = water_heater_facts(rows)
    if water.tank_volume_gal.isna().any():
        raise ValueError(
            "Water-heater volume needs a supported efficiency option and bedroom count"
        )
    result["out.params.size_water_heater..gal"] = water.tank_volume_gal.to_numpy()
    return result
