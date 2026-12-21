"""Canonical heat-pump preparation and air-source/mini-split coupled Manual S.

Pinned source: hvac_sizing.rb calculate_heat_pump_capacities, Defaults retention
and compressor-lockout rules, HVAC installation-quality curves. Fresh sizing
does not infer the existing equipment required by upgrade-only options.
"""

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .equipment import airflow, central_cooling, cooling_fault_scale, round_half_up, single_curve
from .geometry import source


def fresh_options(options: dict) -> list[str]:
    return [
        name
        for name, v in options.items()
        if v.get("heat_pump_type") in ("air-to-air", "mini-split", "ground-to-air")
        and v.get("heat_pump_backup_use_existing_system") != "true"
        and v.get("heat_pump_sizing_is_duct_limited") != "true"
        and v.get("heat_pump_backup_type") in ("integrated", "none")
    ]


def prepare(rows: pd.DataFrame, options: dict) -> dict[str, np.ndarray]:
    values = source(rows, "in.hvac_heating_efficiency")
    hp_options = options["in.hvac_heating_efficiency"]
    active = values.isin(fresh_options(hp_options)).to_numpy()

    def field(key, default) -> pd.Series:
        return values.map({k: v.get(key, default) for k, v in hp_options.items()}).replace(
            "auto", default
        )

    kind = (
        field("heat_pump_cooling_compressor_type", "single stage")
        .map({"single stage": 0, "two stage": 1, "variable speed": 2})
        .to_numpy(float)
    )
    ducted = field("heat_pump_is_ducted", "false").eq("true").to_numpy()
    hspf = field("heat_pump_heating_efficiency", "6.2").to_numpy(float)
    hspf2 = field("heat_pump_heating_efficiency_type", "HSPF").eq("HSPF2").to_numpy()
    hspf = np.where(hspf2, np.floor(hspf / np.where(ducted, 0.85, 0.90) * 100 + 0.5) / 100, hspf)
    retention = field("heat_pump_heating_capacity_retention_fraction", "-1").to_numpy(float)
    retention = np.where(
        retention < 0,
        np.where(kind == 2, np.floor((0.0461 * hspf + 0.1594) * 1e4 + 0.5) / 1e4, 0.425),
        retention,
    )
    fuel = field("heat_pump_backup_fuel", "electricity").ne("electricity").to_numpy()
    lockout = field("heat_pump_compressor_lockout_temp", "-999").to_numpy(float)
    lockout = np.where(lockout == -999, np.where(fuel, 25, np.where(kind == 2, -20, 0)), lockout)
    switchover = field("heat_pump_backup_heating_switchover_temp", "-999").to_numpy(float)
    lockout = np.where(switchover != -999, switchover, lockout)

    def fault(column, key, default):
        raw = source(rows, column) if column in rows else pd.Series("None", index=rows.index)
        mapped = raw.map(
            {k: float(v.get(key, default)) for k, v in options[column].items()}
        ).to_numpy(float)
        if (~np.isfinite(mapped) & active).any():
            raise ValueError(f"Missing heat-pump installation option: {column}")
        return np.where(active, mapped, float(default))

    rated = fault("in.hvac_system_single_speed_ashp_airflow", "heat_pump_rated_cfm_per_ton", "400")
    actual = fault(
        "in.hvac_system_single_speed_ashp_airflow", "heat_pump_actual_cfm_per_ton", "400"
    )
    return {
        "hp": active.astype(float),
        "hp_ground": field("heat_pump_type", "none").eq("ground-to-air").to_numpy(float),
        "hp_mini": field("heat_pump_type", "none").eq("mini-split").to_numpy(float),
        "hp_ducted": (active & ducted).astype(float),
        "hp_compressor": np.where(active, kind, 0),
        "hp_retention": np.where(active, retention, 0.425),
        "hp_retention_temp": field("heat_pump_heating_capacity_retention_temp", "5").to_numpy(
            float
        ),
        "hp_lockout": np.where(active, lockout, -999),
        "hp_maxload": field("heat_pump_sizing_methodology", "ACCA").eq("MaxLoad").to_numpy(float),
        "hp_heat_fraction": np.where(
            active, field("heat_pump_fraction_heat_load_served", "1").to_numpy(float), 1
        ),
        "hp_cool_fraction": field("heat_pump_fraction_cool_load_served", "1").to_numpy(float),
        "hp_backup": (active & field("heat_pump_backup_type", "none").ne("none").to_numpy()).astype(
            float
        ),
        "hp_charge": fault(
            "in.hvac_system_single_speed_ashp_charge", "heat_pump_frac_manufacturer_charge", "1"
        )
        - 1,
        "hp_flow_defect": (actual - rated) / rated,
    }


def heating_factor(p: dict[str, Tensor], temperature: Tensor) -> Tensor:
    kind = p["compressor"]
    outdoor = 1 + (1 - p["hp_retention"]) / (47 - p["hp_retention_temp"]) * (temperature - 47)
    indoor = torch.where(kind == 1, 0.23168251 - 0.002947013 * 70, 0.18417308 - 0.002303414 * 70)
    # Variable-speed indoor adjustment is unity at the native 70F rating point.
    return torch.where(kind == 2, outdoor, outdoor + indoor)


def capacities(
    p: dict[str, Tensor],
    heating: Tensor,
    alternate_heating: Tensor,
    sensible: Tensor,
    latent: Tensor,
    wb: Tensor,
    db: Tensor,
    heat_db: Tensor,
    pressure: Tensor,
    acf: Tensor,
    delta: Tensor,
    degree_day_ratio: Tensor,
) -> Tensor:
    kind = p["compressor"]
    total = sensible + latent
    original_total = total
    maximum = torch.maximum(heating, total)
    scale = torch.where(p["hp_maxload"] > 0, maximum / total.clamp_min(1e-9), 1)
    sensible, latent, total = sensible * scale, latent * scale, total * scale
    curve = single_curve(wb, db)
    two = (
        3.466810106
        - 0.091476056 * wb
        + 0.000901205 * wb**2
        + 0.004163355 * db
        - 0.00000919 * db**2
        - 0.000110829 * wb * db
    )
    variable = (
        curve
        / single_curve(torch.full_like(wb, 67), db)
        * (1 + (1 - 1.033) / (95 - 82) * (db - 95))
    )
    curve = torch.where(kind == 1, two, torch.where(kind == 2, variable, curve))
    ductless = p["hp_ducted"] == 0
    ducted = ~ductless
    cooling = total / curve
    flow = cooling * 400 / 12000
    if ducted.any():
        cooling[ducted], flow[ducted], _ = central_cooling(
            sensible[ducted],
            latent[ducted],
            wb[ducted],
            db[ducted],
            pressure[ducted],
            acf[ducted],
            delta[ducted],
            kind[ducted],
            p["hp_charge"][ducted],
            p["hp_flow_defect"][ducted],
            apply_faults=False,
            mini_split=p["hp_mini"][ducted] > 0,
        )
    heat_temp = torch.maximum(heat_db, p["hp_lockout"])
    heat_load = torch.where(p["hp_lockout"] > heat_db, alternate_heating, heating)
    heat_load = torch.where(
        p["hp_maxload"] > 0, torch.maximum(heat_load, original_total), heat_load
    )
    heat_rated = heat_load / heating_factor(p, heat_temp)
    over = cooling.new_tensor([1.15, 1.2, 1.3])[kind.long()]
    allowance = (
        torch.where((degree_day_ratio < 2) | (sensible / total < 0.95), over * total, total + 15000)
        / curve
    )
    coupled = torch.where(
        heat_rated < cooling,
        cooling,
        torch.where(p["hp_maxload"] > 0, heat_rated, torch.minimum(allowance, heat_rated)),
    )
    flow = flow * coupled / cooling
    hflow = airflow(coupled, acf, torch.full_like(acf, 35), coupled)
    hflow = torch.minimum(torch.maximum(hflow, 0.7 * flow), 1.3 * flow)
    rated_heat_cfm = coupled.new_tensor([384.1, 352.2, 400.0])[kind.long()]
    ratio = torch.where(ductless, 1, hflow / (coupled / 12000 * rated_heat_cfm))
    hscale = heating_fault_scale(ratio, heat_db, p["hp_charge"], p["hp_flow_defect"])
    cscale = cooling_fault_scale(coupled, flow, db, kind, p["hp_charge"], p["hp_flow_defect"])
    return torch.stack([coupled * hscale, coupled * cscale, heating * p["hp_backup"]], 1)


def heating_fault_scale(ratio: Tensor, heat_db: Tensor, charge: Tensor, defect: Tensor) -> Tensor:
    f = round_half_up(charge, 3)
    coeff = ratio.new_tensor(
        [[-0.0338595, 0.0202827, -2.6226343], [-0.0029514, 0.0007379, -0.0064112]]
    )[(f > 0).long()]
    a, b, c = coeff.unbind(1)
    y = 1 + (a + b * (heat_db - 32) / 1.8 + c * f) * f
    ff = round_half_up(1 / (1 + (a + b * 8.33 + c * f) * f), 3)

    def flow_curve(x):
        return 0.694045465 + 0.474207981 * x - 0.168253446 * x * x

    hscale = flow_curve(round_half_up(ratio, 3)) / (
        y / flow_curve(ff) * flow_curve(ff * round_half_up(ratio * (1 + defect), 3))
    )
    return torch.where((f.abs() < 0.001) & (defect.abs() < 0.001), 1, hscale)
