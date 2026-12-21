"""Deterministic extra prescribed loads for ResStock 2025_Release_1.

The decoder runs once per selected state; expansion is entirely Torch on [B,T]
local-standard 2018 quarter-hour indices. Source templates are compact bundled
data, not annual schedules. All electric loads here have zero dwelling heat gains;
local fan exhaust is a separate forcing, not fan-motor sensible heat. Fireplace
and signed general-water-use gains are included separately.

Pinned source dfb702d505b9826ce4f0061073464c42ce9bbc5a:
  HPXMLtoOpenStudio/resources/defaults.rb:2785-2836,6890-6990;
  lighting.rb:138-212,262-290; schedules.rb:330-536;
  airflow.rb:1831-1907,2356-2366; internal_gains.rb:84-160;
  hotwater_appliances.rb:443-483,1113-1166,1250-1336;
  defaults.rb:4431-4519,5142-5152,7000-7065; data/unavailable_periods.csv;
  resources/options_lookup.tsv (selected end-use option multipliers).

These release end uses have deterministic schedules, not stochastic CSV columns.
Missing mandatory metadata yields NaN and false availability; literal "None" is
confirmed absence. An absent optional in.power_outage column means no configured
outage, matching this release's ordinary campaign. A present unknown value does
not. Unsupported known options fail explicitly. No response energy is inferred.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .calendar import Calendar, calendar_context
from .rows import _frame, option_tables
from .static_state import _source

EXTRA_ELECTRIC_NAMES = (
    "exterior_lighting",
    "holiday_lighting",
    "pool_pump",
    "pool_heater",
    "spa_pump",
    "spa_heater",
    "well_pump",
    "bathroom_fans",
    "range_fan",
    "hot_water_recirculation_pump",
)
EXTRA_NATURAL_GAS_NAMES = ("pool_heater", "spa_heater", "grill", "gas_lighting", "fireplace")
LOCAL_EXHAUST_NAMES = ("bathroom_fans", "range_fan")
_TEMPLATE_NAMES = (
    "lighting_exterior",
    "lighting_exterior_holiday",
    "pool_pump",
    "pool_heater",
    "permanent_spa_pump",
    "permanent_spa_heater",
    "plug_loads_well_pump",
    "fuel_loads_grill",
    "fuel_loads_lighting",
    "fuel_loads_fireplace",
    "general_water_use",
    "hot_water_recirculation_pump_no_control",
    "hot_water_recirculation_pump_demand_control",
)
_THERM_TO_KWH = 29.307107017222222
_CFM_TO_M3_S = 0.3048**3 / 60


def _option(frame: pd.DataFrame, name: str, mapping: Mapping[str, float]) -> np.ndarray:
    value, _ = _source(frame, name)
    label = value.astype("string").str.replace(r"\.0$", "", regex=True)
    unknown = label.notna() & ~label.isin(mapping)
    if unknown.any():
        raise ValueError(f"Unsupported option in {name}: {label[unknown].unique().tolist()}")
    return label.map(mapping).to_numpy(dtype=np.float64, na_value=np.nan)


def _scaled(budget: np.ndarray, multiplier: np.ndarray) -> np.ndarray:
    # Confirmed absence stays zero even if a dependent size is unavailable.
    return np.where(multiplier == 0, 0, budget * multiplier)


def decode_prescribed(
    rows: pd.DataFrame | Mapping[str, Any],
    *,
    base_parameters: Mapping[str, Tensor] | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Prepare only [B] scalar parameters for the additional prescribed loads.

    Existing resolved floor area/occupants/bedrooms/dwelling_type can be reused
    through base_parameters. Otherwise those four quantities are decoded from
    the same bundled option tables as decode_rows, without requiring appliances.
    Holiday lighting is absent in both published release options. Its prepared
    daily budget and period can be edited directly for a manual scenario.
    """
    frame = _frame(rows)
    supplied = {} if base_parameters is None else base_parameters
    tables = option_tables()

    def base(name: str, source: str) -> np.ndarray:
        if name in supplied:
            value = supplied[name]
            if value.shape != (len(frame),):
                raise ValueError(f"{name} must have shape [batch]")
            return value.detach().cpu().numpy().astype(np.float64)
        mapping = {label: fields[name] for label, fields in tables["option_maps"][source].items()}
        return _option(frame, source, mapping)

    occupants = base("occupants", "in.occupants")
    bedrooms = base("bedrooms", "in.bedrooms")
    dwelling = base("dwelling_type", "in.geometry_building_type_recs")
    if "floor_area_ft2" in supplied:
        area = supplied["floor_area_ft2"].detach().cpu().numpy().astype(np.float64)
    else:
        bins, _ = _source(frame, "in.geometry_floor_area")
        area = np.full(len(frame), np.nan)
        for code in range(4):
            mapping = {
                key: value[str(code)] for key, value in tables["floor_area_by_bin_and_type"].items()
            }
            area = np.where(
                dwelling == code, bins.map(mapping).to_numpy(dtype=float, na_value=np.nan), area
            )

    nbeds_eq = np.full(len(frame), np.nan)
    for code, (intercept, slope) in enumerate(
        zip((-2.19, -1.98, -1.36, -1.26), (2.08, 1.89, 1.49, 1.61), strict=True)
    ):
        nbeds_eq = np.where(dwelling == code, intercept + slope * occupants, nbeds_eq)
    size = 0.5 + 0.25 * nbeds_eq / 3 + 0.25 * area / 1920

    lighting = _option(
        frame,
        "in.lighting",
        {
            "100% CFL": 0.25,
            "100% Incandescent": 1,
            "100% LED": 1 / 6,
            "20% LED": 0.8 + 0.2 / 6,
            "60% CFL": 0.4 + 0.6 / 4,
            "None": 0,
        },
    )
    usage = _option(frame, "in.lighting_other_use", {"100% Usage": 1, "95% Usage": 0.95, "None": 0})
    exterior = _scaled(_scaled(100 + 0.05 * area, lighting), usage)
    exterior = np.where((lighting == 0) | (occupants == 0), 0, exterior)
    holiday = _option(frame, "in.holiday_lighting", {"No Exterior Use": 0, "None": 0})

    pool = _option(frame, "in.misc_pool", {"Has Pool": 1, "None": 0})
    pump = _option(
        frame,
        "in.misc_pool_pump",
        {"1.0 HP Pump": 1, "0.75 HP Pump": 0.75, "National Average": 0.075, "None": 0},
    )
    heater_codes = {
        "Electricity": (1, 0),
        "Electric Heat Pump": (0.2, 0),
        "Natural Gas": (0, 1),
        "Electric, 78F": (0.8, 0),
        "Electric, Covered": (0.3, 0),
        "Electric, Covered, 78F": (0.2, 0),
        "Gas, 78F": (0, 0.8),
        "Gas, Covered": (0, 0.3),
        "Gas, Covered, 78F": (0, 0.2),
        "None": (0, 0),
        "Other Fuel": (0, 0),
        "Solar": (0, 0),
        "Unheated": (0, 0),
    }
    pool_e = _option(
        frame, "in.misc_pool_heater", {key: value[0] for key, value in heater_codes.items()}
    )
    pool_g = _option(
        frame, "in.misc_pool_heater", {key: value[1] for key, value in heater_codes.items()}
    )
    spa = _option(
        frame,
        "in.misc_hot_tub_spa",
        {"Electricity": 1, "Natural Gas": 2, "None": 0, "Other Fuel": 0},
    )
    spa_pump = np.where(np.isnan(spa), np.nan, spa != 0)
    spa_e = np.where(np.isnan(spa), np.nan, spa == 1)
    spa_g = np.where(np.isnan(spa), np.nan, spa == 2)
    well = _option(
        frame,
        "in.misc_well_pump",
        {"Typical Efficiency": 1, "High Efficiency": 0.67, "National Average": 0.127, "None": 0},
    )

    hours = {f"Hour{hour}": hour for hour in range(24)}
    bath_hour = _option(frame, "in.bathroom_spot_vent_hour", hours)
    range_hour = _option(frame, "in.range_spot_vent_hour", hours)
    baths = np.floor(bedrooms / 2 + 0.5)
    vacant = _option(frame, "in.vacancy_status", {"Occupied": 0, "Vacant": 1})
    outage = (
        _option(frame, "in.power_outage", {"None": 0, "Summer": 1})
        if "in.power_outage" in frame
        else np.zeros(len(frame))
    )

    values = {
        "extra_exterior_annual_kwh": exterior,
        "extra_holiday_daily_kwh": holiday,
        "extra_holiday_start_day": np.full(len(frame), 328),  # Nov 24, 2018
        "extra_holiday_end_day": np.full(len(frame), 6),
        "extra_pool_pump_annual_kwh": _scaled(_scaled(158.6 / 0.070 * size, pump), pool),
        "extra_pool_heater_annual_kwh": _scaled(_scaled(8.3 / 0.004 * size, pool_e), pool),
        "extra_pool_heater_annual_gas_kwh": _scaled(
            _scaled(3 / 0.014 * size * _THERM_TO_KWH, pool_g), pool
        ),
        "extra_spa_pump_annual_kwh": _scaled(59.5 / 0.059 * size, spa_pump),
        "extra_spa_heater_annual_kwh": _scaled(49 / 0.048 * size, spa_e),
        "extra_spa_heater_annual_gas_kwh": _scaled(0.87 / 0.011 * size * _THERM_TO_KWH, spa_g),
        "extra_well_pump_annual_kwh": np.where(
            occupants == 0, 0, _scaled(50.8 / 0.127 * size, well)
        ),
        "extra_bath_fan_power_w": 15 * baths,
        "extra_range_fan_power_w": np.full(len(frame), 30),
        "extra_bath_fan_flow_m3_s": np.round(50 * baths * _CFM_TO_M3_S, 5),
        "extra_range_fan_flow_m3_s": np.full(len(frame), round(100 * _CFM_TO_M3_S, 5)),
        "extra_bath_fan_start_hour": bath_hour,
        "extra_range_fan_start_hour": range_hour,
        "extra_vacant": vacant,
        # ScheduleRuleset unavailable periods follow the schedule's civil clock;
        # endpoints are start-inclusive/end-exclusive, including partial days.
        "extra_outage_start_quarter": np.where(
            outage == 0, -1, np.where(outage == 1, 181 * 96 + 5 * 4, np.nan)
        ),
        "extra_outage_end_quarter": np.where(
            outage == 0, -1, np.where(outage == 1, 211 * 96 + 14 * 4, np.nan)
        ),
    }
    for end_use, label, national, therms in (
        ("grill", "Gas Grill", 0.029, 0.87 / 0.029),
        ("lighting", "Gas Lighting", 0.012, 0.22 / 0.012),
        ("fireplace", "Gas Fireplace", 0.032, 1.95 / 0.032),
    ):
        multiplier = _option(
            frame, "in.misc_gas_" + end_use, {label: 1, "National Average": national, "None": 0}
        )
        values["extra_gas_" + end_use + "_annual_kwh"] = np.where(
            occupants == 0, 0, _scaled(therms * size * _THERM_TO_KWH, multiplier)
        )
    # internal_gains.rb: signed sensible gains, 60% radiant/40% convective;
    # latent is independent. Power outages do not suppress this schedule.
    multiplier = (
        supplied["general_water_use_usage_multiplier"].detach().cpu().numpy()
        if "general_water_use_usage_multiplier" in supplied
        else 1.0
    )
    for component, budget in (
        ("sensible", -1227 - 409 * nbeds_eq),
        ("latent", 1245 + 415 * nbeds_eq),
    ):
        values["extra_water_" + component + "_daily_wh"] = np.where(
            occupants == 0, 0, budget * (_THERM_TO_KWH / 100) * multiplier
        )
    distribution = _option(
        frame,
        "in.hot_water_distribution",
        {
            "Uninsulated": 0,
            "R-2": 0,
            "R-2, Timer": 1,
            "R-5, Timer": 1,
            "R-2, Demand": 2,
        },
    )
    fixture_usage = base("fixtures_usage_multiplier", "in.hot_water_fixtures")
    values["extra_recirc_demand"] = distribution == 2
    # hotwater_appliances.rb:get_hwdist_recirc_pump_energy; default pump is 50 W.
    values["extra_recirc_annual_kwh"] = np.where(
        distribution == 0,
        0,
        np.where(
            distribution == 1,
            8.76 * 50,
            np.where(distribution == 2, 0.15 * 50 * fixture_usage, np.nan),
        ),
    )
    # Distribution waste uses the fixture realization and the same 105 F mixed
    # water target. Released options use default piping: standard length/reference
    # length = 1, or a 10 ft recirculation branch/reference length = 1.
    low_flow = base("fixtures_low_flow_fraction", "in.hot_water_fixtures")
    distribution_option, _ = _source(frame, "in.hot_water_distribution")
    system_factor = np.where(distribution_option.eq("R-5, Timer"), 1.0, 1.11)
    waste_factor = np.where(
        distribution == 0,
        1.0,
        np.where(np.isfinite(distribution), 0.25 + 0.75 * 0.1 * system_factor, np.nan),
    )
    values["extra_distribution_waste_gpd"] = np.where(
        occupants == 0,
        0,
        7.16 * occupants**0.7 * (1 - 0.05 * low_flow) * fixture_usage * waste_factor,
    )
    return {
        name: torch.as_tensor(value, device=device, dtype=dtype) for name, value in values.items()
    }


@lru_cache(maxsize=8)
def _templates(device: torch.device, dtype: torch.dtype) -> Tensor:
    data = json.loads(Path(__file__).with_name("prescribed_templates.json").read_text())[
        "templates"
    ]
    weekday = torch.tensor(
        [data[name]["weekday"] for name in _TEMPLATE_NAMES], device=device, dtype=dtype
    )
    weekend = torch.tensor(
        [data[name]["weekend"] for name in _TEMPLATE_NAMES], device=device, dtype=dtype
    )
    monthly = torch.tensor(
        [data[name]["monthly"] for name in _TEMPLATE_NAMES], device=device, dtype=dtype
    )
    daily = torch.stack(
        (weekday / weekday.sum(-1, keepdim=True), weekend / weekend.sum(-1, keepdim=True))
    )
    months = monthly / monthly.mean(-1, keepdim=True)
    return (daily[:, :, None, :] * months[None, :, :, None]).permute(0, 2, 3, 1).contiguous()


def expand_prescribed(
    parameters: Mapping[str, Tensor],
    quarter_indices: Tensor,
    *,
    dst: Tensor | None = None,
    calendar: Calendar | None = None,
    detailed: bool = True,
) -> dict[str, Tensor]:
    """Return [B,T,10] electric W, [B,T,5] gas W and local exhaust m3/s.

    Matching *_available masks distinguish unknown input from genuine zero.
    Daily/monthly normalization exactly follows MonthWeekdayWeekendSchedule:
    month factors have unit arithmetic mean, not day-weighted annual mean.
    Vacancy/outage suppression never rescales the remaining annual energy.
    All tensors must already share a device. Quarter zero is 00:00-00:15 Jan 1.
    """
    if quarter_indices.ndim != 2:
        raise ValueError("quarter_indices must have shape [batch, time]")
    q = quarter_indices.to(torch.long)
    dtype = parameters["extra_exterior_annual_kwh"].dtype

    def p(name: str, default: float = float("nan")) -> Tensor:
        value = parameters.get(name)
        if value is None:
            return torch.full((q.shape[0], 1), default, device=q.device, dtype=dtype)
        if value.shape != (q.shape[0],) or value.device != q.device:
            raise ValueError(f"{name} must have shape [batch] and share the quarter_indices device")
        return value[:, None]

    calendar = calendar or calendar_context(dict(parameters), q, dst)
    civil_day, hour = calendar.day, calendar.hour
    shape = _templates(q.device, dtype)[calendar.weekend.long(), calendar.month, hour]
    daily_kwh = torch.stack(
        (
            p("extra_exterior_annual_kwh") / 365,
            p("extra_holiday_daily_kwh"),
            p("extra_pool_pump_annual_kwh") / 365,
            p("extra_pool_heater_annual_kwh") / 365,
            p("extra_spa_pump_annual_kwh") / 365,
            p("extra_spa_heater_annual_kwh") / 365,
            p("extra_well_pump_annual_kwh") / 365,
        ),
        dim=-1,
    )
    electric = shape[..., :7] * daily_kwh * 1000
    holiday_start, holiday_end = p("extra_holiday_start_day"), p("extra_holiday_end_day")
    holiday_on = torch.where(
        holiday_start <= holiday_end,
        (civil_day >= holiday_start) & (civil_day <= holiday_end),
        (civil_day >= holiday_start) | (civil_day <= holiday_end),
    )
    electric[..., 1] *= holiday_on

    fan_hours = torch.stack(
        (p("extra_bath_fan_start_hour"), p("extra_range_fan_start_hour")), dim=-1
    )
    fan_shape = (hour[..., None] == fan_hours).to(dtype)
    fan_shape = torch.where(torch.isfinite(fan_hours), fan_shape, float("nan"))
    fan_power = torch.stack((p("extra_bath_fan_power_w"), p("extra_range_fan_power_w")), dim=-1)
    recirc_shape = torch.where(p("extra_recirc_demand") == 1, shape[..., 12], shape[..., 11])
    recirc = recirc_shape * p("extra_recirc_annual_kwh") * (1000 / 365)
    electric = torch.cat((electric, fan_shape * fan_power, recirc[..., None]), dim=-1)
    gas_daily = (
        torch.stack(
            (
                p("extra_pool_heater_annual_gas_kwh"),
                p("extra_spa_heater_annual_gas_kwh"),
                p("extra_gas_grill_annual_kwh"),
                p("extra_gas_lighting_annual_kwh"),
                p("extra_gas_fireplace_annual_kwh"),
            ),
            dim=-1,
        )
        / 365
    )
    gas = shape[..., [3, 5, 7, 8, 9]] * gas_daily * 1000
    exhaust = fan_shape * torch.stack(
        (p("extra_bath_fan_flow_m3_s"), p("extra_range_fan_flow_m3_s")), dim=-1
    )

    outage = calendar.outage
    base_valid = calendar.valid & calendar.outage_known
    vacant = p("extra_vacant")
    vacancy_sensitive = torch.tensor(
        [True, True, False, False, False, False, True, True, True, True], device=q.device
    )
    electric_valid = base_valid[..., None] & (
        torch.isfinite(vacant)[..., None] | ~vacancy_sensitive
    )
    electric = torch.where(
        outage[..., None] | ((vacant == 1)[..., None] & vacancy_sensitive), 0, electric
    )
    gas_vacancy = q.new_tensor([False, False, True, True, True], dtype=torch.bool)
    gas = torch.where(outage[..., None] | ((vacant == 1)[..., None] & gas_vacancy), 0, gas)
    exhaust = torch.where((outage | (vacant == 1))[..., None], 0, exhaust)
    electric = torch.where(electric_valid, electric, float("nan"))
    gas = torch.where(
        base_valid[..., None] & (torch.isfinite(vacant)[..., None] | ~gas_vacancy),
        gas,
        float("nan"),
    )
    exhaust = torch.where((base_valid & torch.isfinite(vacant))[..., None], exhaust, float("nan"))
    water_shape = torch.where(vacant == 1, 0.0, shape[..., 10])
    water_shape = torch.where(calendar.valid & torch.isfinite(vacant), water_shape, torch.nan)
    sensible = water_shape * p("extra_water_sensible_daily_wh")
    latent = water_shape * p("extra_water_latent_daily_wh")
    fireplace = gas[..., 4]
    zero = torch.zeros_like(sensible)
    gains = torch.stack(
        (
            0.6 * sensible + 0.3 * fireplace,
            0.4 * sensible + 0.2 * fireplace,
            latent + 0.1 * fireplace,
            zero,
        ),
        -1,
    )
    if not detailed:
        return {
            "electric_w": electric.sum(-1),
            "natural_gas_w": gas.sum(-1),
            "conditioned_gains_w": gains,
            "local_exhaust_m3_s": exhaust.sum(-1),
        }
    return {
        "extra_conditioned_gains_w": gains,
        "extra_equipment_electric_w": electric,
        "extra_equipment_electric_available": torch.isfinite(electric),
        "extra_equipment_natural_gas_w": gas,
        "extra_equipment_natural_gas_available": torch.isfinite(gas),
        "local_exhaust_m3_s": exhaust,
        "local_exhaust_available": torch.isfinite(exhaust),
    }
