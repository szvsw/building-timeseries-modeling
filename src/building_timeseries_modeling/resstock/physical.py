"""The model's physical inputs, distinct from electrical/fuel accounting.

Fixed release locations need only conditioned-space and garage prescribed gains.
Refrigeration, HVAC/duct and water-heater exchanges depend on the response and
are deliberately absent here. No observed response or power history enters x.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .airflow_features import CFM_TO_M3_S, expand_airflow
from .calendar import calendar_context
from .controls import CALENDAR_FIELDS, CONTROL_FIELDS, controls
from .prescribed import expand_prescribed

FUELS = ("electricity", "natural_gas", "propane", "fuel_oil")
GAIN_COMPONENTS = ("radiant", "convective", "latent", "visible")
WEATHER_CHANNELS = (
    "dry_bulb_c",
    "relative_humidity_pct",
    "wind_m_s",
    "ghi_w_m2",
    "dni_w_m2",
    "dhi_w_m2",
)
PHYSICAL_CHANNELS = (
    *(
        f"{space}_{component}_w"
        for space in ("conditioned", "garage")
        for component in GAIN_COMPONENTS
    ),
    "clothes_washer_hot_water_l_s",
    "dishwasher_hot_water_l_s",
    "fixtures_mixed_water_l_s",
    *CONTROL_FIELDS,
    "local_exhaust_m3_s",
    "whole_house_ventilation_operation",
    "natural_ventilation_available_area_m2",
    "natural_ventilation_control_override",
    *CALENDAR_FIELDS,
)
MODEL_CHANNELS = (*WEATHER_CHANNELS, *PHYSICAL_CHANNELS)


@dataclass(frozen=True)
class ModelFeatures:
    values: Tensor  # [B,T,23], in PHYSICAL_CHANNELS order; weather is added by loader
    prescribed_w: Tensor  # [B,T,4], FUELS order; never an NN input


def activity_weights(
    p: dict[str, Tensor], d: dict[str, Tensor], inverse_hours: Tensor | None
) -> Tensor:
    """Prepare [state,12 drivers,16 outputs] once, in normalized-activity units.

    Columns: eight gain components, three water flows, dryer exhaust, four fuels.
    The twelve drivers are the eleven joint activities and occupancy fraction.
    Source budgets/partitions stay readable in rules.py; this is just their linear
    assembly. No schedule values, weather or model responses are cached here.
    """
    electric, fuel = d["annual_electric_kwh"] * 1000, d["annual_fuel_kwh"] * 1000
    weights = electric.new_zeros((len(electric), 12, 16))
    fractions = d["gain_fractions"][..., [0, 1, 2, 4]]
    for end_use, driver in enumerate((0, 1, 2, 3, 4, 5, 6, 6, 7)):
        location = slice(4, 8) if end_use == 7 else slice(0, 4)
        weights[:, driver, location] += (electric[:, end_use] + fuel[:, end_use])[
            :, None
        ] * fractions[:, end_use]
        weights[:, driver, 12] += electric[:, end_use]
    for end_use, driver, name in ((1, 1, "cd_fuel_code"), (3, 3, "cooking_fuel_code")):
        for code in (1, 2, 3):
            weights[:, driver, 12 + code] += torch.where(p[name] == code, fuel[:, end_use], 0.0)
    water = torch.cat((d["hot_water_gpd"], d["fixtures_mixed_water_gpd"][:, None]), -1)
    water[:, 2] += p["extra_distribution_waste_gpd"]
    for i in range(3):
        weights[:, 8 + i, 8 + i] = water[:, i] * (365 * 3.785411784 / 3600)
    metabolic = d["people_count"] * d["people_activity_w_per_person"]
    sensible = metabolic * d["people_sensible_fraction"]
    radiant = sensible * d["people_radiant_parameter"]
    weights[:, 11, :4] = torch.stack(
        (radiant, sensible - radiant, metabolic - sensible, torch.zeros_like(sensible)), -1
    )
    dryer = (
        100
        * CFM_TO_M3_S
        * 365
        * p["cd_usage_multiplier"]
        * p["cd_present"]
        * p["cd_is_vented"]
        * (p["occupants"] > 0)
    )
    # Supported selected locations are conditioned. airflow.rb rounds the raw
    # schedule's exhaust coefficient to five decimal places, before playback.
    if inverse_hours is not None:
        inverse = inverse_hours[:, 1]
        dryer = torch.where(inverse > 0, torch.round(dryer * inverse * 1e5) / 1e5 / inverse, 0.0)
        dryer = torch.where(
            torch.isfinite(inverse)
            | (p["cd_present"] == 0)
            | (p["cd_is_vented"] == 0)
            | (p["occupants"] == 0),
            dryer,
            torch.nan,
        )
    weights[:, 1, 11] = dryer
    return weights


def expand_model(
    p: dict[str, Tensor],
    weights: Tensor,
    activity: Tensor,
    occupancy: Tensor,
    available: Tensor,
    quarters: Tensor,
    *,
    inverse_hours: Tensor | None,
    validated: bool = False,
    dst: Tensor | None = None,
    setpoint_overrides: dict[str, Tensor] | None = None,
    daily_mean_temperature_c: Tensor | None = None,
    apply_dr: bool = True,
) -> ModelFeatures:
    """Direct aggregate path. ``validated`` is only for pre-screened residencies.

    The default path keeps unknown active drivers as NaN in their dependent
    outputs. Residency admission calls that path once over complete stored
    windows, excludes incomplete windows, then skips these checks in minibatches.
    """
    if inverse_hours is not None:
        if not validated:
            inconsistent_zero = (inverse_hours[:, None] == 0) & (activity != 0)
            activity = torch.where(inconsistent_zero, torch.nan, activity)
        activity = activity * inverse_hours[:, None]
    drivers = torch.cat((activity, occupancy[..., None]), -1).to(weights.dtype)
    if validated:
        linear = torch.bmm(torch.nan_to_num(drivers), weights)
    else:
        bad = ~torch.isfinite(drivers) | (drivers < 0) | ~available[:, None]
        bad[..., -1] |= occupancy > 1
        clean_weights = torch.nan_to_num(weights)
        linear = torch.bmm(torch.where(bad, 0.0, drivers), clean_weights)
        missing = torch.bmm(bad.to(weights.dtype), (weights != 0).to(weights.dtype)) > 0
        missing |= ~torch.isfinite(weights).all(1)[:, None]
        linear = torch.where(missing, torch.nan, linear)
    calendar = calendar_context(p, quarters, dst)
    control = controls(
        p,
        quarters,
        calendar=calendar,
        setpoint_overrides=setpoint_overrides,
        daily_mean_temperature_c=daily_mean_temperature_c,
        apply_dr=apply_dr,
    )
    extra = expand_prescribed(p, quarters, calendar=calendar, detailed=False)
    airflow = expand_airflow(p, quarters, calendar=calendar, detailed=False)
    conditioned = (
        linear[..., :4] + extra["conditioned_gains_w"] + airflow["mechanical_ventilation_gains_w"]
    )
    values = torch.cat(
        (
            conditioned,
            linear[..., 4:11],
            torch.stack([control[name] for name in CONTROL_FIELDS], -1),
            (linear[..., 11] + extra["local_exhaust_m3_s"])[..., None],
            airflow["mechanical_ventilation_operation"][..., None],
            airflow["natural_ventilation_available_opening_area_m2"][..., None],
            airflow["natural_ventilation_control_override"][..., None],
            calendar.phase,
        ),
        -1,
    )
    prescribed = linear[..., 12:16] + torch.stack(
        (
            extra["electric_w"] + airflow["mechanical_ventilation_electric_w"],
            extra["natural_gas_w"],
            torch.zeros_like(quarters),
            torch.zeros_like(quarters),
        ),
        -1,
    )
    return ModelFeatures(values, prescribed)
