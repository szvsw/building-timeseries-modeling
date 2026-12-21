"""Small numerical airflow inputs for the pinned 2025_Release_1 constructor.

These are permissions and physical descriptors, never realized window opening
or indoor-state-dependent infiltration. Source rules: airflow.rb:406-676,
hvac.rb:get_building_america_hvac_seasons, defaults.rb:409-411, and the release
options_lookup.tsv. In particular the option labelled ``7 days/wk`` only sets
the operable fraction; the constructed HPXML defaults to three days/week.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .calendar import Calendar, calendar_context
from .static_state import _source

CFM_TO_M3_S = 0.0004719474432
FT2_TO_M2 = 0.09290304
_MECHANICAL = {
    "None": (0.0, 0.0, 0.0, 0.0),
    "Exhaust": (1.0, 0.0, 0.0, 0.0),
    "Supply": (0.0, 1.0, 0.0, 0.0),
    "HRV, 60%": (1.0, 1.0, 0.60, 0.0),
    "ERV, 72%": (1.0, 1.0, 0.72, 0.48),
}
_DESCRIPTORS = (
    "infiltration_ach50",
    "window_area_m2",
    "window_operable_fraction",
    "window_opening_capacity_m2",
    "mechanical_ventilation_flow_m3_s",
    "mechanical_ventilation_exhaust",
    "mechanical_ventilation_supply",
    "mechanical_ventilation_sensible_recovery",
    "mechanical_ventilation_total_recovery",
    "mechanical_ventilation_fan_power_w",
    "natural_ventilation_days_per_week",
)


def _numeric(rows: pd.DataFrame, name: str) -> np.ndarray:
    value, _ = _source(rows, name)
    return cast(pd.Series, pd.to_numeric(value, errors="coerce")).to_numpy(dtype=np.float64)


def _cooling_months(monthly_c: np.ndarray, cold_design: np.ndarray) -> np.ndarray:
    """Literal northern-hemisphere Building America month rule from hvac.rb."""
    heating = monthly_c < ((66 - 32) * 5 / 9)
    cooling = ~heating
    heating[:, [0, 11]] |= cold_design[:, None]
    cooling[:, [6, 7]] = True
    result = cooling | (~np.roll(heating, 1, axis=1) & heating)
    first = result.argmax(axis=1)
    result[np.arange(len(result)), (first - 1) % 12] = True
    return result.astype(np.float64)


def decode_airflow(
    rows: pd.DataFrame,
    *,
    base_parameters: Mapping[str, Tensor] | None = None,
    monthly_temperature_c: Tensor | np.ndarray | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Prepare 1D tensors from canonical CONUS selected-state metadata.

    Explicit optional preparation fields are ``natural_ventilation_days_per_week``,
    ``window_operable_fraction``, ``heating_design_temperature_c`` and twelve
    ``natural_ventilation_cooling_month_01`` ... ``_12`` flags. Unknown source
    descriptors remain NaN. When the heating design temperature is missing, only
    cooling-season months invariant to its two possible rule branches are known.
    Equipment cooling-season dates are deliberately not substituted here.
    """
    rows = rows.reset_index(drop=True)
    n = len(rows)
    if not n:
        raise ValueError("Provide at least one selected state")
    base_parameters = base_parameters or {}
    values: dict[str, Any] = {}
    infiltration, _ = _source(rows, "in.infiltration")
    values["infiltration_ach50"] = cast(
        pd.Series,
        pd.to_numeric(
            infiltration.astype("string").str.extract(r"^([\d.]+) ACH50$", expand=False),
            errors="coerce",
        ),
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    area = _numeric(rows, "out.params.window_area..ft2") * FT2_TO_M2
    natural, _ = _source(rows, "in.natural_ventilation")
    supported = {"None": 0.0, "Cooling Season, 7 days/wk": 0.67}
    if (natural.notna() & ~natural.isin(supported)).any():
        raise ValueError("Unsupported natural-ventilation option")
    operable = natural.map(supported).to_numpy(dtype=np.float64)
    days = np.where(natural.eq("None"), 0.0, np.where(natural.notna(), 3.0, np.nan))
    for name, fallback, maximum in (
        ("window_operable_fraction", operable, 1),
        ("natural_ventilation_days_per_week", days, 7),
    ):
        if name in rows:
            explicit = _numeric(rows, name)
            finite = np.isfinite(explicit)
            invalid = finite & ((explicit < 0) | (explicit > maximum))
            if name.endswith("days_per_week"):
                invalid |= finite & (explicit != np.floor(explicit))
            if invalid.any():
                raise ValueError(f"Invalid {name}")
            fallback[:] = np.where(finite, explicit, fallback)
    values["window_area_m2"] = area
    values["window_operable_fraction"] = operable
    # Source assumption: half of operable area can open, of which 20% is open.
    values["window_opening_capacity_m2"] = np.where(operable == 0, 0, area * operable * 0.1)
    values["natural_ventilation_days_per_week"] = days
    mechanical, _ = _source(rows, "in.mechanical_ventilation")
    if (mechanical.notna() & ~mechanical.isin(_MECHANICAL)).any():
        raise ValueError("Unsupported mechanical-ventilation option")
    flow = _numeric(rows, "out.params.flow_rate_mechanical_ventilation..cfm") * CFM_TO_M3_S
    values["mechanical_ventilation_flow_m3_s"] = np.where(mechanical.eq("None"), 0, flow)
    fan_w_per_cfm = mechanical.map(
        {"None": 0, "Exhaust": 0.35, "Supply": 0.35, "HRV, 60%": 1, "ERV, 72%": 1}
    ).to_numpy(dtype=np.float64)
    # defaults.rb rounds non-shared rated fan power to two decimal places.
    values["mechanical_ventilation_fan_power_w"] = np.where(
        mechanical.eq("None"), 0, np.round(flow / CFM_TO_M3_S * fan_w_per_cfm, 2)
    )
    for i, name in enumerate(("exhaust", "supply", "sensible_recovery", "total_recovery")):
        values["mechanical_ventilation_" + name] = mechanical.map(
            {label: entry[i] for label, entry in _MECHANICAL.items()}
        ).to_numpy(dtype=np.float64)
    months = np.full((n, 12), np.nan)
    if monthly_temperature_c is not None:
        monthly = (
            monthly_temperature_c.detach().cpu().numpy()
            if isinstance(monthly_temperature_c, Tensor)
            else np.asarray(monthly_temperature_c)
        )
        if monthly.shape != (n, 12) or not np.isfinite(monthly).all():
            raise ValueError("Provide twelve finite construction-climate temperatures per state")
        design = _numeric(rows, "heating_design_temperature_c")
        low = _cooling_months(monthly, np.ones(n, dtype=bool))
        high = _cooling_months(monthly, np.zeros(n, dtype=bool))
        months = np.where(
            np.isfinite(design[:, None]),
            np.where((design < 15)[:, None], low, high),
            np.where(low == high, low, np.nan),
        )
    for i in range(12):
        name = f"natural_ventilation_cooling_month_{i + 1:02d}"
        if name in rows:
            explicit = _numeric(rows, name)
            if (np.isfinite(explicit) & ~np.isin(explicit, [0, 1])).any():
                raise ValueError(f"Invalid {name}")
            months[:, i] = explicit
        values[name] = months[:, i]
    for name in ("occupants", "dst_start_day", "dst_end_day"):
        if name in base_parameters:
            value = base_parameters[name].detach().cpu().numpy()
        elif name == "occupants":
            value = _numeric(rows, "in.occupants")
        elif name in rows:
            value = _numeric(rows, name)
        else:
            value = np.zeros(n)
        values[name] = value
    # Reuse rows.py's dated, selected-state resolution. These optional inputs
    # default to no unavailable periods when the decoder is used on its own.
    for mode in ("heating", "cooling"):
        for suffix in ("start_day", "end_day", "unresolved"):
            name = f"{mode}_unavailable_{suffix}"
            values[name] = (
                base_parameters[name].detach().cpu().numpy()
                if name in base_parameters
                else np.zeros(n)
            )
    return {
        "airflow_" + name: torch.as_tensor(value, device=device, dtype=dtype)
        for name, value in values.items()
    }


def expand_airflow(
    parameters: Mapping[str, Tensor],
    quarter_indices: Tensor,
    *,
    dst: Tensor | None = None,
    calendar: Calendar | None = None,
    detailed: bool = True,
) -> dict[str, Tensor]:
    """Expand allowed natural ventilation; actual opening/flow remains a response.

    Parameters have already been gathered to the requested batch. The supported
    calendar is local-standard 2018, with explicit DST selecting civil weekdays.
    No weather-dependent airflow or unknown geometry is invented.
    """
    if quarter_indices.ndim != 2 or quarter_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Provide integer quarter_indices [batch,time]")
    q = quarter_indices.long()

    def p(name: str) -> Tensor:
        value = parameters["airflow_" + name]
        if value.shape != (len(q),) or value.device != q.device:
            raise ValueError(f"{name} must match the batch shape/device")
        return value

    clock_parameters = {
        **parameters,
        **{name: parameters["airflow_" + name] for name in ("dst_start_day", "dst_end_day")},
    }
    calendar = calendar or calendar_context(clock_parameters, q, dst)
    calendar_valid = calendar.valid
    local_day, month = calendar.day - 1, calendar.month
    season = torch.stack([p(f"natural_ventilation_cooling_month_{i:02d}") for i in range(1, 13)], 1)
    season = season.gather(1, month)
    # Mon, Wed, Fri, Sat, Tue, Thu, Sun, per airflow.rb.
    rank = q.new_tensor([1, 5, 2, 6, 3, 4, 7])[local_day.remainder(7)]
    days = p("natural_ventilation_days_per_week")[:, None]
    operable = p("window_operable_fraction")[:, None]
    occupants = p("occupants")[:, None]
    # Either HVAC mode's unavailable period bypasses the ordinary cooling
    # season/humidity restriction; it retains the regular weekday schedule.
    hvac_unavailable = torch.zeros_like(q, dtype=torch.bool)
    unavailable_known = torch.ones_like(q, dtype=torch.bool)
    for mode in ("heating", "cooling"):
        start = p(f"{mode}_unavailable_start_day")[:, None]
        end = p(f"{mode}_unavailable_end_day")[:, None]
        absent = (start == 0) & (end == 0)
        known = (p(f"{mode}_unavailable_unresolved")[:, None] == 0) & (
            absent
            | (
                (start >= 1)
                & (start <= 365)
                & (end >= 1)
                & (end <= 365)
                & (start == start.floor())
                & (end == end.floor())
            )
        )
        in_period = torch.where(
            start <= end,
            (local_day + 1 >= start) & (local_day + 1 <= end),
            (local_day + 1 >= start) | (local_day + 1 <= end),
        )
        hvac_unavailable |= known & ~absent & in_period
        unavailable_known &= known
    outage, outage_known = calendar.outage, calendar.outage_known
    season_allowed = (season > 0) | hvac_unavailable | outage
    season_known = season_allowed | (torch.isfinite(season) & unavailable_known & outage_known)
    # Pinned Summer power-outage option explicitly makes natural ventilation
    # always available, including days outside its ordinary weekday schedule.
    weekday_allowed = (rank <= days) | outage
    weekday_known = weekday_allowed | (torch.isfinite(days) & outage_known)
    known_off = (operable == 0) | (occupants == 0)
    valid = calendar_valid & (
        known_off
        | (
            torch.isfinite(operable)
            & torch.isfinite(occupants)
            & (
                (weekday_known & ~weekday_allowed)
                | (season_known & ~season_allowed)
                | (weekday_known & season_known)
            )
        )
    )
    allowed = ~known_off & weekday_allowed & season_allowed
    permission = torch.where(valid, allowed.float(), torch.nan)
    output = {"airflow_" + name: p(name) for name in _DESCRIPTORS} if detailed else {}
    override = torch.where(
        hvac_unavailable | outage,
        1.0,
        torch.where(unavailable_known & outage_known, 0.0, torch.nan),
    )
    output["natural_ventilation_control_override"] = torch.where(
        calendar_valid, override, torch.nan
    )
    flow = p("mechanical_ventilation_flow_m3_s")[:, None]
    operation = torch.where(
        flow == 0,
        0.0,
        torch.where(outage_known & torch.isfinite(flow), (~outage).float(), torch.nan),
    )
    output["mechanical_ventilation_operation"] = torch.where(calendar_valid, operation, torch.nan)
    output["natural_ventilation_permission"] = permission
    output["natural_ventilation_permission_valid"] = valid
    area = p("window_opening_capacity_m2")[:, None]
    output["natural_ventilation_available_opening_area_m2"] = torch.where(
        permission == 0, 0.0, area * permission
    )
    fan = p("mechanical_ventilation_fan_power_w")[:, None].expand_as(q)
    fan = torch.where(outage_known | (fan == 0), torch.where(outage, 0.0, fan), torch.nan)
    fan = torch.where(calendar_valid, fan, torch.nan)
    output["mechanical_ventilation_electric_w"] = fan
    # airflow.rb:add_mech_vent_fan_power sends all retained fan heat to the
    # convective component: exhaust 0%, supply 100%, balanced HRV/ERV 50%.
    fraction = p("mechanical_ventilation_supply")[:, None] * (
        1 - 0.5 * p("mechanical_ventilation_exhaust")[:, None]
    )
    convective = torch.where((fraction == 0) | (fan == 0), 0.0, fan * fraction)
    zero = torch.zeros_like(fan)
    gains = torch.stack((zero, convective, zero, zero), dim=-1)
    gains = torch.where(calendar_valid[..., None], gains, torch.nan)
    output["mechanical_ventilation_gains_w"] = gains
    output["mechanical_ventilation_gains_valid"] = torch.isfinite(gains)
    return output
