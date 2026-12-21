"""Batched ordinary and demand-response thermostat controls, release 2025_Release_1.

This new semantic interface consumes compact numeric parameters, not model graphs.
The hot path uses Torch only. Rows and shared climate facts must be resolved before
calling it; no source files, weather years or option strings are read here.

Primary rules: ResStockArguments/measure.rb:559-578; HPXMLtoOpenStudio/resources/
hvac.rb:1581-1798; defaults.rb:2447-2505,6118-6125. Offset templates are the eight
unshifted direction patterns in resources/options_lookup.tsv. Their integer-hour
shifts apply equally to weekday and weekend patterns unless explicitly overridden.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .calendar import Calendar, calendar_context

TEMPLATE_CODES = {
    "none": 0,
    "day_setback": 1,
    "night_setback": 2,
    "day_night_setback": 3,
    "day_setup": 4,
    "night_setup": 5,
    "day_night_setup": 6,
    "day_setup_night_setback": 7,
}
CONTROL_FIELDS = (
    "heating_setpoint_c",
    "cooling_setpoint_c",
    "heating_permission",
    "cooling_permission",
)
CALENDAR_FIELDS = (
    "time_of_day_sin",
    "time_of_day_cos",
    "day_of_year_sin",
    "day_of_year_cos",
)


def _parameter(
    params: dict[str, Tensor],
    name: str,
    quarters: Tensor,
    default: float | bool,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    value = params.get(name)
    if value is None:
        return torch.full((quarters.shape[0], 1), default, dtype=dtype, device=quarters.device)
    if value.shape != (quarters.shape[0],):
        raise ValueError(f"{name} must have shape [batch]")
    if value.device != quarters.device:
        raise ValueError(f"{name} and quarter_indices must already share a device")
    return value.to(dtype=dtype)[:, None]


def _date_interval(day: Tensor, start: Tensor, end: Tensor) -> Tensor:
    ordinary = (day >= start) & (day <= end)
    wrapped = (day >= start) | (day <= end)
    return torch.where(start <= end, ordinary, wrapped)


def _directions(code: Tensor, hour: Tensor, weekend: Tensor) -> Tensor:
    day = ((hour >= 9) & (hour < 17) & ~weekend).to(torch.float32)
    night = ((hour < 7) | (hour >= 22)).to(torch.float32)
    result = torch.zeros_like(day)
    result = torch.where(code == 1, -day, result)
    result = torch.where(code == 2, -night, result)
    result = torch.where(code == 3, -day - night, result)
    result = torch.where(code == 4, day, result)
    result = torch.where(code == 5, night, result)
    result = torch.where(code == 6, day + night, result)
    return torch.where(code == 7, day - night, result)


def _demand_response(
    params: dict[str, Tensor],
    source_quarters: Tensor,
    heating_f: Tensor,
    cooling_f: Tensor,
    daily_mean_temperature_c: Tensor | None,
    calendar: Calendar,
) -> tuple[Tensor, Tensor, Tensor]:
    """Modify the ordinary source schedule before detailed-file clock playback.

    ``source_quarters`` are the indices of the detailed schedule selected at the
    caller's local-standard time (including its schedule-playback DST adjustment).
    The DR event window has its own release DST adjustment. This preserves the
    original order instead of accidentally applying that shift twice to an event.
    """
    q = source_quarters
    p = lambda name, default=0.0: _parameter(params, name, q, default)  # noqa: E731
    enabled = p("dr_enabled").bool()
    day = calendar.day
    month = calendar.month + 1
    summer = (month >= 6) & (month <= 9)
    winter = (month <= 3) | (month == 12)
    hours = {}
    for edge in ("start", "end"):
        hours[edge] = torch.where(
            summer,
            p(f"dr_summer_{edge}_hour"),
            torch.where(winter, p(f"dr_winter_{edge}_hour"), p(f"dr_intermediate_{edge}_hour")),
        )
    start_day, end_day = p("dst_start_day"), p("dst_end_day")
    event_dst = (start_day != 0) & (end_day != 0) & _date_interval(day, start_day, end_day - 1)
    event_start = 4 * (hours["start"] + event_dst.to(torch.float32)) + p("dr_shift_steps")
    event_end = 4 * (hours["end"] + event_dst.to(torch.float32)) + p("dr_shift_steps")
    within_day = torch.remainder(q, 96)
    peak = enabled & (within_day >= event_start) & (within_day < event_end)
    pre_peak = (
        enabled & (within_day >= event_start - p("dr_pre_peak_steps")) & (within_day < event_start)
    )
    if daily_mean_temperature_c is None:
        temperature = torch.full_like(heating_f, torch.nan)
    else:
        if (
            daily_mean_temperature_c.shape != (q.shape[0], 365)
            or daily_mean_temperature_c.device != q.device
        ):
            raise ValueError("daily_mean_temperature_c must be [batch,365] on the input device")
        temperature = torch.gather(daily_mean_temperature_c, 1, (day - 1).long())
    preheat = pre_peak & (temperature < 10.0)  # 50 F
    precool = pre_peak & (temperature > 20.0)  # 68 F; endpoints do neither.
    heating_f = torch.where(
        preheat, (heating_f + p("dr_pre_peak_offset_f")).clamp(55, 82), heating_f
    )
    cooling_f = torch.where(preheat, torch.maximum(cooling_f, heating_f), cooling_f)
    cooling_f = torch.where(
        precool, (cooling_f - p("dr_pre_peak_offset_f")).clamp(55, 82), cooling_f
    )
    heating_f = torch.where(precool, torch.minimum(heating_f, cooling_f), heating_f)
    heating_f = heating_f - peak * p("dr_peak_offset_f")
    cooling_f = cooling_f + peak * p("dr_peak_offset_f")
    return heating_f, cooling_f, ~pre_peak | torch.isfinite(temperature)


def controls(
    params: dict[str, Tensor],
    quarter_indices: Tensor,
    *,
    dst: Tensor | None = None,
    setpoint_overrides: dict[str, Tensor] | None = None,
    daily_mean_temperature_c: Tensor | None = None,
    year: int = 2018,
    calendar: Calendar | None = None,
    apply_dr: bool = True,
) -> dict[str, Tensor]:
    """Generate two effective setpoints, permissions and calendar tensors [B,T].

    Required ordinary fields are ``heating_setpoint_f``/``cooling_setpoint_f``;
    absent values use the release fallback 68/78 F. For each heating/cooling mode,
    optional fields are ``{mode}_offset_f``, ``{mode}_offset_template_code`` and
    ``{mode}_offset_shift_hours``. Weekend-specific versions named
    ``{mode}_weekend_setpoint_f``, ``{mode}_weekend_offset_f``,
    ``{mode}_weekend_template_code`` and ``{mode}_weekend_shift_hours`` override
    their weekday counterparts. Templates themselves already distinguish weekends.

    Season and unavailable intervals use inclusive day-of-year endpoints:
    ``{mode}_season_start_day/end_day`` default 1/365;
    ``{mode}_unavailable_start_day/end_day`` default 0/0 (none). Wrapped intervals
    are supported. ``{mode}_present`` defaults true. Unresolved availability must
    be flagged with ``{mode}_unavailable_unresolved``; it never becomes a zero.

    Optional ``thermostat_deadband_f`` defaults zero. A nonzero
    ``ceiling_fan_offset_f`` requires ``ceiling_fan_months`` [B,12] and applies only
    to occupied dwellings with ``ceiling_fan_present``. ``occupants`` defaults one;
    fan presence defaults true when an explicit nonzero offset is supplied.

    Override keys are heating_setpoint_c/cooling_setpoint_c [B,T], already effective
    and aligned to the requested local-standard intervals; NaN denotes no override.
    A finite override is authoritative after all ordinary/DR adjustments. Crossing
    resolution runs only where neither ordinary mode has a detailed override.
    ``{mode}_requires_setpoint_override`` flags configurations that
    the parameter path cannot represent. Missing required facts yield NaNs and
    explicit validity masks rather than misleading effective values.

    Prepared ``dr_*`` parameters add the selected release demand-response policy.
    Preconditioning uses ``daily_mean_temperature_c`` [B,365], the complete local
    daily means of the weather used to generate controls. They are gathered at the
    detailed schedule's source day, including playback DST. Missing daily weather
    invalidates preconditioning intervals, not known ordinary/peak-only intervals.
    Requested/template temperatures are intermediate values, not returned inputs.

    ``dst_start_day``/``dst_end_day`` are inclusive local-standard day-of-year
    endpoints, including wrapped ranges; 0/0 disables DST, also the default when
    both are absent. The explicit ``dst`` [B,T] argument overrides these dates.
    DST advances control schedule selection one hour, without shifting supplied
    activities. Returned calendar phases stay local-standard interval-end;
    q=0 ends at 00:15. The bounded calendar is 2018 (Monday Jan 1); unsupported
    years fail explicitly. No per-member loop or Tensor-to-Python value conversion
    occurs in this function.
    """
    if year != 2018:
        raise ValueError("This implementation supports only the explicit 2018 calendar")
    if quarter_indices.ndim != 2 or quarter_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("quarter_indices must be an integer tensor [batch,time]")
    q = quarter_indices.to(torch.int64)
    calendar = calendar or calendar_context(params, q, dst)
    calendar_valid = calendar.valid
    p = lambda name, default=0.0: _parameter(params, name, q, default)  # noqa: E731
    dst = calendar.dst
    selected_q, selected_day = calendar.civil_quarters, calendar.day
    hour, weekend = calendar.hour, calendar.weekend
    outputs: dict[str, Tensor] = {}
    requests, request_valid, seasons, overrides, override_masks = {}, {}, {}, {}, {}
    setpoint_overrides = setpoint_overrides or {}
    if set(setpoint_overrides) - {"heating_setpoint_c", "cooling_setpoint_c"}:
        raise ValueError("Unknown setpoint override key")
    # A fixed two-mode loop constructs batch-wide tensors; there is no row loop.
    for mode, fallback in (("heating", 68.0), ("cooling", 78.0)):
        base, magnitude = p(f"{mode}_setpoint_f", fallback), p(f"{mode}_offset_f")
        code, shift = p(f"{mode}_offset_template_code"), p(f"{mode}_offset_shift_hours")
        for name, target in (
            (f"{mode}_weekend_setpoint_f", "base"),
            (f"{mode}_weekend_offset_f", "magnitude"),
            (f"{mode}_weekend_template_code", "code"),
            (f"{mode}_weekend_shift_hours", "shift"),
        ):
            if name in params:
                replacement = p(name)
                if target == "base":
                    base = torch.where(weekend, replacement, base)
                elif target == "magnitude":
                    magnitude = torch.where(weekend, replacement, magnitude)
                elif target == "code":
                    code = torch.where(weekend, replacement, code)
                else:
                    shift = torch.where(weekend, replacement, shift)
        valid = (
            torch.isfinite(base)
            & torch.isfinite(magnitude)
            & torch.isfinite(shift)
            & (shift == torch.floor(shift))
            & (code >= 0)
            & (code <= 7)
            & (code == torch.floor(code))
        )
        direction = _directions(code, torch.remainder(hour - shift, 24), weekend)
        requests[mode] = base + magnitude * direction
        request_valid[mode] = valid & calendar_valid
        season_start, season_end = (
            p(f"{mode}_season_start_day", 1),
            p(f"{mode}_season_end_day", 365),
        )
        season_valid = (
            (season_start >= 1)
            & (season_start <= 365)
            & (season_end >= 1)
            & (season_end <= 365)
            & (season_start == torch.floor(season_start))
            & (season_end == torch.floor(season_end))
        )
        seasons[mode] = _date_interval(selected_day, season_start, season_end)
        unavailable_start, unavailable_end = (
            p(f"{mode}_unavailable_start_day"),
            p(f"{mode}_unavailable_end_day"),
        )
        no_unavailable = (unavailable_start == 0) & (unavailable_end == 0)
        unavailable_valid = no_unavailable | (
            (unavailable_start >= 1)
            & (unavailable_start <= 365)
            & (unavailable_end >= 1)
            & (unavailable_end <= 365)
            & (unavailable_start == torch.floor(unavailable_start))
            & (unavailable_end == torch.floor(unavailable_end))
        )
        unavailable = ~no_unavailable & _date_interval(
            selected_day, unavailable_start, unavailable_end
        )
        permission_valid = (
            season_valid
            & unavailable_valid
            & ~p(f"{mode}_unavailable_unresolved").bool()
            & calendar_valid
        )
        permission = seasons[mode] & ~unavailable & p(f"{mode}_present", True).bool()
        permission_valid &= calendar.outage_known | ~permission
        permission &= ~calendar.outage
        outputs[f"{mode}_permission"] = torch.where(permission_valid, permission.float(), torch.nan)
        outputs[f"{mode}_permission_valid"] = permission_valid
        override = setpoint_overrides.get(f"{mode}_setpoint_c")
        if override is None:
            override = torch.full_like(q, torch.nan, dtype=torch.float32)
        elif override.shape != q.shape or override.device != q.device:
            raise ValueError(f"{mode} override must match quarter_indices shape/device")
        overrides[mode] = override
        override_masks[mode] = torch.isfinite(override)
        request_valid[mode] &= (
            ~p(f"{mode}_requires_setpoint_override").bool() | p("dr_enabled").bool()
        )
        request_valid[mode] &= season_valid
    deadband = p("thermostat_deadband_f")
    heat = requests["heating"] - deadband / 2
    cool = requests["cooling"] + deadband / 2
    fan_offset = p("ceiling_fan_offset_f")
    request_valid["cooling"] &= torch.isfinite(fan_offset)
    needs_fan = (fan_offset != 0) & p("ceiling_fan_present", True).bool() & (p("occupants", 1) != 0)
    fan_months = params.get("ceiling_fan_months")
    if fan_months is None:
        fan_active = torch.zeros_like(q, dtype=torch.bool)
        request_valid["cooling"] &= ~needs_fan
    else:
        if fan_months.shape != (q.shape[0], 12) or fan_months.device != q.device:
            raise ValueError("ceiling_fan_months must have shape [batch,12] on the input device")
        fan_active = torch.gather(fan_months.bool(), 1, calendar.month)
    cool = cool + torch.where(needs_fan & fan_active, fan_offset, 0)
    dr_enabled = p("dr_enabled").bool()
    both_simple = (~override_masks["heating"] & ~override_masks["cooling"]) | dr_enabled
    crossing = (cool < heat) & both_simple
    equal_seasons = seasons["heating"] == seasons["cooling"]
    average = (heat + cool) / 2
    adjusted_heat = torch.where(equal_seasons, average, torch.where(seasons["heating"], heat, cool))
    adjusted_cool = torch.where(equal_seasons, average, torch.where(seasons["heating"], heat, cool))
    heat, cool = (
        torch.where(crossing, adjusted_heat, heat),
        torch.where(crossing, adjusted_cool, cool),
    )
    dr_valid = torch.ones_like(q, dtype=torch.bool)
    if apply_dr:
        heat, cool, dr_valid = _demand_response(
            params, selected_q, heat, cool, daily_mean_temperature_c, calendar
        )
    deadband_valid = torch.isfinite(deadband) & (deadband >= 0)
    coupled_valid = request_valid["heating"] & request_valid["cooling"] & deadband_valid
    for mode, value in (("heating", heat), ("cooling", cool)):
        simple_valid = (
            torch.where(both_simple, coupled_valid, request_valid[mode])
            & deadband_valid
            & torch.isfinite(value)
            & dr_valid
        )
        valid = (override_masks[mode] | simple_valid) & calendar_valid
        ordinary_c = (value - 32) * (5 / 9)
        # The DR generator first applies ordinary deadband; detailed schedule
        # export applies its half-deadband again and rounds Celsius to 4 places.
        detailed_c = torch.round(ordinary_c * 10000) / 10000
        detailed_c = detailed_c + (-1 if mode == "heating" else 1) * deadband * (5 / 18)
        detailed_c = torch.round(detailed_c * 10000) / 10000
        effective_c = torch.where(dr_enabled, detailed_c, ordinary_c)
        effective = torch.where(override_masks[mode], overrides[mode], effective_c)
        outputs[f"{mode}_setpoint_c"] = torch.where(valid, effective, torch.nan)
        outputs[f"{mode}_setpoint_valid"] = valid
    outputs["calendar"] = calendar.phase
    outputs["is_weekend"] = torch.remainder(torch.div(q, 96, rounding_mode="floor"), 7) >= 5
    outputs["dst"] = dst
    outputs["calendar_valid"] = calendar_valid
    return outputs
