"""Small tensor transforms of complete local-standard hourly weather.

These summaries inform constructor rules such as ceiling-fan operating months.
They are separate from the current/future weather windows supplied to a predictor.
No files, models, calendars or network sources are opened by this module.
"""

from __future__ import annotations

import torch
from torch import Tensor


def weather_at_quarters(
    hourly_weather: Tensor, weather_rows: Tensor, quarter_indices: Tensor
) -> Tensor:
    """Gather shared hourly weather onto requested local-standard quarter-hours.

    ``hourly_weather`` is floating [weather,8760,6], ordered as drybulb, relative
    humidity, wind speed, GHI, DNI, DHI. ``weather_rows`` is integer [batch] and
    ``quarter_indices`` is integer [batch,time], on the same device. Hourly values
    are interval-ending: q=3 selects the first hour, q=4 is one-quarter toward the
    next hour. The first three channels interpolate linearly; solar channels hold
    the value of their containing hour. This is the library's input alignment
    policy, not an exact reproduction of EnergyPlus's internal weather processing.

    Meteorology is NaN at q=0,1,2 because the preceding hourly anchor is absent;
    solar is still available there. Invalid quarter or weather indices yield NaN
    for all channels. No year wrapping, DST shift, per-building loop or host
    synchronization occurs. Only requested windows are expanded, not full years.
    """
    if (
        hourly_weather.ndim != 3
        or hourly_weather.shape[0] == 0
        or hourly_weather.shape[1:] != (8760, 6)
        or not hourly_weather.is_floating_point()
    ):
        raise ValueError("Provide floating hourly_weather [weather,8760,6]")
    if (
        quarter_indices.ndim != 2
        or quarter_indices.dtype not in (torch.int32, torch.int64)
        or weather_rows.shape != (quarter_indices.shape[0],)
        or weather_rows.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Provide integer quarter_indices [batch,time] and weather_rows [batch]")
    if any(value.device != hourly_weather.device for value in (weather_rows, quarter_indices)):
        raise ValueError("Weather and index tensors must share a device")
    q = quarter_indices.to(torch.int64)
    rows = weather_rows.to(torch.int64)
    valid = (q >= 0) & (q < 35040) & ((rows >= 0) & (rows < len(hourly_weather)))[:, None]
    safe_q = q.clamp(0, 35039)
    safe_rows = rows.clamp(0, len(hourly_weather) - 1)[:, None]
    hour = torch.div(safe_q, 4, rounding_mode="floor")
    current = hourly_weather[safe_rows, hour]
    previous = hourly_weather[safe_rows, (hour - 1).clamp_min(0), :3]
    weight = ((safe_q.remainder(4) + 1).to(hourly_weather.dtype) / 4)[..., None]
    meteorology = torch.where(
        weight == 1, current[..., :3], previous + weight * (current[..., :3] - previous)
    )
    meteorology = torch.where((q >= 3)[..., None], meteorology, torch.nan)
    result = torch.cat((meteorology, current[..., 3:]), dim=-1)
    return torch.where(valid[..., None], result, torch.nan)


def monthly_mean_temperature(drybulb_c: Tensor, *, steps_per_hour: int = 1) -> Tensor:
    """Return [weather,12] means from a complete non-leap local-standard year.

    ``drybulb_c`` must be floating [weather,8760] for hourly values or
    [weather,35040] for quarter-hourly values. All samples must be finite; this
    preparation boundary checks them once. The values stay on their input device,
    and the result retains their dtype. Calendar months use their actual lengths.
    Call once per distinct construction weather, then gather by building/weather
    mapping; eight-hour prediction windows cannot supply these annual summaries.
    """
    if steps_per_hour not in (1, 4):
        raise ValueError("steps_per_hour must be 1 or 4")
    if (
        drybulb_c.ndim != 2
        or drybulb_c.shape[1] != 8760 * steps_per_hour
        or not drybulb_c.is_floating_point()
    ):
        raise ValueError("Provide floating [weather,8760 * steps_per_hour] temperatures")
    if not bool(torch.isfinite(drybulb_c).all()):
        raise ValueError("Monthly construction climate requires a complete finite weather year")
    # Reduce to days first, keeping the cumulative summary small. Float64 avoids
    # loss of precision when subtracting cumulative temperatures near year-end.
    daily = drybulb_c.reshape(drybulb_c.shape[0], 365, 24 * steps_per_hour).mean(
        dim=-1, dtype=torch.float64
    )
    cumulative = torch.cat((daily.new_zeros((len(daily), 1)), daily.cumsum(dim=1)), dim=1)
    edges = torch.tensor(
        [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365],
        dtype=torch.int64,
        device=drybulb_c.device,
    )
    monthly = (cumulative[:, edges[1:]] - cumulative[:, edges[:-1]]) / edges.diff()
    return monthly.to(dtype=drybulb_c.dtype)
