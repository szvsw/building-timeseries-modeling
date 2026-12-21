"""Shared climate preparation for building sizing.

Default series mode deliberately ignores EPW design conditions and WMO WSF;
resstock mode preserves valid native header/station priority. Both use pinned
weather.rb algorithms. Prepare once per weather/site/policy, gather by climate
index for buildings. There is no Ruby, HPXML, simulation or network dependency.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from . import psychrometrics as psy
from .engine import SizingClimate
from .weather_input import HourlyWeather, WeatherSite

ClimatePolicy = Literal["series", "resstock"]


def prepare_sizing_climate(
    weather: HourlyWeather | Sequence[HourlyWeather],
    *,
    policy: ClimatePolicy = "series",
    device: str = "cpu",
) -> SizingClimate:
    """Prepare once per unique weather/site, independently of operating weather.

    Series mode ignores design headers and station WSF. ResStock mode explicitly
    trusts valid headers/station WSF and raises for malformed design headers.
    Returns compact float32 tensors; no per-building histories or provenance.
    """
    entries = [weather] if isinstance(weather, HourlyWeather) else list(weather)
    if not entries:
        raise ValueError("Provide at least one sizing climate")
    return SizingClimate.from_records(
        [_climate_record(w, policy=policy) for w in entries], device=device
    )


def sizing_climate_from_hourly(
    values: torch.Tensor,
    sites: Sequence[WeatherSite],
    *,
    device: str = "cpu",
) -> SizingClimate:
    """Use already-loaded weather [C,H,6] in the library's WEATHER_CHANNELS order.

    Drybulb C, RH percent, wind m/s, GHI/DNI/DHI W/m2. H is 8760 or 8784;
    samples cover Jan 1 through Dec 31 in local standard time, interval ending.
    Preparation transfers the weather bank to CPU once and derives from the series.
    One explicit site per climate; nothing is inferred from PUMA.
    """
    if (
        values.ndim != 3
        or values.shape[1] not in (8760, 8784)
        or values.shape[2] != 6
        or len(sites) != len(values)
        or not values.is_floating_point()
    ):
        raise ValueError("Provide hourly weather [C,8760 or 8784,6] and C sites")
    arrays = values.detach().cpu().numpy()
    return prepare_sizing_climate(
        [HourlyWeather.from_array(v[:, :3], site) for v, site in zip(arrays, sites, strict=True)],
        device=device,
    )


@lru_cache(maxsize=1)
def _tables() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("climate_tables.json").read_text())


def _round(value: float, digits: int = 0) -> float:
    scale = 10**digits
    return math.copysign(math.floor(abs(value) * scale + 0.5) / scale, value)


def _pressure(elevation_ft: float) -> float:
    return (1 - 6.8754e-6 * elevation_ft) ** 5.2559 * 14.692


def _tensor(value: Any) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32)


def _weather_shielding(db: NDArray[np.float64], wind: NDArray[np.float64]) -> float:
    c = 0.074 * math.sqrt(2 / 1.2) * 4 ** (0.5 - 0.67)
    stack = c * 0.069 * np.abs(22 - db) ** 0.67
    windflow = c * 0.142 * (0.7 * 0.48 * np.maximum(wind, 1)) ** (2 * 0.67)
    ach = 3600 * np.sqrt(stack**2 + windflow**2) / (2.5 * 185)
    decay = np.exp(-ach)
    injection = (1 - decay) / ach
    # Native recurrence is chronological, unlike the other reductions. Scan
    # hourly scalars once per climate, never per building. Avoid unstable annual
    # cumulative-product division, which underflows over thousands of hours.
    tau = 0.0
    taus = np.empty_like(db)
    for i in range(len(db)):
        tau = injection[i] + tau * decay[i]
        taus[i] = tau
    return _round((185 / 0.074) / (1000 * float(taus.mean())), 2)


def _climate_record(weather: HourlyWeather, *, policy: ClimatePolicy) -> dict[str, float]:
    """Compile complete sizing facts from a validated annual hourly weather file.

    `series`: pinned fallback order statistics, coincident humidity and calculated
    WSF. `resstock`: valid EPW design header and recognized station WSF take
    precedence; absent header falls back, malformed header raises. CSV cannot
    reconstruct unpublished design headers; it uses the series in either mode.
    Deep ground temperature uses the pinned nearest-station table in both modes.
    """
    weather.validate()
    if policy not in ("series", "resstock"):
        raise ValueError(f"Unknown climate policy: {policy}")
    if policy == "resstock" and weather.header_status == "invalid":
        raise ValueError("Invalid EPW design conditions; use policy='series' to derive from data")
    db, rh, wind = weather.drybulb_c, weather.relative_humidity, weather.wind_m_s
    site = weather.site
    elevation = site.elevation_m / 0.3048
    weather_pressure = _pressure(elevation)
    daily = db.reshape(-1, 24)
    daily_mean = daily.mean(axis=1)
    daily_high, daily_low = daily.max(axis=1), daily.min(axis=1)
    daily_month = weather.month[::24]
    month_mean = np.array([db[weather.month == m].mean() * 1.8 + 32 for m in range(1, 13)])
    month_high = np.array([daily_high[daily_month == m].mean() * 1.8 + 32 for m in range(1, 13)])
    month_low = np.array([daily_low[daily_month == m].mean() * 1.8 + 32 for m in range(1, 13)])
    annual_f = float(db.mean()) * 1.8 + 32
    hdd = float(np.maximum((65 - 32) / 1.8 - daily_mean, 0).sum()) * 1.8
    cdd = float(np.maximum(daily_mean - (50 - 32) / 1.8, 0).sum()) * 1.8
    # Deliberately retain weather.rb's fixed indices, including leap-year behavior.
    # This is not an interpolated percentile or a new sizing policy.
    order = np.argsort(db, kind="stable")
    heat_c, cool_c = float(db[order[88]]), float(db[order[8673]])
    heat_f, cool_f = heat_c * 1.8 + 32, cool_c * 1.8 + 32
    hottest = int(np.flatnonzero(month_mean == month_mean.max())[-1])
    daily_range = float(month_high[hottest] - month_low[hottest])
    selected = order[(db[order] > cool_c - 0.5) & (db[order] < cool_c + 0.5)]
    wb = psy.wetbulb(
        _tensor(db[selected] * 1.8 + 32), _tensor(rh[selected]), _tensor(weather_pressure)
    )
    wet_f = float(wb.mean())
    header = weather.header_design
    if policy == "resstock" and header is not None:
        heat_f, cool_f = header.heating_c * 1.8 + 32, header.cooling_c * 1.8 + 32
        wet_f, daily_range = header.cooling_wetbulb_c * 1.8 + 32, header.daily_range_c * 1.8
    outside_w = float(
        psy.humidity_wetbulb(_tensor(cool_f), _tensor(wet_f), _tensor(weather_pressure))
    )
    rounded_elevation = _round(elevation, 1)
    pressure = _pressure(rounded_elevation)
    indoor_w = float(psy.humidity(_tensor(75), _tensor(0.5), _tensor(pressure)))
    indoor_rh = 0.45 if outside_w < indoor_w else 0.5
    indoor_w = float(psy.humidity(_tensor(75), _tensor(indoor_rh), _tensor(pressure)))
    indoor_wetbulb = float(psy.wetbulb(_tensor(75), _tensor(indoor_rh), _tensor(pressure)))
    indoor_enthalpy = (
        1000
        * (1.006 * ((75 - 32) / 1.8) + indoor_w * (2501 + 1.86 * ((75 - 32) / 1.8)))
        * (3412.141633127942 / 1000 / 3600)
        * 0.45359237
    )
    beta = math.sqrt(math.pi / (8760 * 0.025)) * 10
    x, s, c = math.exp(-beta), math.sin(beta), math.cos(beta)
    gm = math.sqrt((x**2 - 2 * x * c + 1) / (2 * beta**2))
    phi = math.atan((1 - x * (c + s)) / (1 - x * (c - s)))
    amon = np.array([15, 46, 74, 95, 135, 166, 196, 227, 258, 288, 319, 349])
    shallow = (
        annual_f
        - (month_mean.max() - month_mean.min())
        * 0.5
        * np.cos(2 * math.pi / 8760 * (amon * 24) - 0.6 - phi)
        * gm
        + 460
        - 459.67
    )
    stations = np.asarray(_tables()["ground"], dtype=np.float64)
    station = int(
        np.argmin((stations[:, 0] - site.latitude) ** 2 + (stations[:, 1] - site.longitude) ** 2)
    )
    deep_f = float(stations[station, 2]) * 1.8 + 32
    if policy == "resstock" and site.wmo in _tables()["wsf"]:
        wsf = _round(_tables()["wsf"][site.wmo], 2)
    else:
        wsf = _weather_shielding(db, wind)
    record = {
        "latitude": site.latitude,
        "elevation_ft": rounded_elevation,
        "heating_f": _round(heat_f, 2),
        "cooling_f": _round(cool_f, 2),
        "daily_range_class": float(0 if daily_range < 16 else 2 if daily_range > 25 else 1),
        "humidity_difference": _round((outside_w - indoor_w) * 7000, 1),
        "indoor_wetbulb_f": indoor_wetbulb,
        "pressure_psi": pressure,
        "outdoor_humidity_ratio": outside_w,
        "indoor_enthalpy": indoor_enthalpy,
        "indoor_air_density": (pressure / 14.692 * 2.719) / ((1.9858 / 28.97) * (72.5 + 459.67)),
        "ground_heating_f": float(shallow.min()),
        "ground_cooling_f": float(shallow.max()),
        "outside_air_density": (pressure / 14.692 * 2.719)
        / ((1.9858 / 28.97) * (annual_f + 459.67)),
        "vented_crawl_ach": 1000 * 0.006667 * wsf,
        "hdd65_cdd50_ratio": hdd / cdd if cdd else math.inf,
        "weather_shielding_factor": wsf,
        "deep_ground_f": deep_f,
        "gshp_cooling_water_f": max(85, cool_f - 15, deep_f + 10),
        "gshp_heating_water_f": min(35, heat_f + 35, deep_f - 10),
    }
    return record
