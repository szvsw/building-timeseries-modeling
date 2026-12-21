"""Batched fresh-building sizing and explicit pre-compilation fact preparation.

No Ruby/OpenStudio dependency or per-building provenance. Supplied capacities
remain the training default; generated values require an explicit call.
"""

from .api import prepare_buildings, size_buildings
from .climate import prepare_sizing_climate, sizing_climate_from_hourly
from .engine import SizingClimate, SizingInputs, SizingResult, coverage
from .weather_input import HourlyWeather, WeatherSite, read_weather

__all__ = [
    "HourlyWeather",
    "SizingClimate",
    "SizingInputs",
    "SizingResult",
    "WeatherSite",
    "coverage",
    "prepare_buildings",
    "prepare_sizing_climate",
    "read_weather",
    "size_buildings",
    "sizing_climate_from_hourly",
]
