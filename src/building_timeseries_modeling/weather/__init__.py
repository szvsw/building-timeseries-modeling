"""Identify periods from single-year weather data without loading a model."""

from .selection import (
    DegreeDays,
    Event,
    Extreme,
    MeanTemperature,
    Percentile,
    Query,
    Selection,
    WeatherSeries,
    select,
    shift_clock,
    union_case,
)

__all__ = [
    "DegreeDays",
    "Event",
    "Extreme",
    "MeanTemperature",
    "Percentile",
    "Query",
    "Selection",
    "WeatherSeries",
    "select",
    "shift_clock",
    "union_case",
]
