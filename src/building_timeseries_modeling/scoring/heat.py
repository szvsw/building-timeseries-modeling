"""Hourly indoor heat exposure and scheduled cooling interruptions."""

from dataclasses import dataclass
from datetime import datetime
from functools import cache

import numpy as np
import torch
from numpy.typing import ArrayLike

from ..resstock.calendar import calendar_context

_YEAR = 8760


@dataclass(frozen=True)
class Exposure:
    """Strict threshold exceedance and peak temperature over the selected hours."""

    hours_above: int
    degree_hours: float
    longest_run_hours: int
    max_c: float


def _indices(hours: ArrayLike, length: int) -> np.ndarray:
    ix = np.asarray(hours)
    if (
        ix.ndim != 1
        or np.ma.is_masked(hours)
        or (ix.size and (ix.dtype.kind not in "iu" or ix.min() < 0 or ix.max() >= length))
    ):
        raise ValueError("Expected one-dimensional, in-range integer hour indices")
    return ix.astype(np.intp, copy=False)


def exposure(
    temperatures: ArrayLike, threshold_c: float, *, hours: ArrayLike | None = None
) -> Exposure:
    """Measure one hourly temperature trace in °C, optionally at unique zero-based hours.

    Every selected value must be finite. Exceedance is strictly above the threshold,
    and degree-hours sum the positive differences in °C. Runs follow the original
    time axis, breaking at omitted hours and never wrapping from December to January.
    """
    values = np.asanyarray(temperatures)
    if values.ndim != 1 or not np.isfinite(threshold_c):
        raise ValueError("Expected a one-dimensional trace and a finite threshold")
    selected = None
    if hours is not None:
        selected = np.sort(_indices(hours, values.size))
        if np.any(np.diff(selected) == 0):
            raise ValueError("Duplicate hour indices")
        values = values[selected]
    values = values.astype(np.float64, copy=False)
    if not values.size or np.ma.is_masked(values) or not np.isfinite(values).all():
        raise ValueError("Exposure requires a nonempty selection of finite temperatures")

    excess = values - threshold_c
    above = np.flatnonzero(excess > 0) if selected is None else selected[excess > 0]
    breaks = np.flatnonzero(np.diff(above) != 1) + 1
    runs = np.diff(breaks, prepend=0, append=above.size)
    return Exposure(
        hours_above=above.size,
        degree_hours=float(np.maximum(excess, 0).sum()),
        longest_run_hours=int(runs.max()),
        max_c=float(values.max()),
    )


@cache
def _civil_days(dst: bool) -> np.ndarray:
    """Civil day at the start of each standard hour on the 2018 replay clock."""
    parameters = {
        "dst_start_day": torch.tensor([70 if dst else 0], device="cpu"),
        "dst_end_day": torch.tensor([308 if dst else 0], device="cpu"),
    }
    quarters = torch.arange(0, _YEAR * 4, 4, device="cpu")[None, :]
    return calendar_context(parameters, quarters).day[0].numpy()


def cooling_interruption(availability: str, period: str, dst: bool) -> np.ndarray:
    """Return zero-based standard hours from the first through last civil date.

    A recorded period such as "Dec 30 - Jan 2" starts in December and continues
    at hour zero. Only equipped systems with a dated interruption return hours.
    """
    if availability != "equipped" or period == "Never":
        return np.empty(0, dtype=np.intp)
    start, end = (
        datetime.strptime(date + " 2018", "%b %d %Y").timetuple().tm_yday
        for date in period.split(" - ")
    )
    first, stop = np.searchsorted(_civil_days(dst), [start, end + 1])
    if start > end:
        stop += _YEAR
    return np.arange(first, stop) % _YEAR


@dataclass(frozen=True)
class Onset:
    """Elapsed hours from interruption onset, empty when excluded for the given reason."""

    hours: np.ndarray
    reason: str

    @property
    def eligible(self) -> bool:
        return self.reason == "eligible"


def interruption_onset(
    interruption: ArrayLike,
    reference_cooling: ArrayLike,
    duration: int = 72,
    *,
    prior_cooling_hours: int = 24,
) -> Onset:
    """Select the first `duration` elapsed hours of a confirmed cooling interruption.

    Supply hours in onset order from `cooling_interruption` and one 8,760-hour
    reference trace of delivered cooling in kW, with missing values marked NaN.
    Require positive cooling at least once in the preceding `prior_cooling_hours`
    and zero throughout the full interruption. The preceding hours and requested
    onset must fit in the same year, even when the full event wraps into January.
    """
    for name, value in (("duration", duration), ("prior_cooling_hours", prior_cooling_hours)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"Expected a positive integer {name} in hours")
    duration, prior_cooling_hours = int(duration), int(prior_cooling_hours)
    cooling = np.asanyarray(reference_cooling)
    if cooling.shape != (_YEAR,):
        raise ValueError("Expected 8760 hourly reference cooling values")
    gap = _indices(interruption, _YEAR)
    empty = gap[:0]
    if not gap.size:
        return Onset(empty, "no_event")
    if gap.size > _YEAR or np.any(np.diff(gap) % _YEAR != 1):
        raise ValueError("Expected one continuous interruption in onset order")
    if gap.size < duration:
        return Onset(empty, "too_short")
    start = int(gap[0])
    if start < prior_cooling_hours or start + duration > _YEAR:
        return Onset(empty, "year_boundary")
    prior = cooling[start - prior_cooling_hours : start]
    during = cooling[gap]
    if any(np.ma.is_masked(x) or not np.isfinite(x).all() for x in (prior, during)):
        return Onset(empty, "incomplete_cooling")
    if not np.any(prior > 0):
        return Onset(empty, "no_prior_cooling")
    if np.any(during != 0):
        return Onset(empty, "cooling_in_gap")
    return Onset(gap[:duration], "eligible")
