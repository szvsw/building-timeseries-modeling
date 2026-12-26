"""Select whole-day windows on a single year of local standard weather."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

HOURS = 8760
Variable = Literal["drybulb_c", "wetbulb_c", "dewpoint_c"]


class QueryBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    name: str = Field(min_length=1)
    days: int = Field(default=3, ge=1, le=365)


class DegreeDays(QueryBase):
    """Rank midnight-starting windows by summed hourly positive departures / 24."""

    kind: Literal["degree_days"] = "degree_days"
    direction: Literal["cooling", "heating"]
    balance_c: float = Field(default=18.5, allow_inf_nan=False)


class CenteredQuery(QueryBase):
    @model_validator(mode="after")
    def odd_days(self) -> Self:
        if self.days % 2 != 1:
            raise ValueError("Centered windows require odd days")
        return self


class Extreme(CenteredQuery):
    """Rank days by their most extreme hourly score and greedily avoid overlap."""

    kind: Literal["extreme"] = "extreme"
    variable: Variable | Literal["cold_wind"] = "drybulb_c"
    direction: Literal["max", "min"] = "max"
    score_hours: int = Field(default=1, ge=1, le=HOURS)
    top_k: int = Field(default=1, ge=1)
    balance_c: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_options(self) -> Self:
        if self.top_k * self.days > 365:
            raise ValueError("Too many nonoverlapping windows")
        if self.variable == "cold_wind":
            if self.direction != "max" or self.score_hours != 1 or self.balance_c is None:
                raise ValueError("cold_wind requires max, score_hours=1 and balance_c")
        elif self.balance_c is not None:
            raise ValueError("balance_c is only meaningful for cold_wind")
        return self


class Percentile(CenteredQuery):
    """Select the nearest hour or all tail days at an empirical annual percentile.

    exceedance_pct is the percent of hours ABOVE the threshold, including for
    heating. An exceedance of 99.6 means the lower 0.4% quantile. Nearest is a representative
    actual period. Tail selects every day with an hour at/beyond the threshold.
    """

    kind: Literal["percentile"] = "percentile"
    variable: Variable = "drybulb_c"
    exceedance_pct: float = Field(gt=0, lt=100, allow_inf_nan=False)
    selection: Literal["nearest", "tail"] = "nearest"
    tail: Literal["upper", "lower"] | None = None

    @model_validator(mode="after")
    def tail_direction(self) -> Self:
        if (self.selection == "tail") != (self.tail is not None):
            raise ValueError("Supply a tail direction exactly when selection=tail")
        return self


class MeanTemperature(QueryBase):
    """Rank whole days or consecutive windows by mean dry bulb, optionally centering on a day."""

    kind: Literal["mean_temperature"] = "mean_temperature"
    direction: Literal["max", "min"] = "max"
    rank_by: Literal["window", "center_day"] = "window"
    top_k: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.rank_by == "center_day" and self.days % 2 != 1:
            raise ValueError("Centering on a day needs an odd duration")
        if self.top_k * self.days > 365:
            raise ValueError("Requested windows cannot be disjoint")
        return self


Query = Annotated[MeanTemperature | DegreeDays | Extreme | Percentile, Field(discriminator="kind")]


@dataclass(frozen=True, eq=False)
class WeatherSeries:
    """Ordered non-leap local-standard hours, Jan 1 00-01 through Dec 31 23-24.

    Arrays are CPU values. Optional humidity measures must be supplied in °C.
    Relative humidity is not interchangeable with wet-bulb or dew-point.
    The caller validates the source calendar and resolves missing-value sentinels.
    """

    drybulb_c: ArrayLike
    wind_m_s: ArrayLike | None = None
    wetbulb_c: ArrayLike | None = None
    dewpoint_c: ArrayLike | None = None

    @classmethod
    def from_hourly(cls, hourly: ArrayLike) -> Self:
        """Use a recorded [8760, 6] array or the [1, 8760, 6] CPU inference weather tensor."""
        values = np.asanyarray(hourly)
        if values.shape == (1, HOURS, 6):
            values = values[0]
        if values.shape != (HOURS, 6):
            raise ValueError("Expected one year of six-channel inference weather")
        return cls(values[:, 0], wind_m_s=values[:, 2])

    def values(self, name: str) -> NDArray[np.float64]:
        raw = getattr(self, name, None)
        if raw is None:
            raise ValueError(f"Query requires {name}")
        values = np.asarray(raw, dtype=np.float64)
        if values.shape != (HOURS,) or np.ma.is_masked(raw) or not np.isfinite(values).all():
            raise ValueError(f"{name} requires 8760 finite hourly values")
        if name == "wind_m_s" and np.any(values < 0):
            raise ValueError("Wind speeds must be nonnegative")
        return values


@dataclass(frozen=True)
class Event:
    """Rank starts at one. Start day and any anchor hour are zero-based annual indices."""

    query_name: str
    rank: int
    start_day: int
    days: int
    anchor_hour: int | None
    score: float
    units: str
    threshold: float | None = None


@dataclass(frozen=True, eq=False)
class Selection:
    """Mask of 8,760 hours and incremental counts of new hours in query order."""

    mask: NDArray[np.bool_]
    events: tuple[Event, ...]
    added_hours: tuple[int, ...]


def _nonoverlapping(
    name: str, priority: NDArray[np.float64], windows: NDArray[np.int64], count: int
) -> Iterator[int]:
    """Order days by descending score, choosing the earliest day for ties."""
    occupied = np.zeros(365, dtype=bool)
    for day in np.argsort(-priority, kind="stable"):
        span = windows[day]
        if occupied[span].any():
            continue
        occupied[span] = True
        yield int(day)
        count -= 1
        if not count:
            return
    raise ValueError(f"Cannot select requested nonoverlapping events for {name}")


def _events(weather: WeatherSeries, query: Query) -> Iterator[Event]:
    days = np.arange(365)[:, None] + np.arange(query.days)
    if isinstance(query, DegreeDays):
        delta = weather.values("drybulb_c") - query.balance_c
        hourly = np.maximum(delta if query.direction == "cooling" else -delta, 0)
        scores = (hourly.reshape(365, 24).sum(1) / 24)[days % 365].sum(1)
        day = int(np.argmax(scores))
        yield Event(query.name, 1, day, query.days, None, float(scores[day]), "C day")
        return

    if isinstance(query, MeanTemperature):
        daily = weather.values("drybulb_c").reshape(365, 24).mean(axis=1)
        centered = query.rank_by == "center_day"
        windows = (days - (query.days // 2 if centered else 0)) % 365
        scores = daily if centered else daily[windows].mean(axis=1)
        priority = -scores if query.direction == "min" else scores
        for rank, day in enumerate(_nonoverlapping(query.name, priority, windows, query.top_k), 1):
            yield Event(
                query.name, rank, int(windows[day, 0]), query.days, None, float(scores[day]), "C"
            )
        return

    # Center each whole-day event around the day of its anchor hour.
    windows = (days - query.days // 2) % 365
    threshold = None
    units = "C"
    if isinstance(query, Extreme):
        if query.variable == "cold_wind":
            assert query.balance_c is not None
            cold = np.maximum(query.balance_c - weather.values("drybulb_c"), 0)
            score = cold * weather.values("wind_m_s")
            units = "C m/s"
        else:
            values = weather.values(query.variable)
            hours = query.score_hours
            extended = np.concatenate((values[-(hours - 1) :], values)) if hours > 1 else values
            score = np.convolve(extended, np.ones(hours) / hours, mode="valid")
        priority = -score if query.direction == "min" else score
        count = query.top_k
    else:
        score = weather.values(query.variable)
        threshold = float(np.quantile(score, 1 - query.exceedance_pct / 100, method="linear"))
        if query.selection == "tail":
            eligible = score >= threshold if query.tail == "upper" else score <= threshold
            # Keep one record for each qualifying day, even if its window overlaps another.
            by_day = eligible.reshape(365, 24)
            for rank, day in enumerate(np.flatnonzero(by_day.any(1)), 1):
                hour = int(day * 24 + np.argmax(by_day[day]))
                yield Event(
                    query.name,
                    rank,
                    int(windows[day, 0]),
                    query.days,
                    hour,
                    float(score[hour]),
                    units,
                    threshold,
                )
            return
        priority = -np.abs(score - threshold)
        count = 1

    by_hour = priority.reshape(365, 24)
    for rank, day in enumerate(_nonoverlapping(query.name, by_hour.max(1), windows, count), 1):
        hour = int(day * 24 + np.argmax(by_hour[day]))
        yield Event(
            query.name,
            rank,
            int(windows[day, 0]),
            query.days,
            hour,
            float(score[hour]),
            units,
            threshold,
        )


def select(weather: WeatherSeries, queries: Sequence[Query]) -> Selection:
    """Select the union of hourly positions in named outdoor weather windows.

    Whole-day windows can wrap across the ends of a single non-leap year.
    Rank ties chronologically. Top-k windows are disjoint within one query.
    Return events in input query order, including overlaps between queries.
    """
    if not queries or len({q.name for q in queries}) != len(queries):
        raise ValueError("Provide nonempty queries with unique names")
    mask = np.zeros(HOURS, dtype=bool)
    events: list[Event] = []
    added: list[int] = []
    for query in queries:
        before = int(mask.sum())
        for event in _events(weather, query):
            mask[(event.start_day * 24 + np.arange(event.days * 24)) % HOURS] = True
            events.append(event)
        added.append(int(mask.sum()) - before)
    return Selection(mask, tuple(events), tuple(added))


def shift_clock(
    mask: NDArray[np.bool_], *, source_utc: float, target_utc: float
) -> NDArray[np.bool_]:
    """Shift hourly slots between fixed standard clocks with annual wrap, no DST."""
    shift = target_utc - source_utc
    if mask.shape != (HOURS,) or mask.dtype != np.bool_:
        raise ValueError("Expected boolean mask [8760]")
    if not all(np.isfinite(v) and -14 <= v <= 14 for v in (source_utc, target_utc)):
        raise ValueError("UTC offsets must be finite and between -14 and 14")
    if shift != int(shift):
        raise ValueError("Hourly masks require an integral clock shift")
    return np.roll(mask, int(shift))


def union_case(
    selections: Mapping[str, Selection], offsets: Mapping[str, float], *, common_utc: float = -5
) -> NDArray[np.bool_]:
    """Combine named selections on a common fixed UTC offset in hours."""
    if not selections or selections.keys() != offsets.keys():
        raise ValueError("Supply all weather selections and exactly matching offsets for one case")
    result = np.zeros(HOURS, dtype=bool)
    for key, selected in selections.items():
        result |= shift_clock(selected.mask, source_utc=offsets[key], target_utc=common_utc)
    return result
