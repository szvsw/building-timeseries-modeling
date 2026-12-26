"""Score indoor temperature and demand over weather events and scheduled outages."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt, model_validator

from ...evaluation import HourlyTargets
from ...inference.recorded import RecordedInputs
from ...inference.weather import _county_clocks
from ...weather import Query
from ..heat import (
    cooling_interruption,
    exposure,
    interruption_onset,
)
from .inputs import HourlyBatch, Location
from .weather_events import Windows

TEMP = HourlyTargets.names.index("indoor_temperature")
COOLING = HourlyTargets.names.index("delivered_cooling")
YEAR = np.arange(8760)


class TemperatureWindows(BaseModel):
    """Measure indoor heat or cold and optional demand on selected local hours."""

    model_config = ConfigDict(extra="forbid")
    operation: Literal["temperature_windows"]
    thresholds_c: list[FiniteFloat] = Field(min_length=1)
    queries: list[Query] = Field(default_factory=list)
    cold_queries: list[str] = Field(default_factory=list)
    cold_thresholds_c: list[FiniteFloat] = Field(default_factory=list)
    weather_demand: bool = False
    include_cooling_outage: bool = True
    onset_hours: list[PositiveInt] = Field(default_factory=list)
    prior_cooling_hours: int = Field(default=24, strict=True, gt=0, lt=8760)
    minimum_outage_hours: int = Field(default=24, strict=True, gt=0, lt=8760)
    longest_run: bool = False

    @model_validator(mode="after")
    def check(self) -> Self:
        names = ["annual", "cooling_outage", "active_outage", *(q.name for q in self.queries)]
        if any(re.fullmatch(r"first_[1-9][0-9]*h", q.name) for q in self.queries):
            raise ValueError("Names of the form first_72h are reserved for interruption windows")
        if self.weather_demand and not self.queries:
            raise ValueError("Weather demand requires at least one weather query")
        if self.onset_hours:
            longest = max(self.minimum_outage_hours, *self.onset_hours)
            if not self.include_cooling_outage or longest + self.prior_cooling_hours > 8760:
                raise ValueError("Onset windows require outages and prior cooling in the same year")
            names.extend(f"first_{n}h" for n in self.onset_hours)
        if len(set(names)) != len(names) or len(set(self.thresholds_c)) != len(self.thresholds_c):
            raise ValueError("Expected distinct query names and thresholds")
        if len(set(self.cold_queries)) != len(self.cold_queries) or set(
            self.cold_queries
        ).difference(q.name for q in self.queries):
            raise ValueError("Expected distinct known weather queries for cold exposure")
        if self.cold_queries and not self.cold_thresholds_c:
            raise ValueError("Select at least one threshold for cold exposure")
        if len(set(self.cold_thresholds_c)) != len(self.cold_thresholds_c):
            raise ValueError("Expected distinct cold thresholds")
        if any(
            getattr(q, "variable", "drybulb_c") not in ("drybulb_c", "cold_wind")
            for q in self.queries
        ):
            raise ValueError("Recorded weather supports dry bulb and cold wind")
        return self


def equipment(location: Location) -> pd.DataFrame:
    cases = location.cases
    states = location.references.states.set_index("state_key", verify_integrity=True)
    rows = states.loc[cases.state_key].copy()
    rows.index = cases.index
    for key in ("building_id", "upgrade", "physical_state_hash"):
        if not np.array_equal(rows[key].to_numpy(), cases[key].to_numpy()):
            raise ValueError(f"Mismatch in state identity: {key}")
    present = rows.cooling_type.ne("None")
    if not (
        present.eq(rows.cooling_capacity_btu_h.gt(0)).all()
        and present.eq(rows.cooling_availability.ne("absent")).all()
    ):
        raise ValueError("Inconsistent cooling metadata")
    rows["has_cooling"] = present
    rows["dst"] = _county_clocks().loc[rows.county.tolist()].dst_enabled.to_numpy(bool)
    return rows[["has_cooling", "cooling_availability", "cooling_unavailable_period", "dst"]]


def measure(
    y: np.ndarray,
    p: np.ndarray,
    valid: np.ndarray,
    hours: np.ndarray,
    thresholds: list[float],
    *,
    longest_run: bool = False,
    cold: bool = False,
) -> list[dict]:
    """One window per query. Incomplete and inapplicable windows are not zero exposures."""
    n = len(hours)
    matched = int(valid[hours].sum())
    status = "no_event" if not n else ("complete" if n == matched else "incomplete")
    direction = "below" if cold else "above"
    extreme = "min_c" if cold else "max_c"
    common: dict = dict(n_hours=n, n_valid=matched, status=status, direction=direction)
    if status == "complete":
        a, b = y[hours], p[hours]
        error = b - a
        m2 = ((a - a.mean()) ** 2).sum()
        common.update(
            mae_c=np.abs(error).mean(),
            rmse_c=np.sqrt((error**2).mean()),
            bias_c=error.mean(),
            reference_mean_c=a.mean(),
            reference_m2=m2,
            r2=1 - (error**2).sum() / m2 if m2 > 0 else np.nan,
        )
    else:
        common.update(
            dict.fromkeys(
                (
                    "mae_c",
                    "rmse_c",
                    "bias_c",
                    "reference_mean_c",
                    "reference_m2",
                    "r2",
                ),
                np.nan,
            )
        )
    result = [dict(**common, threshold_c=t) for t in thresholds]
    # Only compact a contiguous span. Gaps in a set of selected days must break runs.
    contiguous = bool(n and hours[-1] - hours[0] + 1 == n)
    for prefix, data in (("reference", y), ("prediction", p)):
        x = data[hours]
        peak = (x.min() if cold else x.max()) if status == "complete" else np.nan
        # T < t iff -T > -t. Keep signed errors and extrema on the original scale.
        selected = x if contiguous else data
        if cold:
            selected = -selected
        for item, t in zip(result, thresholds, strict=True):
            item[f"{prefix}_{extreme}"] = peak
            cut = -t if cold else t
            if longest_run:
                value = (
                    exposure(selected, cut, hours=None if contiguous else hours)
                    if status == "complete"
                    else None
                )
                item[f"{prefix}_hours_{direction}"] = value.hours_above if value else np.nan
                item[prefix + "_degree_hours"] = value.degree_hours if value else np.nan
                item[prefix + "_longest_run_hours"] = value.longest_run_hours if value else np.nan
            else:
                excess = t - x if cold else x - t
                item[f"{prefix}_hours_{direction}"] = (
                    int((excess > 0).sum()) if status == "complete" else np.nan
                )
                item[prefix + "_degree_hours"] = (
                    np.maximum(excess, 0).sum() if status == "complete" else np.nan
                )
    return result


@dataclass
class ExposurePlan:
    options: TemperatureWindows
    weather: Windows
    equipment: pd.DataFrame

    @classmethod
    def prepare(
        cls,
        location: Location,
        options: TemperatureWindows,
        cache_dir: Path,
        *,
        download_weather: bool = False,
    ) -> Self:
        """Select once per operating weather file. Only download missing data by request."""
        if not options.queries:
            return cls(options, Windows({}, pd.DataFrame()), equipment(location))
        with RecordedInputs(location.references, cache_dir, offline=not download_weather) as inputs:
            weather = Windows.prepare(inputs, location.cases, options.queries)
        return cls(options, weather, equipment(location))

    def score(self, batch: HourlyBatch) -> pd.DataFrame:
        rows = []
        fields = ["building_id", "period", "state_kind", "state_key", "weather_id"]
        cases = batch.cases[fields].join(self.equipment, validate="1:1")
        for i, (key, case) in enumerate(cases.iterrows()):
            selections = {"annual": YEAR}
            for q in self.options.queries:
                selections[q.name] = self.weather.hours[case.weather_id, q.name]
            reasons = {}
            if self.options.include_cooling_outage:
                gap = cooling_interruption(
                    case.cooling_availability, case.cooling_unavailable_period, case.dst
                )
                selections["cooling_outage"] = np.sort(gap)
                if self.options.onset_hours:
                    cooling = np.where(
                        batch.valid[i, :, COOLING], batch.reference[i, :, COOLING], np.nan
                    )
                    minimum = self.options.minimum_outage_hours
                    for n in sorted({minimum, *self.options.onset_hours}):
                        onset = interruption_onset(
                            gap,
                            cooling,
                            duration=n,
                            prior_cooling_hours=self.options.prior_cooling_hours,
                        )
                        if n == minimum:
                            # The minimum applies only to the whole-event analysis.
                            selections["active_outage"] = (
                                selections["cooling_outage"] if onset.eligible else YEAR[:0]
                            )
                            reasons["active_outage"] = onset.reason
                        if n in self.options.onset_hours:
                            selections[f"first_{n}h"] = onset.hours
                            reasons[f"first_{n}h"] = onset.reason
            labels = dict(
                short_name=batch.configuration.short_name,
                variant=batch.configuration.variant,
                case_id=key,
                **case.to_dict(),
            )
            for query, hours in selections.items():
                cold = query in self.options.cold_queries
                scores = measure(
                    batch.reference[i, :, TEMP],
                    batch.prediction[i, :, TEMP],
                    batch.valid[i, :, TEMP],
                    hours,
                    self.options.cold_thresholds_c if cold else self.options.thresholds_c,
                    longest_run=self.options.longest_run,
                    cold=cold,
                )
                if self.options.onset_hours:
                    for item in scores:
                        item["eligibility"] = reasons.get(query, item["status"])
                        item["scheduled_hours"] = len(selections["cooling_outage"])
                rows.extend(dict(**labels, query=query, **item) for item in scores)
        return pd.DataFrame(rows)

    def demand(self, batch: HourlyBatch) -> pd.DataFrame:
        """Per-case, per-query mean-power error moments and independent peak magnitudes."""
        rows = []
        for query in self.options.queries:
            thermal = (
                "delivered_heating"
                if query.name in self.options.cold_queries
                else "delivered_cooling"
            )
            windows = [self.weather.hours[key, query.name] for key in batch.cases.weather_id]
            # Most queries have a fixed size. Percentile tails can vary between weather files.
            lengths = np.array([len(window) for window in windows])
            for length in np.unique(lengths):
                indices = np.flatnonzero(lengths == length)
                hours = np.stack([windows[i] for i in indices])
                cases = batch.cases.iloc[indices]
                for target in ("net_electricity", thermal):
                    column = HourlyTargets.names.index(target)
                    ix = (indices[:, None], hours, column)
                    stats = demand_moments(
                        batch.reference[ix], batch.prediction[ix], batch.valid[ix]
                    )
                    rows.append(
                        pd.DataFrame(
                            dict(
                                **stats,
                                case_id=cases.index,
                                building_id=cases.building_id.to_numpy(),
                                period=cases.period.to_numpy(),
                                state_kind=cases.state_kind.to_numpy(),
                                short_name=batch.configuration.short_name,
                                variant=batch.configuration.variant,
                                query=query.name,
                                target=target,
                                unit=HourlyTargets.units[column],
                            )
                        )
                    )
        return pd.concat(rows, ignore_index=True)


def demand_moments(y: np.ndarray, p: np.ndarray, valid: np.ndarray) -> dict:
    """Weather-selected arrays are [case, hour]. Keep incomplete coverage explicit."""
    n = y.shape[1]
    matches = valid.sum(axis=1)
    complete = (matches == n) & (n > 0)
    status = np.where(complete, "complete", "incomplete" if n else "no_event")
    source, prediction = y[complete], p[complete]
    stats: dict = dict(n_hours=n, n_valid=matches, status=status)
    names = [
        "reference_mean",
        "reference_m2",
        "absolute_sum",
        "squared_sum",
        "signed_sum",
        "reference_peak_kw",
        "prediction_peak_kw",
    ]
    values = np.full((len(matches), len(names)), np.nan)
    if complete.any():
        error = prediction - source
        mean = source.mean(axis=1)
        values[complete] = np.column_stack(
            (
                mean,
                ((source - mean[:, None]) ** 2).sum(axis=1),
                np.abs(error).sum(axis=1),
                (error**2).sum(axis=1),
                error.sum(axis=1),
                source.max(axis=1),
                prediction.max(axis=1),
            )
        )
    return stats | dict(zip(names, values.T, strict=True))


def by_cooling(rows: pd.DataFrame) -> pd.DataFrame:
    """Equal dwelling-years per condition, query and cooling stratum. Report matched counts."""
    groups = [
        "short_name",
        "variant",
        "period",
        "state_kind",
        "query",
        "threshold_c",
        "direction",
        "has_cooling",
        "cooling_availability",
    ]
    diff = rows.prediction_degree_hours - rows.reference_degree_hours
    return pd.DataFrame(
        rows.assign(
            eligible=rows.status.eq("complete"),
            no_event=rows.status.eq("no_event"),
            abs_degree_error=diff.abs(),
            degree_error=diff,
        )
        .groupby(groups, as_index=False)
        .agg(
            n_cases=("case_id", "size"),
            n_complete=("eligible", "sum"),
            n_no_event=("no_event", "sum"),
            mean_reference_degree_hours=("reference_degree_hours", "mean"),
            mean_prediction_degree_hours=("prediction_degree_hours", "mean"),
            mae_degree_hours=("abs_degree_error", "mean"),
            bias_degree_hours=("degree_error", "mean"),
            mean_hourly_mae_c=("mae_c", "mean"),
        )
    )
