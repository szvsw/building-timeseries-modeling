"""Prepare the pinned schedule distributions once for compiled numerical kernels."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from .sources import DEFAULTS, SOURCE_ROOT, resource_path, verify_sources

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]


class KernelTables(NamedTuple):
    initial: FloatArray
    transition: FloatArray
    activity_values: IntArray
    activity_cdf: FloatArray
    activity_lengths: IntArray
    cluster_cdf: FloatArray
    cluster_lengths: IntArray
    event_values: FloatArray
    event_cdf: FloatArray
    event_lengths: IntArray
    powers: FloatArray
    power_lengths: IntArray
    durations: IntArray
    duration_lengths: IntArray
    duration_rows: IntArray
    plugs: FloatArray
    plug_months: FloatArray
    appliance_months: FloatArray


def _rows(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.reader(source))


def _cdf(weights: np.ndarray) -> FloatArray:
    """Preserve Ruby's cumulative-weight/last-option fallback, including rounding."""
    values = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or (values.sum(axis=-1) <= 0).any():
        raise ValueError("Invalid schedule probability weights")
    if not np.allclose(values.sum(axis=-1), 1, atol=1e-5):
        raise ValueError("Schedule probability rows must sum to one")
    result = np.minimum(values.cumsum(axis=-1), 1)
    result[..., -1] = 1
    return result


def _schedule_csv(path: Path) -> dict[tuple[str, str], FloatArray]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        return {
            (row["Schedule Name"], row["Element"]): np.array(
                [float(x) for x in row["Values"].split(",")]
            )
            for row in csv.DictReader(source)
        }


@dataclass(frozen=True)
class ScheduleResources:
    """Resident, immutable-by-convention CPU arrays, with verified source identities."""

    tables: KernelTables
    states: tuple[str, ...]
    shifts: IntArray  # [state, weekday/weekend, month], minutes
    lighting_months: FloatArray

    @classmethod
    def load(cls, directory: Path) -> ScheduleResources:
        directory = Path(directory)
        verify_sources(directory)
        root = resource_path(directory, SOURCE_ROOT)
        initial = np.zeros((2, 4, 7))
        transition = np.zeros((2, 4, 95, 7, 7))
        activity_entries = {}
        activity_width = 0
        shift_rows = []
        for day, day_name in enumerate(("weekday", "weekend")):
            for destination, filename in (
                (initial[day], "mkv_chain_initial_prob.csv"),
                (transition[day], "mkv_chain_transition_prob.csv"),
            ):
                raw = np.loadtxt(root / day_name / filename, delimiter=",")
                for cluster in range(4):
                    destination[cluster] = _cdf(
                        raw[raw[:, 0] == cluster, 1:].reshape(destination[cluster].shape)
                    )
            for activity, activity_name in enumerate(
                ("shower", "laundry", "cooking", "dishwashing")
            ):
                for period, period_name in enumerate(("morning", "midday", "evening")):
                    raw = np.loadtxt(
                        root
                        / day_name
                        / "duration_probability"
                        / f"{activity_name}_{period_name}_duration_probability.csv",
                        delimiter=",",
                    )
                    for cluster in range(4):
                        rows = raw[raw[:, 0] == cluster]
                        activity_entries[day, cluster, activity, period] = rows[:, 1:]
                        activity_width = max(activity_width, len(rows))
            with (root / day_name / "state_and_monthly_schedule_shift.csv").open(newline="") as f:
                shift_rows.append(list(csv.DictReader(f)))
        shape = (2, 4, 4, 3)
        activity_values = np.ones((*shape, activity_width), dtype=np.int64)
        activity_cdf = np.ones((*shape, activity_width))
        activity_lengths = np.zeros(shape, dtype=np.int64)
        for key, rows in activity_entries.items():
            n = len(rows)
            activity_lengths[key] = n
            activity_values[(*key, slice(0, n))] = rows[:, 0].astype(np.int64)
            activity_cdf[(*key, slice(0, n))] = _cdf(rows[:, 1])
        if (activity_values <= 0).any():
            raise ValueError("Activity durations must be positive")

        water_names = ("hot_water_clothes_washer", "hot_water_dishwasher", "shower")
        clusters = [
            np.loadtxt(root / f"{n}_cluster_size_probability.csv", delimiter=",").reshape(-1)
            for n in water_names
        ]
        events = [
            np.loadtxt(root / f"{n}_event_duration_probability.csv", delimiter=",")
            for n in water_names
        ]
        cluster_lengths = np.array([len(x) for x in clusters], dtype=np.int64)
        event_lengths = np.array([len(x) for x in events], dtype=np.int64)
        cluster_cdf = np.ones((3, int(cluster_lengths.max())))
        event_values = np.zeros((3, int(event_lengths.max())))
        event_cdf = np.ones_like(event_values)
        for i in range(3):
            cluster_cdf[i, : cluster_lengths[i]] = _cdf(clusters[i])
            event_cdf[i, : event_lengths[i]] = _cdf(events[i][:, 1])
            event_values[i, : event_lengths[i]] = events[i][:, 0] / 60

        appliance_names = ("clothes_washer", "clothes_dryer", "dishwasher", "cooking")
        powers_list = [
            np.loadtxt(root / f"{n}_consumption_dist.csv", delimiter=",").reshape(-1)
            for n in appliance_names
        ]
        duration_lists = [
            [[int(x) for x in row] for row in _rows(root / f"{n}_duration_dist.csv")]
            for n in appliance_names
        ]
        power_lengths = np.array([len(x) for x in powers_list], dtype=np.int64)
        duration_rows = np.array([len(x) for x in duration_lists], dtype=np.int64)
        powers = np.zeros((4, int(power_lengths.max())))
        durations = np.zeros(
            (4, int(duration_rows.max()), max(len(row) for rows in duration_lists for row in rows)),
            dtype=np.int64,
        )
        duration_lengths = np.zeros(durations.shape[:2], dtype=np.int64)
        for i, rows in enumerate(duration_lists):
            powers[i, : power_lengths[i]] = powers_list[i]
            for j, row in enumerate(rows):
                durations[i, j, : len(row)] = row
                duration_lengths[i, j] = len(row)
        if any(x <= 0 for rows in duration_lists for row in rows for x in row):
            raise ValueError("Appliance durations must be positive")

        custom = _schedule_csv(root / "schedules.csv")
        defaults = _schedule_csv(resource_path(directory, DEFAULTS))
        plugs = np.empty((3, 2, 24))
        for i, name in enumerate(("plug_loads_other", "plug_loads_tv", "ceiling_fan")):
            for day, label in enumerate(("Weekday", "Weekend")):
                plugs[i, day] = (
                    custom[name, f"PlugLoadsTV{label}Fractions"]
                    if i == 1
                    else defaults[name, f"{label}ScheduleFractions"]
                )
        plug_months = np.stack(
            [
                custom["plug_loads_other", "PlugLoadsOtherMonthlyMultipliers"],
                custom["plug_loads_tv", "PlugLoadsTVMonthlyMultipliers"],
            ]
        )
        appliance_months = np.stack(
            [
                custom[name, element]
                for name, element in (
                    ("clothes_washer", "HotWaterClothesWasherMonthlyMultiplier"),
                    ("clothes_dryer", "ClothesDryerMonthlyMultiplier"),
                    ("dishwasher", "HotWaterDishwasherMonthlyMultiplier"),
                    ("cooking_range", "CookingMonthlyMultiplier"),
                )
            ]
        )
        states = tuple(sorted({row["State"] for row in shift_rows[0]}))
        shifts = np.zeros((len(states), 2, 12), dtype=np.int64)
        month_names = (
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "July",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        )
        for day, rows in enumerate(shift_rows):
            seen = set()
            for row in rows:
                key = (states.index(row["State"]), day, month_names.index(row["Month"]))
                if key in seen:
                    raise ValueError("Duplicate schedule shift row")
                seen.add(key)
                shifts[key] = int(row["Lead"])
            if len(seen) != len(states) * 12:
                raise ValueError("Incomplete state/month schedule shifts")
        return cls(
            KernelTables(
                initial,
                transition,
                activity_values,
                activity_cdf,
                activity_lengths,
                cluster_cdf,
                cluster_lengths,
                event_values,
                event_cdf,
                event_lengths,
                powers,
                power_lengths,
                durations,
                duration_lengths,
                duration_rows,
                plugs,
                plug_months,
                appliance_months,
            ),
            states,
            shifts,
            custom["lighting_interior", "LightingInteriorMonthlyMultipliers"],
        )
