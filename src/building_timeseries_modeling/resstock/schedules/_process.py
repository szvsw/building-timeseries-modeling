"""Shared stochastic process primitives; see UPSTREAM_LICENSE.md."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _mix(value):
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@njit(cache=True)
def realization_seed(seed, identity):
    return _mix(np.uint64(seed) ^ _mix(np.uint64(identity) + np.uint64(0x9E3779B97F4A7C15)))


@njit(cache=True)
def _uniform(rng):
    rng[0] += np.uint64(0x9E3779B97F4A7C15)
    return float(_mix(rng[0]) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _integer(rng, count):
    return int(_uniform(rng) * count)


@njit(cache=True)
def _weighted(rng, cdf, count):
    u = _uniform(rng)
    low, high = 0, count - 1
    while low < high:
        mid = (low + high) // 2
        if cdf[mid] >= u:
            high = mid
        else:
            low = mid + 1
    return low


@njit(cache=True)
def _normal(rng, mean, std):
    angle = 2 * math.pi * _uniform(rng)
    radius = math.sqrt(-2 * math.log(1 - _uniform(rng)))
    return max(0.1, mean + std * radius * math.cos(angle))


@njit(cache=True)
def _normalize(values):
    maximum = values.max()
    # Explicitly defined zero-event case; upstream division by zero yields NaNs.
    if maximum > 0:
        values /= maximum
    return values


@njit(cache=True)
def _activities(occupants, rng, day_types, tables):
    quarters = len(day_types) * 96
    counts = np.zeros((quarters, 7), dtype=np.int32)
    types = np.array([0.381, 0.678, 0.843, 1.0])
    for _person in range(occupants):
        kind = _weighted(rng, types, 4)
        for day in range(len(day_types)):
            day_type = day_types[day]
            q = 0
            cdf = tables.initial[day_type, kind]
            while q < 96:
                state = _weighted(rng, cdf, 7)
                duration = 1
                if 1 <= state <= 4:
                    period = q // 32
                    n = tables.activity_lengths[day_type, kind, state - 1, period]
                    index = _weighted(
                        rng, tables.activity_cdf[day_type, kind, state - 1, period], n
                    )
                    duration = tables.activity_values[day_type, kind, state - 1, period, index]
                duration = min(duration, 96 - q)
                for k in range(duration):
                    counts[(day * 96 + q + k + 16) % quarters, state] += 1
                q += duration
                if q < 96:
                    cdf = tables.transition[day_type, kind, q - 1, state]
    return counts


@njit(cache=True)
def _event_duration(rng, tables, activity):
    index = _weighted(rng, tables.event_cdf[activity], tables.event_lengths[activity])
    return tables.event_values[activity, index]


@njit(cache=True)
def _clusters(rng, tables, activity):
    return _weighted(rng, tables.cluster_cdf[activity], tables.cluster_lengths[activity]) + 1


@njit(cache=True)
def _duration_power(rng, tables, appliance, power_row, duration_row):
    if power_row[appliance] < 0:
        power_row[appliance] = _integer(rng, tables.power_lengths[appliance])
        duration_row[appliance] = _integer(rng, tables.duration_rows[appliance])
    row = duration_row[appliance]
    index = _integer(rng, tables.duration_lengths[appliance, row])
    return tables.durations[appliance, row, index], tables.powers[appliance, power_row[appliance]]
