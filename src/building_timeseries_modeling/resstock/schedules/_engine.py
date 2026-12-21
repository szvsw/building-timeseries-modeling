"""Annual event accumulation with exact annual normalization and selected outputs.

Port of pinned routines; see the library schedules/UPSTREAM_LICENSE.md. The RNG
calls and event rules are preserved, but events are deposited directly into their
shifted 15-minute bins. No minute-resolution annual arrays are constructed.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from . import _process as e


@njit(cache=True)
def _deposit(values, start, length, flow, shift, leads):
    """Integrate a constant raw-minute interval after the two source rotations."""
    while length > 0:
        shifted = (start - shift) % 525600
        day = shifted // 1440
        within = shifted % 1440
        segment = min(length, 1440 - within)
        output = day * 1440 + (within - leads[day]) % 1440
        segment = min(segment, 1440 - output % 1440)
        remaining = segment
        while remaining > 0:
            amount = min(remaining, 15 - output % 15)
            values[output // 15] += amount * flow
            remaining -= amount
            output += amount
        start += segment
        length -= segment


@njit(cache=True)
def _piecewise_integral(values, start, length):
    """At most two source quarters overlap a segment of at most fifteen minutes."""
    first = min(length, 15 - start % 15)
    total = first * values[start // 15]
    if first < length:
        total += (length - first) * values[(start // 15 + 1) % 35040]
    return total


@njit(cache=True)
def _gather_quarters(values, shift, leads, selected):
    output = np.empty(len(selected))
    for i in range(len(selected)):
        q = selected[i]
        day = q // 96
        within = ((q % 96) * 15 + leads[day]) % 1440
        first = min(15, 1440 - within)
        source = (day * 1440 + within + shift) % 525600
        total = _piecewise_integral(values, source, first)
        if first < 15:
            # The daily rotation wraps within the same day, before the annual shift.
            source = (day * 1440 + shift) % 525600
            total += _piecewise_integral(values, source, 15 - first)
        output[i] = total / 15
    return output


@njit(cache=True)
def _sink(counts, occupants, rng, shift, leads):
    values = np.zeros(35040)
    duration_cdf = np.cumsum(
        np.array([0.901242, 0.076572, 0.01722, 0.003798, 0.000944, 0.000154, 4.6e-5, 2.2e-5, 2e-6])
    )
    event_cdf = np.cumsum(
        np.array(
            [
                0.62458,
                0.18693,
                0.08011,
                0.0433,
                0.02178,
                0.01504,
                0.0083,
                0.00467,
                0.0057,
                0.00285,
                0.00181,
                0.00233,
                0.0013,
                0.00104,
                0.00026,
            ]
        )
    )
    hourly = np.array(
        [
            0.007,
            0.018,
            0.042,
            0.062,
            0.066,
            0.062,
            0.054,
            0.05,
            0.049,
            0.045,
            0.041,
            0.043,
            0.048,
            0.065,
            0.075,
            0.069,
            0.057,
            0.048,
            0.04,
            0.027,
            0.014,
            0.007,
            0.005,
            0.005,
        ]
    )
    clusters = int(6657 * (0.29 * occupants + 0.26) / 365)
    flow = e._normal(rng, 1.14, 0.61)
    for day in range(len(counts) // 96):
        eligible = np.zeros(96, dtype=np.bool_)
        weights = np.zeros(96)
        for q in range(96):
            eligible[q] = counts[day * 96 + q, 0] + counts[day * 96 + q, 5] < occupants
            if eligible[q]:
                weights[q] = hourly[q // 4]
        total = weights.sum()
        if total <= 0:
            continue
        cdf = np.cumsum(weights / total)
        generated = 0
        for _attempt in range(200):
            if generated >= clusters:
                break
            q = e._weighted(rng, cdf, 96)
            if not eligible[q]:
                continue
            eligible[q] = False
            generated += 1
            events = e._weighted(rng, event_cdf, 15) + 1
            start, end = q * 15, (q + 1) * 15
            for _event in range(events):
                duration = min(e._weighted(rng, duration_cdf, 9) + 1, end - start)
                _deposit(values, day * 1440 + start, duration, flow, shift, leads)
                start += duration + 2
                if start >= end:
                    break
    return values


@njit(cache=True)
def _water(counts, rng, tables, appliance, shift, leads):
    values = np.zeros(35040)
    state = 2 if appliance == 0 else 4
    flow = e._normal(rng, 2.2 if appliance == 0 else 1.39, 0.62 if appliance == 0 else 0.2)
    gap = 4 if appliance == 0 else 10
    load_cdf = np.cumsum(np.array([0.682926829, 0.227642276, 0.056910569, 0.032520325]))
    q, occasions = 0, 0
    while q < 35040:
        jump = 1
        if counts[q, state] > 0:
            occasions += 1
            loads = e._weighted(rng, load_cdf, 4) + 1 if appliance == 0 else 1
            start, m = q * 15, 0
            for _load in range(loads):
                events = e._clusters(rng, tables, appliance)
                for _event in range(events):
                    duration = e._event_duration(rng, tables, appliance)
                    length = math.ceil(duration)
                    actual = min(length, 525600 - start - m)
                    _deposit(values, start + m, actual, flow * duration / length, shift, leads)
                    m += actual
                    if start + m >= 525600:
                        break
                    m += min(gap, 525600 - start - m)
                    if start + m >= 525600:
                        break
                if start + m >= 525600:
                    break
            if appliance == 0 and start + m >= 525600:
                break
            jump = max(jump, 1 + m // 15)
        q += jump
    return values, occasions


@njit(cache=True)
def _bath_shower(counts, rng, tables, shift, leads):
    bath_flow = e._normal(rng, 4.4, 1.17)
    shower_flow = e._normal(rng, 2.25, 0.68)
    bath, shower = np.zeros(35040), np.zeros(35040)
    q = 0
    while q < 35040:
        jump, start = 1, q * 15
        for _person in range(counts[q, 1]):
            m = 0
            if e._uniform(rng) <= 0.078843:
                duration = e._normal(rng, 5.65, 2.09)
                length = math.ceil(duration)
                m = min(length, 525600 - start)
                _deposit(bath, start, m, bath_flow * duration / length, shift, leads)
            else:
                events = e._clusters(rng, tables, 2)
                for _event in range(events):
                    duration = e._event_duration(rng, tables, 2)
                    length = math.ceil(duration)
                    actual = min(length, 525600 - start - m)
                    _deposit(
                        shower, start + m, actual, shower_flow * duration / length, shift, leads
                    )
                    m += actual
                    m += min(30, 525600 - start - m)
                    if start + m >= 525600:
                        break
            jump = max(jump, 1 + m // 15)
        q += jump
    return shower, bath


@njit(cache=True)
def _union(intervals, count, power, shift, leads):
    """Source power writes a fixed household power; overlapping pulses overwrite."""
    values = np.zeros(35040)
    if count == 0:
        return values
    order = np.argsort(intervals[:count, 0])
    last = 0
    for i in order:
        start, stop = intervals[i, 0], intervals[i, 1]
        if stop > max(start, last):
            _deposit(values, max(start, last), stop - max(start, last), power, shift, leads)
        last = max(last, stop)
    return values


@njit(cache=True)
def _power(counts, rng, dryer_rng, tables, appliance, months, shift, leads):
    # At most one new event every two visited quarters (active then inactive).
    intervals = np.empty((17520, 2), dtype=np.int64)
    dry_intervals = np.empty((17520, 2), dtype=np.int64)
    power_row, duration_row = np.full(4, -1), np.full(4, -1)
    state = 2 if appliance == 0 else 4 if appliance == 2 else 3
    q, previous, events = 0, 0, 0
    power, dry_power = 0.0, 0.0
    while q < 35040:
        active = min(counts[q, state], 1)
        jump = 1
        if active > 0 and previous == 0:
            duration, power = e._duration_power(rng, tables, appliance, power_row, duration_row)
            month = months[q // 96]
            length = min(
                int(duration * 15 * tables.appliance_months[appliance, month]), 525600 - q * 15
            )
            intervals[events, 0] = q * 15
            intervals[events, 1] = q * 15 + length
            jump = duration
            if appliance == 0:
                dry_duration, dry_power = e._duration_power(
                    dryer_rng, tables, 1, power_row, duration_row
                )
                start = q * 15 + length
                dry_length = min(
                    int(dry_duration * 15 * tables.appliance_months[1, month]), 525600 - start
                )
                dry_intervals[events, 0] = start
                dry_intervals[events, 1] = start + dry_length
                jump += dry_duration
            events += 1
        previous = active
        q += jump
    values = _union(intervals, events, power, shift, leads)
    dryer = (
        _union(dry_intervals, events, dry_power, shift, leads)
        if appliance == 0
        else np.zeros(35040)
    )
    return values, dryer, events


@njit(cache=True)
def _fractions(values, selected):
    maximum = values.max()
    result = np.zeros(len(selected))
    mean = 0.0
    if maximum > 0:
        result = values[selected] / maximum
        mean = values.sum() / (35040 * maximum)
    return result, mean


@njit(cache=True)
def _realization(
    occupants, present, fan_months, lighting, leads, days, months, tables, seed, selected
):
    result = np.zeros((len(selected), 12), dtype=np.float32)
    means = np.zeros(11, dtype=np.float64)
    occasions = np.zeros(5, dtype=np.int64)  # CW, DW, cooking power; CW, DW water
    if occupants == 0:
        return result, means, occasions
    rng = np.empty(1, dtype=np.uint64)
    rng[0] = seed
    srng = rng.copy()
    streams = np.empty((6, 1), dtype=np.uint64)
    for i in range(6):
        streams[i, 0] = np.uint64(e._integer(srng, 4294967296))
    counts = e._activities(occupants, rng, days, tables)
    shift = int(e._uniform(rng) * 60) - 30
    home = 1 - counts[:, 5] / occupants
    awake = 1 - (counts[:, 5] + counts[:, 0]) / occupants
    result[:, 11] = _gather_quarters(home, shift, leads, selected)
    for channel, plug in ((4, 0), (5, 1), (7, 2), (6, 3)):
        if plug < 3 and not present[4 + plug]:
            continue
        raw = np.empty(35040)
        for d in range(365):
            shape = lighting[months[d]] if plug == 3 else tables.plugs[plug, days[d]]
            minimum = shape.min()
            multiplier = (
                1.0
                if plug == 3
                else fan_months[months[d]]
                if plug == 2
                else tables.plug_months[plug, months[d]]
            )
            for q in range(96):
                raw[d * 96 + q] = (
                    minimum + (shape[q // 4] * multiplier - minimum) * awake[d * 96 + q]
                )
        # Annual shifted maxima are needed by the raw-fraction interface.
        # This quarter gather replaces the source's dense minute arrays.
        shifted = _gather_quarters(raw, shift, leads, np.arange(35040))
        result[:, channel], means[channel] = _fractions(shifted, selected)
    sink = _sink(counts, occupants, streams[0], shift, leads)
    shower, bath = _bath_shower(counts, streams[0], tables, shift, leads)
    fixtures = e._normalize(sink) + e._normalize(shower) + e._normalize(bath)
    result[:, 10], means[10] = _fractions(fixtures, selected)
    if present[2]:
        water, occasions[4] = _water(counts, streams[1], tables, 1, shift, leads)
        result[:, 9], means[9] = _fractions(water, selected)
        power, _, occasions[1] = _power(
            counts, streams[1], streams[3], tables, 2, months, shift, leads
        )
        result[:, 2], means[2] = _fractions(power, selected)
    if present[0]:
        water, occasions[3] = _water(counts, streams[2], tables, 0, shift, leads)
        result[:, 8], means[8] = _fractions(water, selected)
        power, dryer, occasions[0] = _power(
            counts, streams[2], streams[3], tables, 0, months, shift, leads
        )
        result[:, 0], means[0] = _fractions(power, selected)
        if present[1]:
            result[:, 1], means[1] = _fractions(dryer, selected)
    if present[3]:
        power, _, occasions[2] = _power(
            counts, streams[5], streams[3], tables, 3, months, shift, leads
        )
        result[:, 3], means[3] = _fractions(power, selected)
    return result, means, occasions


@njit(cache=True, parallel=True, nogil=True)
def generate_batch(
    rows,
    identities,
    seed,
    occupants,
    present,
    fan_months,
    lighting,
    leads,
    days,
    months,
    tables,
    selected,
):
    output = np.empty((len(rows), len(selected), 12), dtype=np.float32)
    means = np.empty((len(rows), 11), dtype=np.float64)
    occasions = np.empty((len(rows), 5), dtype=np.int64)
    for i in prange(len(rows)):
        b = rows[i]
        output[i], means[i], occasions[i] = _realization(
            occupants[b],
            present[b],
            fan_months[b],
            lighting[b],
            leads[b],
            days,
            months,
            tables,
            e.realization_seed(seed, identities[i]),
            selected,
        )
    return output, means, occasions
