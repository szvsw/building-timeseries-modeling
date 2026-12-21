# Joint ResStock schedules

`building_timeseries_modeling.resstock.schedules` generates joint annual household
activity and occupancy realizations without OpenStudio, EnergyPlus, or Ruby.
It supports many realizations for one building and one or more realizations for
each of many buildings. Shared date windows are selected from complete annual
realizations, preserving temporal relationships and annual normalization.

The generator accepts [categorical characteristic samples](resstock-sampling.md)
directly, with explicit lighting location and fan-season controls.

For end-to-end prediction, [hourly inference](hourly-inference.md) uses the
versioned schedule resources shipped with the library. It also handles clock
alignment and normalization for each household realization.

## Setup and source preparation

Install the optional compiled CPU runtime from the repository root:

```sh
uv sync --locked --extra schedules
```

The generator ports the schedule routines from ResStock 2025 Release 1, commit
`dfb702d505b9826ce4f0061073464c42ce9bbc5a`. The bundled manifest records Git blob
identities for the schedule resources and HPXML defaults. Resource acquisition
is explicit; importing or sampling never downloads anything.

```python
from pathlib import Path
from building_timeseries_modeling.resstock.schedules import (
    ScheduleBuilding,
    ScheduleGenerator,
    ScheduleResources,
    ScheduleWindow,
    acquire_sources,
)

cache = acquire_sources(Path("data/resstock-schedules/2025-release-1"))
resources = ScheduleResources.load(cache)
```

Acquisition reuses matching cached files and rejects changed files. Loading
verifies all manifest entries before preparing resident numerical tables. Keep
the cache out of Git. Source attribution and redistribution terms are in
`src/building_timeseries_modeling/resstock/schedules/UPSTREAM_LICENSE.md`.

## Known building inputs

```python
building = ScheduleBuilding(
    occupants=3,
    state="MA",
    latitude=42.36,
    longitude=-71.06,
    utc_offset_hours=-5,
    equipment=frozenset(
        {
            "clothes_washer",
            "clothes_dryer",
            "dishwasher",
            "cooking_range",
            "plug_loads_other",
            "plug_loads_tv",
            "ceiling_fan",
        }
    ),
    ceiling_fan_months=(False,) * 4 + (True,) * 5 + (False,) * 3,
)
generator = ScheduleGenerator(resources, [building])
```

Occupant count is a known nonnegative integer. State is the uppercase two-letter
code used by the source timing tables. Coordinates and the standard UTC offset
determine lighting profiles. Equipment membership means present; omission means
known absent. The API does not infer missing facts. A present ceiling fan requires
twelve explicit active-month flags, January through December; callers determine
these from their construction/control context. The flags above illustrate the
API and are not an inferred weather policy.

## From categorical samples

```python
from building_timeseries_modeling.resstock.schedules import ScheduleLocation

population = sampler.condition(
    {
        "PUMA": "MA, 00100",
        "Vintage": "1980s",
        "Geometry Building Type RECS": "Single-Family Detached",
    }
)
dwellings = population.sample(1000)
location = ScheduleLocation(
    latitude=42.45,
    longitude=-73.25,
    utc_offset_hours=-5,
    ceiling_fan_months=(False,) * 4 + (True,) * 5 + (False,) * 3,
)
generator = ScheduleGenerator.from_samples(resources, dwellings, locations=location)
week = generator.sample(
    seed=57,
    windows=[ScheduleWindow("2018-02-07", "2018-02-14")],
)
coefficients_per_hour = week.rate_coefficients  # [1000,11]
rates_per_hour = week.annual_normalized_activity  # [1000,672,11]
```

`from_samples` reads the canonical codes for occupants, state, washer presence,
dryer, dishwasher, cooking range and ceiling fan. It reuses the bundled release
option mappings used by physical preparation; for example, `10+` occupants means
11 and the `Standard Efficiency, No usage` fan option disables the fan. Unknown,
not-applicable and unsupported selected options fail explicitly. The pinned
ordinary dwelling constructor supplies other/TV plug loads; their usage
multipliers affect subsequent physical budgets, not normalized trace generation.

This is a CPU preparation boundary, including a transfer of seven selected
columns if feature samples reside on CUDA. Location/standard UTC offset and fan
months are caller-supplied facts or policies. Pass a shared `ScheduleLocation`
deliberately, as above, or a sequence with one context per sampled dwelling.
The example coordinates represent this Berkshire County PUMA; its fan months
are illustrative. `building_rows` maps schedule rows to the original sample order.
Preparation deduplicates lighting-profile calculations for shared locations.

## Both batching patterns

```python
# 100 independent joint realizations of the same building.
samples = generator.sample(samples_per_building=100, seed=57)

# One realization per building, sharing the prepared probability tables.
many = ScheduleGenerator(resources, [building, another_building])
samples = many.sample(seed=57)

# Each building can also receive the same number of repeated realizations.
for samples in many.batches(samples_per_building=1000, batch_size=16, seed=57):
    consume(samples)
```

Rows are building-major: every realization of the first building precedes every
realization of the second. `building_rows` indexes the constructor's building
sequence. `realization_ids` identifies the independent random stream for each row.
The default IDs are `0..N-1` in request order. Explicit unique nonnegative int64
IDs preserve identity when reordering buildings or partitioning a larger request:

```python
samples = many.sample(seed=57, realization_ids=[101, 205])
```

For the same implementation, inputs, base seed, and realization ID, batch size,
worker scheduling, and requested windows do not change a realization. Distinct
IDs are required within a request. Reusing an ID in a separate request deliberately
reuses its random stream. Native Ruby seeded sequences are not reproduced:
the port uses explicit SplitMix64 streams with the source's main/end-use stream
structure. Cross-version/platform bitwise numerical identity is not promised.

## Whole years and shared date windows

```python
windows = [
    ScheduleWindow("2018-07-04", "2018-07-11"),
    ScheduleWindow("2018-08-04", "2018-08-11"),
    ScheduleWindow("2018-01-04", "2018-01-11"),
    ScheduleWindow("2018-02-04", "2018-02-11"),
]
samples = many.sample(samples_per_building=10, seed=57, windows=windows)
```

`windows=None` returns the full year. Every realization receives the same
half-open `[start, end)` windows. Endpoints are naive ISO dates/datetimes aligned
to 15 minutes within `[2018-01-01, 2019-01-01]`. Windows concatenate in supplied
order, including overlaps; `window_slices` preserves their boundaries.
`quarter_indices` retains positions in the full year. `interval_ends` returns
NumPy datetime labels: annual interval zero ends at January 1 00:15; the last
interval ends at January 1, 2019 00:00.

The clock is explicitly `schedule_file`: the source generator's naive calendar,
including its household and state/month timing shifts. This component does not
apply EnergyPlus DST playback or convert exported simulation timestamps to the
ML pipeline's local-standard clock. Treat that alignment as a separate adapter.
Only the non-leap 2018 calendar is currently implemented.

The annual stochastic process precedes selection. This preserves persistent
occupant types, appliance-distribution draws, linked events, calendar shifts and
annual maxima. Events are integrated directly into quarter-hour bins, without
constructing annual minute arrays. The generator retains full-year quarter
statistics but writes only requested output times. Short windows reduce output
work and memory; they do not shorten the annual behavioral process or estimate
normalizers from a subset of days.

## Output meaning and missingness

`ScheduleBatch` contains:

| Field | Shape | Meaning |
| --- | --- | --- |
| `fractions` | `[realization, time, 12]` | Float32 schedule fractions |
| `annual_means` | `[realization, 11]` | Float64 activity means over the full year, before cropping/output rounding |
| `available` | `[realization, 12]` | Boolean channel availability |
| `building_rows`, `realization_ids` | `[realization]` | Building and random-stream identities |
| `quarter_indices` | `[time]` | Positions in the complete 35,040-quarter year |
| `annual_event_counts` | `[realization, 5]` | Actual annual washer/dishwasher/cooking power triggers and washer/dishwasher water occasions; `event_count_names` gives order |

The first eleven channels follow `resstock.expansion.ACTIVITY_NAMES`: clothes
washer, clothes dryer, dishwasher, cooking range, other plug loads, TV plug loads,
interior lighting, ceiling fan, washer hot water, dishwasher hot water, and
fixture hot water. Channel twelve is `occupants`, the fraction of occupants at
home, including sleeping occupants. The `names` property lists exact field names;
`occupancy_fraction` selects the final channel.

Activity fractions are dimensionless, normalized by each source channel's annual
maximum. They are not kW, gallons/minute, or energy budgets. Fixture hot water
preserves the source combination of separately normalized sink, shower, and bath
traces, then normalizes their sum. Washer and dryer events remain linked. All
channels share the same latent occupant activities. The source fan formula's
minimum-load contribution is preserved even in inactive months; the month flags
are not a final hard zero mask.

`full_load_hours` is `annual_means * 8760`. `rate_coefficients` is its reciprocal
for available, nonzero channels, and zero otherwise: float64 `[realization,11]`
in `1/hour`. `normalization_valid` identifies the positive, available integrals.
`annual_normalized_activity` multiplies raw fractions by the coefficients to
produce float32 rates in `1/hour`, whose full-year integral is one for each valid
channel. Cropped windows use these same annual denominators. Internal fractions
are retained before the Ruby CSV export's three-significant-digit rounding.

These coefficients contain schedule normalization, not physical budgets.
Multiplying an annual kWh budget by the corresponding rate gives kW; multiplying
annual litres gives litres/hour. Raw fractions plus their `<activity>.mean`
columns also support the existing `Activities.from_raw`/state-preparation path
once the remaining building, climate and clock inputs have been supplied.
Actual event counts describe the realized annual appliance triggers; they are
neither latent activity starts nor parameter-based expectations.

Absent equipment yields zero storage placeholders, false availability, and NaN
annual means. A dryer without a washer has no generated dryer trace. Vacant
buildings have known-zero occupancy; all eleven stochastic activity channels are
unavailable, reflecting the source wrapper's choice to skip their generation.
An available channel with no events has a defined zero trace and zero annual
mean. The port explicitly defines this zero-event case instead of dividing by
zero. Normalized activity returns zero for both unavailable and zero-event
channels; retain `available` to distinguish them.

## Execution and memory

The numerical engine uses Numba-compiled CPU loops, parallel across realizations.
It handles variable activity durations, event clusters, shared occupant states,
and washer/dryer sequencing without Python work per realization in the hot path.
Water pulses are integrated additively and power intervals are unioned to preserve
the source's overwrite behavior, including overlapping/out-of-order dryer events.
Background profiles use exact piecewise integration through household and daily
minute shifts. Fixture component maxima are retained before their combined
normalization. The maintained engine has one event-based implementation; the
older dense engine remains only as a development reference in the prototype folder.
There is no `torch.jit`, Torch compiler, or CUDA generation backend at present.
`device="cuda"` transfers completed outputs to that device; it does not accelerate
generation. All batch tensors move together. No global Torch/Numba thread or RNG
settings are changed by the library.

Compilation adds first-use latency; Numba caches compiled kernels on disk.
Prepare resources/building contexts once and reuse the generator. Set
`NUMBA_NUM_THREADS` before starting Python when explicitly budgeting CPU workers.
Annual intermediate arrays exist per active worker; `batch_size` also limits
concurrent realizations. Use `batches()` to bound retained output memory.
`sample()` collects and concatenates all outputs and therefore has additional
peak memory during concatenation.

Annual fraction payload alone is 1,681,920 bytes per realization (about 1.60 MiB),
or 26.9 MB for a batch of sixteen. Resource tables, annual intermediates, metadata,
and runtime allocations are additional. Four seven-day windows require 129,024
fraction bytes per realization. These are array payloads, not measured process
peak memory or guaranteed capacity limits.

## Verification and supported boundary

Focused synthetic tests verify exact annual/window selection and normalization,
arbitrary minute timing shifts, realization identity across layouts/chunks,
equipment absence, vacancy, canonical feature decoding and invalid requests:

```sh
uv run --locked --extra schedules pytest -q tests/resstock/test_schedules.py
```

This implements the eleven supported activities plus occupancy. EV charging,
garage lighting as a separate channel, arbitrary HPXML construction, outages,
demand-response edits, direct window-only generation, and GPU generation are
outside the current API. Matching the source algorithm does not establish that
its behavioral distributions match a particular observed household.
