# Weather windows and indoor exposure

Use outdoor weather to select hours, then compare the simulated and predicted
series at those same positions in a full-year rollout. Selection never
restarts a model. Annual and cooling interruption analyses can run without
outdoor weather files.

## Select periods in Python

The selector works with 8,760 hourly observations on a non-leap,
local-standard calendar. Provide dry bulb in °C and, for a cold wind
query, wind speed in m/s. Resolve missing-value codes before selection.

```python
import numpy as np
from building_timeseries_modeling.weather import MeanTemperature, WeatherSeries, select

daily = np.full(365, 15.0)
daily[0] = 38.0
daily[20:27] = 33.0
weather = WeatherSeries(drybulb_c=np.repeat(daily, 24))
windows = select(weather, [
    MeanTemperature(name="hottest_week", days=7),
    MeanTemperature(name="around_hottest_day", days=7, rank_by="center_day"),
])
assert [event.start_day for event in windows.events] == [20, 362]
assert windows.added_hours == (168, 168)
hours = np.flatnonzero(windows.mask)
```

For an existing inference weather object use
`WeatherSeries.from_hourly(weather.hourly)`. This also accepts a recorded
six-channel array of shape `[8760, 6]`. The standalone selector can take
wet-bulb or dew-point temperatures in °C when supplied separately.

`select` returns one Boolean union mask, the events in query order and
the additional hours each query contributes. Both `start_day` and any
`anchor_hour` in these Python records count from zero. Use a single query
per call to obtain each mask separately. To compare masks from different
fixed standard clocks, use `shift_clock` with the two UTC offsets in hours
or `union_case` with a mapping of names to selections and matching offsets.
Both require integral differences between clocks. The scoring workflow
already uses aligned local hours.

## Choose a query

| Python class | YAML kind | Selection |
| --- | --- | --- |
| `MeanTemperature` | `mean_temperature` | Rank whole-day windows by mean outdoor dry bulb. Set `rank_by: center_day` to rank the middle day alone. |
| `DegreeDays` | `degree_days` | Select the largest sum of positive hourly departures above (`direction: cooling`) or below (`heating`) a balance temperature, divided by 24. The default balance is 18.5 °C. |
| `Extreme` | `extreme` | Center on the day containing the extreme hour. Set `score_hours` to rank by a trailing mean ending at that hour. For `variable: cold_wind`, supply `balance_c` to rank by positive temperature deficit times wind speed. |
| `Percentile` | `percentile` | Center on the hour nearest the empirical quantile at probability `1 - exceedance_pct / 100`. For `selection: tail`, specify `tail: upper` or `lower` to retain windows around every day reaching that tail, including equality. |

Every query has a distinct name and a window width in `days` (default 3).
Centered windows require an odd width. Mean and extreme queries accept
`direction: max` or `min` and select `top_k` disjoint windows greedily,
breaking ties chronologically. Cold wind requires the maximum and one-hour
scoring. A query fails if greedy selection cannot fit the requested count.
Windows and trailing averages can wrap across the ends of the same year.
An hour counts only once within a query, even when tail windows overlap.

## Score hourly predictions

Save this example as `windows.yaml`. Use a [recorded inference run](annual-inference.md)
with hourly predictions retained for the selected model.

```yaml
kind: hourly
models: [FF-EH-24-L]
periods: [current]
states: [baseline]
analyses:
  temperature:
    operation: temperature_windows
    thresholds_c: [30, 35]
    longest_run: true
    include_cooling_outage: true
    onset_hours: [24, 72, 168]
    prior_cooling_hours: 24
    minimum_outage_hours: 24
    queries:
      - {name: hot_week, kind: mean_temperature, days: 7}
      - {name: cold_days, kind: mean_temperature, direction: min, days: 1, top_k: 5}
    cold_queries: [cold_days]
    cold_thresholds_c: [5, 10]
    weather_demand: true
```

```sh
btm evaluate score --suite windows.yaml --predictions runs \
  --location "$location" --references "$references" --sha256 "$reference_pin" \
  --weather --weather-cache "$cache" --output results/windows
```

The weather cache is the inference cache root containing `recorded/weather`.
Without `--weather`, scoring skips the outdoor queries while retaining
annual and scheduled interruption windows. With `--weather`, a missing or
corrupt weather file stops scoring. Use `--download-weather` to enable
weather queries and allow missing files to be fetched. Projected cases
can involve many distinct weather files. Each query uses the assigned
operating weather, shared across physical states for a dwelling and period.
Recorded weather queries use dry bulb and wind speed only.

## Read the per-location results

The analysis name sets the file prefix. The example produces these tables.

* `temperature_events.parquet` records the weather identity, query, rank,
  score and inclusive local hour ends (1–8,760). If `wraps_year` is true,
  the window includes both December and January.
* `temperature.parquet` reports indoor temperature errors and exposure per
  model, case, query and threshold. A hot hour is strictly above its base.
  A cold hour is strictly below its base. Degree-hours sum the positive
  excess or deficit. Gaps, equality and the year boundary break a run.
  Incomplete windows and absent events have missing scores. Complete
  windows can have zero exposure.
* `temperature_by_cooling.parquet` groups results by cooling availability.
  Homes with no equipment and homes with equipment disabled year-round
  remain separate.
* `temperature_demand.parquet` contains electricity and delivered heating
  (cold queries) or cooling (other queries) in kW. It retains hourly
  error moments and independent peak magnitudes for each complete window.
  Target validity is specific to each channel.

The `annual` window always covers the full year. `cooling_outage` covers
the recorded interruption. Requesting `onset_hours` adds a `first_<N>h`
window for each duration and an `active_outage` window for the entire event.
These windows require positive reference cooling at least once in the
preceding `prior_cooling_hours` and zero delivery throughout the interruption.
Each onset requires its own duration. Only `active_outage` uses
`minimum_outage_hours` to check the duration before measuring the full event.
For example, a 48-hour outage can qualify for `first_24h` even if the
whole-event minimum is 72 hours. Both settings default to 24 elapsed hours.
The preceding interval and the requested onset (or whole-event minimum)
must fit in the recorded year.
Compare the `eligibility` field before comparing durations. See
[heat exposure and screening](scoring.md#heat-exposure-and-screening)
for the replay clock and exposure functions.
