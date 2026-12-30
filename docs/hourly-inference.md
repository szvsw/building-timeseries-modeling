# Hourly residential inference

Run these examples in the companion checkout after `uv sync --locked`. In a separate Python 3.13 project install the library with its `schedules` extra and supply your own paths to the sampler, predictor and EPW. Prediction needs no simulation, training dataset or cloud account.

```python
from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
model = Surrogate.load("models/feedforward.pt")

population = sampler.condition({"County": "IL, Cook County"})
homes = population.sample(8, seed=42)
buildings = homes.prepare(weather)
schedules = buildings.schedules(seed=43)

year = model.predict(buildings, schedules)
print(year.electricity_kw.sum(dim=0).max())  # coincident annual peak, kW
```

The top-level `Sampler` always conditions on no EV and no PV, including for national draws, custom priors and inventories. These are observations in the joint distribution. The model rejects conflicting observations. The [unrestricted ResStock sampler](resstock-sampling.md) remains available for other analyses.

## What is known about each dwelling?

A dictionary selects a population. A DataFrame supplies different evidence for each dwelling. Select the observation columns explicitly, leaving out geometry objects and other metadata. Missing cells mean unknown. The literal ResStock label `"None"` can mean absent equipment. Keep numeric option labels such as `"3"` as strings. The lower-level dictionary API also accepts integer category codes.

```python
import pandas as pd

inventory = pd.DataFrame(
    {"Vintage": ["1980s", None], "Heating Fuel": [None, "Natural Gas"]},
    index=["east", "west"],
)
stock = population.condition(inventory)
draws = stock.sample(trials=10, seed=42)
print(draws.to_frame().loc[(0, "west")])
buildings = draws.prepare(weather)
schedules = buildings.schedules(seed=43)
week = model.predict(buildings, schedules, start="2018-07-01", end="2018-07-08")
print(week.dims)  # trial, building, hour
peaks_kw = week.electricity_kw.sum(dim=1).amax(dim=-1)
```

Each trial includes every building once in the original index order. Buildings with identical observations share the conditional distribution and receive independent draws. The probabilities stay fixed across trials. Use a shared weather site per call. Split a multi-site inventory by its intended weather file and align clocks before combining profiles.

### Reusing distributions

The national file contains the compiled ResStock probability tables. `Sampler.load` reads those tables directly. A dictionary passed to `condition` compiles one distribution for repeated draws. You can also save that distribution with `population.save(path)` and reload it in another process.

With a DataFrame, `condition` validates rows and encodes observations. For one set of trials, call `stock.sample(trials=256, seed=42)`. Rows with the same known fields share work even when their values differ. For example, one inventory can include homes in different counties and PUMAs. You can leave either column blank where it is unknown.

For repeated batches on the same inventory, retain the shared tables in memory.

```python
stock = population.condition(inventory).compile()
first = stock.sample(trials=256, seed=42)
second = stock.sample(trials=256, seed=43)
```

Changing evidence or priors calls for a new inventory. The [sampling guide](resstock-sampling.md#conditioning-an-inventory) explains how the library handles rare observations. Reusing a seed reproduces draws with the same library version, input order, device and batch sizes. Changing the batching or upgrading the sampler can change individual draws.

The result holds all 161 national characteristics as 64-bit codes. A million draws need about 1.2 GiB for the codes alone. For larger inventories, process a few trials at a time. Keep one random generator so that each call advances the same random stream.

```python
import torch

rng = torch.Generator(device=population.device).manual_seed(42)
for block in range(10):
    draws = stock.sample(trials=100, generator=rng)
    # Analyze or save this block before releasing it.
    del draws
```

Each block starts at trial zero. Add `100 * block` to its trial numbers if combining results. Preparation, schedules and hourly predictions need additional memory. Use smaller blocks for those steps.

For national draws and when adding the ownership filters exceeds the sparse compilation budget, the sampler applies those filters by bounded rejection. In the latter case the compilation report describes the tables before rejection. A shortfall raises an error.

### Replacing priors

```python
from building_timeseries_modeling import Categorical

alternative = sampler.with_priors({"Usage Level": Categorical({"Medium": 0.6, "High": 0.4})})
homes = alternative.condition({"County": "IL, Cook County"}).sample(1000, seed=42)
```

This replaces the entire probability table for appliance usage with independent relative weights. Omitted choices receive zero probability. Downstream tables still use the sampled usage level. Apply priors **before** conditioning because observations can change the resulting shares. Changing a prior can also create combinations with no downstream support, which raise an error. See [sampling](resstock-sampling.md) for table-level dependencies and exact conditioning limits.

## Prepared homes and paired experiments

Inspect `buildings.to_frame()` for the physical inputs with dwelling IDs. For directly supplied homes, omitted EV and PV columns default to "No". Explicit values and status codes must confirm absence.

A sampled home may report a week of heating or cooling unavailability without dates. Preparation assumes normal availability for such partial outages. It uses "Never" for the outage input and keeps the original duration under `sampled.heating_unavailable_days` or `sampled.cooling_unavailable_days`. Dated outages, year-round unavailability, missing equipment and seasonal controls still apply. This assumption can understate discomfort during an actual outage.

```python
other = Weather.from_epw("weather/chicago-2017.epw")
resized = buildings.resize_hvac(weather=other)
larger = buildings.with_capacities(cooling_kw=1.25 * buildings.cooling_capacity_kw)

fixed = model.predict(buildings, schedules, other)
replacement = model.predict(resized, schedules, other)
sensitivity = model.predict(larger, schedules, other)
```

An operating-weather change retains the installed capacities, construction climate, controls and schedule realizations. Explicit resizing recalculates capacities only. Manual overrides accept a scalar or an aligned tensor in thermal kW for `cooling_kw`, `primary_heating_kw`, `secondary_heating_kw` and `backup_kw`. They preserve absent systems. Total heating includes secondary heat and excludes heat-pump backup.

Use `Buildings.from_frame(facts, weather)` for complete canonical rows with supplied capacities and descriptors. For a single home, `buildings.schedules_from_frame(activities)` accepts a complete, already played local-standard activity table with interval-ending quarter hours. See the [activity fixture](../tests/fixtures/single_building_year/activities.parquet) for the columns. Generated schedules retain their own full-year normalization and apply daylight-saving playback once.

### Comparing operating weather

Prepare the homes once with the weather used for equipment sizing. To compare operating climates for those same homes, pass a mapping of names or years to weather files.

```python
cases = model.predict_weather_scenarios(
    buildings, schedules, {"reference": weather, "alternative": other}
)
for name, result in cases.items():
    total_kw = result.electricity_kw.sum(dim=result.dims.index("building"))
    print(name, total_kw.amax(dim=-1))  # peak kW per trial and schedule draw
```

Each result matches an individual `predict` call with the same options. All keys share the same time window and standard UTC offset. Use files appropriate to the site. Changing weather supplies six new hourly series and their history. It does not relocate the homes, resize equipment, or recalculate the reference climate used for schedules and controls. Each scenario starts its own recurrent state.

The method generates activities and expands physical inputs once per batch. All results remain on the model device together. Five full years for 1,000 homes with one schedule each use about 1.14 GiB for the seven output channels alone. Split large inventories into requests and preserve the schedule draws as shown below.

### Pairing schedules across requests

**Keep the same households before and after an HVAC change.** Reuse one `Schedules` object. Suppose `east` and `west` in the inventory above identify two building footprints. Each stock trial samples the unknown characteristics of both homes. Within each trial, `realizations=2` gives each home two independent activity schedules.

```python
homes = stock.sample(trials=2, seed=42).prepare(weather)
schedules = homes.schedules(seed=43, realizations=2)
larger = homes.with_capacities(cooling_kw=1.25 * homes.cooling_capacity_kw)
before = model.predict(homes, schedules, end="2018-01-02")
after = model.predict(larger, schedules, end="2018-01-02")
change_kw = after.electricity_kw - before.electricity_kw  # [trial, building, schedule, hour]
```

Each draw includes an entire year of joint household activities, including occupancy, lighting and appliance use. Two stock trials and two draws per home give four predictions per footprint for each weather file. Each comparison uses the same draw on both sides. To vary behavior while holding the homes fixed, change the schedule seed. A second call with the same seed, inputs and order repeats the draws.

**Replay a subset or reorder rows.** By default the generator numbers streams from zero in trial, building, realization order. Changing the row order or the number of realizations can shift those IDs. Keep the numbering from the full inventory when you want the same draws in a new request. For example, the second trial of `west` used IDs 6 and 7.

```python
from building_timeseries_modeling import Buildings

rows = homes.to_frame()  # indexed by (trial, building)
selected = rows.loc[1].loc[["west"]]
subset = Buildings.from_frame(selected, weather)
keep = schedules.draw_ids.loc[1].loc[selected.index]
paired = subset.schedules(seed=43, realizations=2, realization_ids=keep.to_numpy().ravel())
```

Even with one realization per home, moving a row changes its default ID. In this inventory, `homes.schedules(seed=43).draw_ids.loc[(1, "west"), 0]` is 3. A fresh one-row request would start at 0. Use the original seed and ID 3 to reproduce that household's activities. Inspecting `draw_ids` does not generate any activities.

For explicit IDs, supply one flat sequence of unique nonnegative int64 values per request. Retain your original IDs if you supplied them yourself. A GIS building ID alone would repeat across trials. Reusing a seed and ID preserves the random stream. Exact traces also depend on the [schedule inputs](resstock-schedules.md#from-categorical-samples), including occupant count, appliance and fan presence, state, location and ceiling-fan season. Heating and cooling capacities do not enter schedule generation.

## Time, state and units

Predictions use the fixed 2018 local-standard calendar. An EPW must provide one complete non-leap year. Source years may vary. The library checks ordered months, days, hours, weather values and the site's UTC offset against ResStock county clocks. The model applies its 2018 daylight-saving schedule to household behavior and controls. Weather and output timestamps stay on local standard time.

- `start` is inclusive and `end` exclusive, on whole hours. `time[0]` at midnight labels the mean over midnight to 01:00. `interval_ends` gives the other convention.
- All models gather the preceding quarter-hour inputs they require. Missing pre-year forcing repeats January 1 by default. Use `boundary="periodic"` to wrap to December instead.
- `Surrogate.predict()` resets GRU state every 101 hours by default, starting at midnight on January 1. Set `reset_every_hours` to a positive integer to change the interval or `None` for continuous state. Resets preserve weather and activity history. The reset clock stays fixed when you change the requested window or chunk size.
- A short GRU run uses up to 24 preceding hours of state warmup, starting no earlier than the last reset or January 1. Use `warmup_hours=None` to match a slice of the annual prediction with the same reset settings, or `0` to start cold at the requested hour. Feedforward models ignore both settings.
- Power outputs are hourly means in kW. Summing over complete hours yields kWh. Delivered heating and cooling are thermal loads. Indoor temperature is in °C. Raw model outputs are retained, including small negative estimates.
- A second schedule realization adds a schedule axis before the hour. Repeated schedules for a single dwelling have dimensions `(schedule, hour)`. Stock trials keep both trial and building axes. Sum simultaneous demand over buildings within each trial. Summarize alternative realizations separately.

Named tensors stay on the device selected by `Surrogate.load(..., device="cuda")` or the CPU default. Use `to_frame()` or `to_xarray()` for CPU analysis, installing xarray separately for the latter.

`Surrogate.predict()` processes up to 128 schedule realizations per batch on CUDA and 32 on CPU. Each network pass covers up to 512 hours. For lower memory use, try `model.predict(buildings, schedules, batch_size=8, chunk_hours=168)`. Either limit can be set independently. They control intermediate memory. The returned tensor still contains all requested hours and realizations.

## Artifact access

Local paths work offline. The national sampler expands once under `BTM_CACHE` (default `~/.cache/building-timeseries`). The library includes [pinned schedule resources](../src/building_timeseries_modeling/resstock/schedules/release/LICENSE.md) and a [ResStock county clock table](../src/building_timeseries_modeling/resstock/UPSTREAM_LICENSE.md).

For an independently hosted copy of the [checkpoint collection](../src/building_timeseries_modeling/paper_models.json), set `BTM_ARTIFACT_URL` to its versioned HTTPS directory, or a local `file://` directory URI. Use `Surrogate.load("paper:h24-ff-encoders-heads")` or `Sampler.load("paper:resstock")`. Model files use the manifest key plus `.pt`. The sampler is `resstock.pt.gz`. SHA-256 digests describe the uncompressed files and are checked before use. No public bucket is assumed.
