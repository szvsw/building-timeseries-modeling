# Building Timeseries Modeling

Sample US homes, generate household schedules and predict hourly energy use and indoor temperature with pretrained building energy models.

**[Start with the runnable examples](https://github.com/szvsw/building-timeseries-modeling-examples)** for four pretrained models, a compiled national sampler, two weather files and seven short Python scripts. You can make predictions without a cloud account, training data or simulation software.

## Use the library

The following example uses files in the root of the [examples repository](https://github.com/szvsw/building-timeseries-modeling-examples). Each row of the result represents a dwelling. Summing across dwellings at each hour gives the coincident demand.

```python
from building_timeseries_modeling import Sampler, Surrogate, Weather

sampler = Sampler.load("data/resstock.pt.gz")
weather = Weather.from_epw("weather/chicago-2019.epw")
model = Surrogate.load("models/feedforward.pt")

homes = sampler.condition({"County": "IL, Cook County"}).sample(4, seed=42)
buildings = homes.prepare(weather)
schedules = buildings.schedules(seed=43)
year = model.predict(buildings, schedules, weather)
peak_kw = year.electricity_kw.sum(dim=0).max()
```

## Guides

- [Hourly inference](docs/hourly-inference.md) covers partially observed inventories, equipment capacities, weather scenarios, time conventions and aggregation.
- [Sampling](docs/resstock-sampling.md) describes ResStock tables, conditional distributions and custom priors.
- [Schedules](docs/resstock-schedules.md) explains household activities, annual normalization and timing.
- [Training](docs/training.md) describes the architecture comparison, fitting inputs, loss and evaluation.
- [Research datasets](docs/datasets.md) shows how to inspect a pinned manifest and fetch selected files with `btm data` or Python.

The [paper training recipe](examples/paper_training/README.md) includes the model definitions, training entry point and evaluation code. Inspect all 24 configurations without downloading data. You can initialize a model using normalization parameters from an example checkpoint. Fitting and evaluation require separate, prepared simulation data.

## Development

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). From this checkout, install the library and run a focused test.

```sh
uv sync --locked --extra schedules
uv run --locked --extra schedules pytest -q tests/test_public_inference.py
```

The `schedules` extra adds Numba for household schedule generation. The development environment selects CPU PyTorch on Windows and Linux x86-64. Projects using the library can choose their own compatible PyTorch build.

## Research and citation

The models and training recipe accompany the following manuscript.

Samuel Wolk and Christoph Reinhart. *Neural network surrogates for hourly energy use and indoor temperature across the U.S. housing stock under current and future climates.* Preprint forthcoming.

## Attribution

The original code is available under the [MIT license](LICENSE). See the upstream notices for [ResStock](src/building_timeseries_modeling/resstock/UPSTREAM_LICENSE.md), [schedules](src/building_timeseries_modeling/resstock/schedules/UPSTREAM_LICENSE.md) and [equipment sizing](src/building_timeseries_modeling/resstock/sizing/UPSTREAM_LICENSE.md). The [test fixture notes](tests/fixtures/single_building_year/README.md) describe the single simulated dwelling used to check preparation and prediction.
