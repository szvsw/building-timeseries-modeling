# Coincident electricity demand

Use an aggregation suite to measure how hourly errors change when you sum the
loads of several dwellings. Each group shares one current-weather file and one
local-standard clock. Sum net electricity **at each hour** before computing peaks
or comparing load-duration curves. Future assignments vary by dwelling, so this
operation accepts only current weather.

## Score one location

Start with [recorded annual predictions](annual-inference.md) that retain the
hourly outputs of the requested models and states. Use the same audited
[reference release](datasets.md) as inference. The suite below compares two
predictors on baseline homes. Save it as `groups.yaml`. Remove a configuration
if only one set of predictions is available.

```yaml
kind: aggregation
locations: aggregation
configurations:
  - {model: FF-EH-24-L, variant: continuous}
  - {model: GRU-EH-24-L, variant: reset-101h}
series: [baseline]
sampling:
  seed: 20261108
  draws_per_location: 100
  group_sizes: [1, 2, 4, 8, 16, 32, 64, 128, 256]
analyses:
  hourly: [mae, rmse, r2, bias, wape]
  annual_peak: [absolute_error, relative_error, error_at_reference_peak]
  daily_peak: [mae, rmse, r2, bias, timing_mae]
  duration: [wasserstein_1]
  annual_energy: [absolute_error, bias]
summary:
  quantiles: [0.1, 0.5, 0.9]
```

```sh
btm evaluate score --suite groups.yaml --predictions runs \
  --references "$references" --sha256 "$reference_pin" \
  --location "$location" --output groups/site
btm evaluate reduce --inputs groups/site --output groups/combined
```

Use fresh output directories. Supply several site results to `--inputs` to
combine locations. The reducer checks site manifests, content hashes, group
membership and compatible specifications, reference and predictor identities.
It needs only the completed site outputs.

* `locations: aggregation` requires the full eligible roster of a location
  designated for aggregation in the reference release. Use
  `aggregation_sites(references)` in Python to list these locations.
* `locations: available` explicitly samples the supplied current predictions
  at a location. Use this for a smaller study and set the largest group size
  within that population. The same weather, clock and completeness checks apply.
* Both modes exclude homes with the severe-temperature quarantine and require
  complete net electricity for every selected year. Missing future runs have
  no effect. All selected models must have matching case inventories.
* `series` can include `baseline`, `upgraded` and `retrofit_change`. For
  `retrofit_change`, retain both physical states. Subtract baseline from
  upgraded values at each matched hour. The peak then measures the largest
  hourly change. A group can mix different retrofit types.

## Sampling and outputs

Each zero-based draw permutes the sorted dwelling IDs without replacement.
The first 16 bytes of SHA-256 of `seed:location:draw` seed NumPy's default
generator as a big-endian integer. At size *n*, all predictors and series use
the first *n* dwellings of the same draw. Adding sizes or further draws keeps
earlier groups intact. Draws may overlap. Their quantiles describe variation
across compositions at the selected sites.

* `membership.parquet` stores one ordered ID list per draw. `coverage.parquet`
  records the sampling frame and the fraction drawn at the largest size.
* `groups.parquet` records errors per draw, size, predictor and series.
  Signed errors use prediction minus reference. Power is in kW, with selected
  errors also reported in W per home. Annual energy is in kWh. W₁ is the
  mean absolute gap between the two independently sorted hourly sums.
  WAPE divides total absolute error by total absolute reference power.
  Zero total reference power leaves WAPE undefined. Peak percentage error
  requires a positive reference maximum. R² requires positive reference variance.
* `daily_peaks.parquet` includes both maxima and their hour ends (1–24).
  Tied maxima count for magnitude. Only two unique peaks contribute to
  timing error, the absolute difference of their clock hours. Annual error
  at the reference peak requires a unique reference maximum.
* Reduction adds `summary.parquet` with linearly interpolated quantiles over
  equally weighted draws and counts of defined values. With daily peaks
  selected it also adds `daily_scores.parquet` with pooled group-day scores.
  Pooled R² includes variation between groups and sites.

## Python

The reader loads one site's electricity profiles into memory in float32,
reading other channels in bounded batches. Sums and errors use float64.
To replay the first draw without storing extra aggregate traces, use the
same site and suite that produced its membership.

```python
from pathlib import Path
import pandas as pd

from building_timeseries_modeling.evaluation import References
from building_timeseries_modeling.scoring import PredictionCollection
from building_timeseries_modeling.scoring.aggregation import (
    AggregationSuite, read_profiles, reduce_aggregation, score_site, select_location,
)

suite = AggregationSuite.from_yaml("groups.yaml")
runs = PredictionCollection.open("runs")
refs = References.open(manifest, sha256=reference_pin, offline=True)
site_output = Path("results/site")
score_site(runs, refs, location, suite, site_output)
reduce_aggregation([site_output], Path("results/combined"))

selection = select_location(runs, refs, location, suite)
profiles = read_profiles(selection)
orders = pd.read_parquet(site_output / "membership.parquet").set_index("draw")
reference_kw, prediction_kw = profiles.reconstruct(
    orders.loc[0, "ordered_building_ids"], 16, "baseline", selection.configs[0]
)
```
