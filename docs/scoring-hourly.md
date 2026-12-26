# Score retained hourly predictions

Use this workflow for quantities that depend on the order or distribution of
hourly observations. For annual totals or ordinary hourly MAE, RMSE, R² and
bias, the smaller [summary files](scoring.md) suffice.

## Select calculations

Save this example as `hourly.yaml`. Each analysis has its own name. Reuse
an operation under different names to compare definitions in a single pass.

```yaml
kind: hourly
models: [FF-EH-24-L]
variants: [continuous]
periods: [current]
states: [baseline]
population: primary
analyses:
  peaks:
    operation: daily_peak
    targets: [net_electricity]
    quantiles: [0.1, 0.5, 0.9]
  coincident:
    operation: daily_peak
    targets: [net_electricity]
    at_reference_hour: true
  duration:
    operation: wasserstein_1
    targets: [net_electricity]
  errors:
    operation: hourly_errors
    targets: [net_electricity]
    signed: {minimum: -1, maximum: 1, bins: 400}
    absolute: {minimum: 0, maximum: 1, bins: 200}
```

* Daily peaks use complete days on the local-standard clock. Independent
  maxima can be tied for magnitude. Timing uses the absolute difference
  in hours between two unique daily maxima. With `at_reference_hour`,
  compare power at the unique reference peak and omit timing.
* W₁ measures the mean absolute distance between the two sorted series
  over matched hours within each dwelling-year. The result has the same
  units as the target. It measures agreement of load-duration curves
  independently of timing.
* Hourly error histograms retain counts in both tails. Signed errors are
  predictions minus references. Use separate ranges for different units.
* For recurrent runs, `{operation: reset_age, control_cadences: [25, 101]}`
  bins errors by hours since the recorded reset. The control cadences group
  continuous predictions on the same clocks without changing the predictions.
* Use [temperature windows](scoring-weather.md) to measure exposure and
  weather-selected demand. For [coincident group demand](scoring-aggregation.md)
  use a separate aggregation suite.

## Run one or more locations

Use [annual predictions](annual-inference.md) with hourly files retained
and the same [reference release](datasets.md) used for that run. Set the
shell variables below to your location ID, release manifest, trusted SHA-256
and populated reference cache. Omit `--offline` to allow reference acquisition.

```sh
btm evaluate list --suite hourly.yaml --analysis peaks
btm evaluate score --suite hourly.yaml --predictions runs \
  --references "$references" --sha256 "$reference_pin" --cache "$cache" \
  --offline --location "$location" --output site
btm evaluate reduce --inputs site --output results
```

Add `--dry-run` to check selection and local prediction sizes, or
`--analyses peaks duration` to run just those two calculations. Omit
`--location` to score all available locations. A single site writes directly
to the requested directory. Multiple sites each get a subdirectory.
Use a new output path each time. Weather queries are skipped unless you
request `--weather` for cached weather or `--download-weather` to allow
missing weather downloads. Annual and interruption windows remain available.

The same steps in Python use paths and a location ID supplied by the caller.

```python
from pathlib import Path
from building_timeseries_modeling.evaluation import References
from building_timeseries_modeling.scoring import PredictionCollection
from building_timeseries_modeling.scoring.hourly import HourlySuite, reduce_hourly, score_site

suite = HourlySuite.from_yaml("hourly.yaml")
runs = PredictionCollection.open(Path("runs"))
refs = References.open(references, sha256=reference_pin, cache=Path(cache), offline=True)
score_site(runs, refs, location, suite, Path("site"))
reduce_hourly([Path("site")], Path("results"))
```

## Combine results

Pass site directories or their parent to `btm evaluate reduce --inputs`.
Use disjoint locations with the same resolved suite, model identities and
references. The reducer pools the supplied locations only. Check coverage
before interpreting the result as representative of a larger population.

Site outputs include the resolved specification, a manifest with checksums
and Parquet tables keyed by analysis name. For the example above,
`peaks_scores.parquet` reports pooled daily accuracy after reduction,
`peaks_quantiles.parquet` describes the distribution of dwelling-level
statistics, and `duration.parquet` summarizes dwelling-level W₁. Histogram
counts are combined before normalization. Where both periods are present,
`period_balance: current_future` gives current and future equal total weight.
Choose `observed` to keep the observed proportions.

Keep the site tables to [screen indoor exposure](scoring-exposure.md).
Changing a violation criterion can reuse the same exposure measurements.
Changing the underlying temperature base or window requires measurements
at that base or window.
