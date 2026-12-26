# Score saved annual predictions

Use the directory produced by [full-year replay](annual-inference.md).
Scoring reads local case indexes and numerical summaries. It requires no
checkpoints, hourly prediction files, network connection or GPU. Run inference
with summaries enabled. A directory containing a single completed run works,
as does a collection of runs one or two directories below the supplied root,
such as `runs/<location>/<variant>/manifest.json`.

```sh
btm evaluate inspect --predictions runs
btm evaluate list --analysis hourly-accuracy
btm evaluate score --predictions runs --dry-run
btm evaluate score --predictions runs --output results/overview --csv
```

The built-in overview scores hourly accuracy separately for each period and
state. Use a fresh output directory each time. The dry run checks the case
indexes and the presence and size of selected summary files. Scoring verifies
their SHA-256 digests against trusted local run manifests.

## Choose the questions

Save this example as `suite.yaml`. The defaults apply to each analysis
unless that analysis sets its own value. Each name describes one grouping.
An empty `group_by` pools the selection. Omitted targets select all seven.

```yaml
name: example
version: 1
defaults:
  population: primary
  metrics: [mae, rmse, r2, bias]
  period_balance: current_future
  weighting: [equal_hour, equal_climate_zone]
analyses:
  overall:
    series: condition
    quantity: hourly
    standardized_mse: true
  by-zone:
    series: condition
    quantity: hourly
    weighting: [equal_hour]
    group_by: [climate_zone, period]
  retrofit-peaks:
    description: Change in independently timed annual peaks following the retrofit.
    series: retrofit
    quantity: peak_change
    weighting: [equal_dwelling]
    group_by: [period]
```

```sh
btm evaluate list --suite suite.yaml
btm evaluate list --suite suite.yaml --analysis retrofit-peaks
btm evaluate score --predictions runs --suite suite.yaml --analyses overall by-zone \
  --models GRU-EH-24-L --variants reset-25h reset-101h \
  --targets net_electricity indoor_temperature --output results/gru
```

Use model IDs or short names. A selection without `--variants` reports every
available cadence of each requested model separately. Filters intersect the
suite. Periods are `current`, `mid` and `late`. States are `baseline` and
`upgraded`. For a contrast, `periods` and `states` select the destination.
The origin still participates in the subtraction. If the input only contains
individual states, missing pairs cannot be reconstructed from separate runs.
Keep a dwelling's selected conditions together when running inference.

```python
from building_timeseries_modeling.scoring import PredictionCollection, ScoringSuite, score

runs = PredictionCollection.open("runs")
suite = ScoringSuite.from_yaml("suite.yaml")
result = score(runs, suite=suite, analyses=["overall"], targets=["net_electricity"])
print(result.scores[["short_name", "variant", "weighting", "mae", "unit"]])
result.write("results/electricity")
```

For notebook analyses, `score(runs, analyses=[analysis])` also accepts named
`Analysis` objects using the same fields. The YAML loader validates known
operations, rejects duplicate keys and never executes code from a suite.

## What the observations measure

| Series | Definition, destination minus origin for contrasts |
| --- | --- |
| `condition` | One physical state in one period |
| `retrofit` | Upgraded minus baseline under identical operating weather |
| `climate` | Mid or late minus current for the same physical state |
| `combined` | Mid or late upgraded minus current baseline |

Differences use matching local hour ends across both endpoints. The replay
writer verifies the physical states, assignments and weather before forming
these summaries. Cross-climate comparisons align calendar positions. Weather
events can occur at different times in the two years.

| Quantity | Observation |
| --- | --- |
| `hourly` | Each valid hour of the series in kW or °C |
| `annual` | Sum of hourly power in kWh or mean temperature in °C |
| `maximum`, `minimum` | Extremum of that series in kW or °C |
| `peak_change` | For paired series, destination maximum minus origin maximum in kW or °C |

For example, if the two reference peaks are 8 and 6 kW at different times,
the reference retrofit peak change is −2 kW. Compute the predicted peak change
independently. The maximum of the hourly retrofit series answers another
question. All scalar quantities require all 8,760 matched hours. Hourly
metrics use common valid hours. Inferred thermal zeros follow the reference
view saved during inference.

## Population and grouping

* `primary` excludes every condition of a dwelling flagged `severe_home`.
  Each analysis requires only its own available references and endpoints.
* `complete_panel` additionally requires all six reference cases in the
  prediction selection before applying analysis filters. Use a full replay
  when selecting this population.
* `all_available` includes the flagged dwellings for diagnostic comparisons.

Eligible grouping dimensions are `period`, `state_kind`, `climate_zone`,
`retrofit_family`, `product`, `construction_amy_id`, `upgrade`, `gcm` and
`pathway`. These refer to the destination case. For example, a current
condition has product AMY2018. Use `grouping` and `analysis` to select rows
explicitly. A missing grouping value may describe an inapplicable attribute
of a particular case.

## Weighting and metrics

Weights are normalized within each model, variant, target and reported group.

1. With `current_future` (default), allocate half of the total weight to current
   conditions and half to mid and late conditions together when both are
   represented. A group containing just one of those two populations receives
   its full weight. Mid and late share the future weight according to support.
   Use `observed` to pool without period balancing.
2. Within each part, `equal_hour` weights all matched hours equally.
   For scalar quantities `equal_dwelling` shares mass equally among dwellings
   and divides each dwelling's mass among its eligible scalar observations.
3. `equal_climate_zone` gives each represented zone the same mass within each
   part. Within each zone, apply the hourly or dwelling rule above. The
   climate-zone selection describes the evaluation sample, not stock weights.

For error prediction minus reference, `mae` and `bias` are the weighted means
of absolute and signed errors. Positive bias indicates overprediction.
`rmse` is the square root of the weighted mean squared error. `r2` is one
minus weighted squared error divided by weighted reference variation about
the pooled weighted mean. The calculation retains variation within and
between series. A constant reference makes R² undefined. Empty support
produces null metrics and zero counts.

### Comparing models across all seven targets

Set `standardized_mse: true` on an hourly condition analysis with all
seven targets and `rmse` selected. For each configuration, group and
weighting, the scorer computes

\[
\mathrm{SMSE} = \frac{1}{7}\sum_{j=1}^7
\left(\frac{\mathrm{RMSE}_j}{\sigma_{j,\mathrm{fit}}}\right)^2.
\]

Each RMSE uses the same valid hours and weights as its row in
`scores.parquet`. The denominator is the target's standard deviation
from the fitting sample. Every selected model and location must supply
the same seven finite, positive scales in its prediction manifest. The
result is dimensionless, with zero indicating perfect predictions. A
constant reference still has a defined contribution.

Read `result.composites` in Python or `composites.parquet` on disk.
`n_targets` counts defined target RMSEs. The `smse` column is null if
any target has no valid observations. A filter that selects fewer than
seven targets disables the composite and leaves per-target scoring active.
For example, the following command uses the pooled analysis above.

```sh
btm evaluate score --predictions runs --suite suite.yaml --analyses overall \
  --output results/overall --csv
```

## How much does accuracy vary between dwellings?

For an hourly analysis, add `distribution` to compute each metric within
each eligible dwelling-year or paired change. For example, save this as
`distributions.yaml` to compare the median dwelling's electricity R² with
the R² pooled across all hours.

```yaml
analyses:
  electricity:
    series: condition
    quantity: hourly
    group_by: [period, state_kind]
    targets: [net_electricity]
    metrics: [mae, r2]
    weighting: [equal_hour, equal_climate_zone]
    distribution:
      observation: dwelling_year
      quantiles: [0.05, 0.5, 0.95]
      histogram:
        mae: {minimum: 0, maximum: 1, bins: 50}
        r2: {minimum: 0, maximum: 1, bins: 100}
```

```sh
btm evaluate list --suite distributions.yaml --analysis electricity
btm evaluate score --predictions runs --suite distributions.yaml --periods current \
  --states baseline --output results/electricity-distributions --csv
```

Each individual score uses the matched hours in that series. For a paired
analysis this means comparing the predicted and reference **hourly changes**
first. The result measures variation in accuracy between series. A histogram
of individual hourly errors would require the original hourly predictions.

The pooled score still uses the requested weighting. For distributions,
`equal_hour` becomes `equal_dwelling`. Within each period pool, divide each
dwelling's weight among its defined scores. With `equal_climate_zone`, apply
the same rule within each represented zone and give each zone equal mass.
Period balancing works as above. Recompute weights separately for each
metric. A constant reference makes only that series' R² undefined, even if
the prediction is perfect. Retain negative R² values without clipping.

* `quantiles.parquet` reports the smallest observed value whose cumulative
  weight reaches each requested probability. Zero and one select the extrema.
  For two equally weighted values the median is the lower value. Omit
  `quantiles` for the default eleven levels or set `quantiles: []` for
  histograms alone.
* `histograms.parquet` reports unweighted series counts and normalized
  probability mass. Regular bins include their left edge and exclude their
  right edge except that the last bin includes the maximum. Explicit
  underflow and overflow bins retain both tails. Omit `histogram` for
  quantiles alone. A single bin specification applies to all metrics, or
  supply one for each metric of interest as above.
* Both tables identify the metric, its unit, the grouping and the weighting.
  Check `n_defined` and `n_undefined` against `n_series`, and inspect
  `n_defined_dwellings`, `n_defined_zones` and `current_weight` for support.
  With no defined values, counts are zero and mass and quantile values are
  null.
* Add `--save-observations` to write `observations.parquet` with one
  unweighted row per eligible analysis, configuration, target and series.
  It includes case IDs for the destination and any origin, the destination's
  grouping fields, matched hours, inferred-zero status and individual metrics.
  Use a narrow selection to limit temporary and output disk use.
  In Python, `score(..., save_observations=True)`
  returns an open temporary Parquet stream in `result.observations`.
  Close it after reading or calling `result.write(...)`.

## Outputs

* `scores.parquet` has one row per analysis, model, variant, target, weighting
  and group with four metric columns. Unrequested metrics are null. Power and
  temperature errors use the recorded unit, R² is dimensionless. The column
  `current_weight` records the actual normalized share for current conditions.
* `coverage.parquet` records support once across weightings. `n_predictions`
  counts requested predicted series or contrasts. Subtract `n_unavailable`,
  `n_quarantined`, `n_incomplete_panel` and `n_invalid_target` in that order
  to obtain `n_series`. `n_inferred_zero` is a subset of scored series.
  `n_observations` counts matched hours or eligible scalar values. Coverage
  refers to the supplied prediction inventory. Check it before comparing
  independently generated selections.
* `specification.yaml` expands defaults and analysis filters. `manifest.json`
  records selected configurations, checkpoint hashes, prediction manifest
  hashes, the reference identity, package version and output checksums.
  With standardized MSE it also records the fitting scale for each target.
* `--csv` also writes combined tables and a `csv/` directory containing
  score, coverage and any requested composite or distribution tables for each named
  analysis. Individual observations are always Parquet only.

Scoring combines location summaries for one configuration at a time. To
compute quantities requiring chronological samples, select a configuration
with retained hourly files via `PredictionCollection.runs_for` and use
`AnnualRun.read` with matching [references](datasets.md). Examples include
daily peaks, time since a recurrent reset and temperature exceedances. Those
require explicit definitions of windows, thresholds or grouping and are
outside the standard summary suite.

## Heat exposure and screening

The Python functions in `scoring.heat` operate on hourly temperatures in °C.
They accept a complete chronological trace and optional zero-based hour
indices. Gaps in selected hours break a run, even if every selected hour is
above the threshold. A temperature exactly at the threshold also breaks it.

```python
from building_timeseries_modeling.scoring.heat import exposure

event = exposure([31, 32, 30, 31, 33, 34], threshold_c=30)
assert event.hours_above == 5
assert event.longest_run_hours == 3
assert event.degree_hours == 11
```

For a scheduled cooling interruption, use the same indices for simulated and
predicted temperatures. `cooling_interruption(availability, period, dst)`
maps the inclusive date range of installed equipment (e.g. `"equipped"`,
`"Jul 1 - Jul 3"`, `True`) to standard hours in the recorded 2018 replay.
The replay clock shifts calendar days 70 through 308 inclusive. To select
the first 72 elapsed hours use
`window = interruption_onset(indices, reference_cooling, duration=72)`.
Supply the full year of simulated delivered cooling, marking unknowns with
NaN. This requires positive cooling in the preceding day and zero delivery
throughout the interruption. Check `window.eligible` before passing
`hours=window.hours` to `exposure`. Keep `window.reason` for exclusions.
The prior day and requested onset must fit in the same year. Longest runs
never connect the end of a recorded year to its start.

Use `scoring.screening` with one matched pair of derived quantities per
observation. Retain zero exposures and include only complete observations.
This example uses the longest run above a common temperature in each home.

```python
from building_timeseries_modeling.scoring.screening import (
    operating_point, reconstruction, screening,
)

actual = [0, 3, 8, 9, 12, 15]
predicted = [0, 4, 7, 10, 13, 12]
scores = reconstruction(actual, predicted)
point = operating_point(actual, predicted, violation=8, decision=7, comparator="ge")
matched, high_recall, curves = screening(
    actual, predicted, violations=[4, 8, 12], comparator="ge",
    recall_targets=[0.90, 0.95, 0.99], curve_violations=[8, 12],
)
```

* `reconstruction` gives equally weighted MAE, RMSE, signed bias and R²
  across observations. Constant references give undefined R².
* `"ge"` means **at least** for both reference and decision cutoffs.
  The default `"gt"` means **strictly more than**. These compare exposure
  quantities after applying the strict temperature comparison.
* `matched` uses the same reference and decision cutoff at each row and
  reports prevalence, confusion counts, precision, recall, F1, flagged
  fraction and average precision. Average precision uses all decision
  points with the reference labels held fixed, adding ties together and
  summing precision times the increase in recall. It is undefined when
  only one class is present. Rates with zero denominators are undefined.
* `high_recall` gives the smallest attainable flagged set meeting each
  requested recall. With no positives this decision is undefined.
  `curves` returns all distinct operating points for the requested fixed
  criteria. A decision of negative infinity flags all observations and
  positive infinity flags none. Use independent data to evaluate any
  decision rule selected from these results.

These functions measure agreement with the reference series. Exposure
definitions, cohorts and the interpretation of thresholds belong to the study.
