# Screening indoor heat exposure

Start from one or more local hourly scoring folders with the same
[temperature windows](scoring-weather.md), model checkpoints and reference
view. Each folder must cover a distinct location. The reducer verifies the
saved outputs, joins case records across locations and then ranks homes
within each period and physical state. It reads no hourly predictions or
weather files. This lets you change exposure criteria repeatedly after the
hourly pass.

## Choose exposure criteria

For example, the following `screening.yaml` compares the first 72 hours
after cooling stops with a separate, year-long analysis of homes that have
no cooling equipment.

```yaml
kind: exposure
source: temperature
configurations:
  - {model: FF-EH-24-L, variant: continuous}
  - {model: GRU-EH-24-L, variant: reset-101h}
recall_targets: [0.90, 0.95, 0.99]
best_at_recall: true
analyses:
  first_72h:
    thresholds_c: [30, 35]
    rules:
      longest_run_hours: {grid: [1, 72, 1], curves: [8, 12]}
      hours_above: {violations: [0, 12, 24]}
      degree_hours: {violations: [0, 25, 100]}
  annual:
    population: absent
    thresholds_c: [35]
    rules:
      degree_hours: {grid: [0, 5000, 25], curves: [1000]}
```

* `source` is the name of the hourly `temperature_windows` analysis.
  The example assumes that it recorded both temperature bases with
  `onset_hours: [72]`, `include_cooling_outage: true` and `longest_run: true`.
  Use the model short names and variants recorded there.
* `first_<N>h` uses the first N elapsed hours. `active_outage` uses the whole
  scheduled interruption subject to `minimum_outage_hours`. Both require
  working equipment with positive reference cooling in the preceding
  `prior_cooling_hours` and zero reference cooling throughout the interruption.
  Both settings default to 24 hours in the hourly suite. Screening reuses
  the recorded eligibility for each window. Changing either setting requires
  scoring those hourly windows again.
* For `annual` and named hot-weather queries, choose the cooling population
  explicitly. Options are `absent`, `equipped`, `disabled_all_year`
  and `all`. A year-round disabled system has installed equipment and is
  separate from `equipped`. Interruption windows apply their own eligibility
  rules and omit `population`.
* Temperature must be strictly above the specified base. Total hours and
  degree-hours use **more than** the chosen violation level. Consecutive
  duration uses **at least** the chosen hours. A grid specifies first level,
  inclusive upper bound and step. Select `curves` from the evaluated levels.
  A gap between selected hours breaks a run.
* Set `best_at_recall: true` to compare the highest precision and F1 attainable
  at each recall floor on the requested curves. The default is `false`.
  The fewest-flags calculation in `recall` is available either way.

## Run locally

```sh
btm evaluate list --suite screening.yaml
btm evaluate reduce --inputs site-a site-b --suite screening.yaml --output screening
```

The equivalent Python call returns the output manifest.

```python
from pathlib import Path
from building_timeseries_modeling.scoring.exposure import ExposureSuite, reduce_exposure

suite = ExposureSuite.from_yaml("screening.yaml")
report = reduce_exposure([Path("site-a"), Path("site-b")], Path("screening"), suite)
```

Use a fresh output folder for each run. The manifest records the library
version, input identities, screening specification, row counts and checksums.

## Interpret the tables

Every complete case counts once within a condition, including zero exposure.
The following Parquet tables use one window at a time.

| Table | Interpretation |
| --- | --- |
| `pools` | Eligible cases, distinct dwellings and locations, per condition and combined. |
| `coverage` | Eligibility status and reasons within the selected population, counted once across models. |
| `reconstruction` | MAE, RMSE, R² and signed bias for each requested quantity, with maximum temperature reported once per window. |
| `matched` | Decision equal to violation, confusion matrix, prevalence, precision, recall and F1. Average precision and ROC AUC vary the decision while holding the reference labels fixed. |
| `curves` | All distinct decision points for each requested violation criterion. |
| `recall` | Fewest flags reaching each requested recall level. |
| `best_at_recall` | Optional. Best precision and best F1 at or above the recall level, for requested curves only. |

Average precision weights precision by increments in recall. Positive share is
the no-skill precision reference. ROC AUC gives half credit to tied scores
and has a chance reference of 0.5. Both ranking scores are undefined if only
one class occurs. Check class counts before interpreting rare criteria.
The reported decisions describe this sample. Use independent data before
adopting a decision rule elsewhere.

For individual pairs of vectors or other thresholds, use the
[screening functions](scoring.md#heat-exposure-and-screening).
