# Full-year replay of recorded dwellings

Use `btm evaluate infer` to predict the selected conditions of a recorded
dwelling, compare them with available EnergyPlus years and optionally save
hourly output. For new building inventories, see [Hourly inference](hourly-inference.md).

## First run on CPU

From a checkout with Python 3.13 and uv, run

```sh
uv run --locked python examples/annual_cpu.py
```

The example uses an existing single-year test fixture. After installation it
needs no network, training data or weights. With the learned correction set to
zero, it checks the prescribed electricity and fuels at every hour. The first
and last net electric powers are 0.146521 and 0.149962 kW (tolerance 0.00001 kW).
Total electricity is 3,535.110 kWh (tolerance 0.003 kWh). Use
`--checkpoint path/to/predictor.pt` for a trained prediction on that fixture.
The prescribed-only expected values apply to the default example.

## Replaying recorded cases

The following examples use an installed package and the manifests supplied
with a dataset and a checkpoint collection. From a checkout, prefix commands
with `uv run --locked`. Use a PyTorch build for the intended hardware. The
recorded workflow requires access to those two resources. Neither is bundled
in the wheel. See [Research datasets](datasets.md) for the cache and release
verification conventions. Keep trusted SHA-256 pins separately from downloads.

With access to the `hourly-models-v1` S3 release, use
`--checkpoints hourly-models-v1` in place of both checkpoint arguments
below, or pass `checkpoints="hourly-models-v1"` to `infer`. The package
pins the manifest, fetches just the selected predictors and records the
pin in the output manifest. A conflicting explicit checksum fails.

```sh
btm train list
btm evaluate infer --release "$references" --sha256 "$reference_pin" \
  --checkpoints "$models" --checkpoint-sha256 "$model_pin" \
  --location "$location" --models FF-EH-24-L GRU-EH-24-L \
  --periods mid late --states upgraded --save-hourly all \
  --device cpu --output runs/upgrade
```

- Use the historical `construction_amy_id` or `--location all`. Each future
  case still uses its assigned operating weather.
- Use `--models all` for the 24 matrix cells, or list their stable IDs or
  short names. Aliases for the same cell load once. For example,
  `FF-EH-24-L` and `h24-ff-encoders-heads` identify the same cell.
- Periods default to `current mid late` and states to `baseline upgraded`.
  Either selector accepts `all` alone. Restrict further with `--buildings` or
  `--cases`. Filters intersect. Requesting a missing ID fails the selection.
- By default, each model produces summaries. To retain only two models'
  hourly files, add `--save-hourly FF-EH-24-L GRU-EH-24-L`.
  For prediction without acquiring numerical reference partitions use
  `--no-summaries --save-hourly all`. This still uses release metadata.
- `--checkpoints` accepts a trusted local predictor file for one model or
  a directory containing `<stable-model-id>.pt` files. Omit the checkpoint
  manifest pin in those two modes. A pinned collection is a local, HTTPS or
  S3 manifest with `schema_version` 1 and a `files` list. Each entry has
  `path`, `size` in bytes and `sha256`. For example, the FF model above
  uses `h24-ff-encoders-heads.pt`. Only selected files are fetched. Use the
  `s3` extra for authenticated S3 releases. Use portable predictor exports,
  leaving optimizer and training state in the training archive.

### Python

```python
from pathlib import Path

from building_timeseries_modeling.evaluation import References
from building_timeseries_modeling.inference.annual import infer
from building_timeseries_modeling.inference.annual_results import AnnualRun

refs = References.open(references, sha256=reference_pin, cache=Path("cache"))
location = refs.cases.iloc[0].construction_amy_id
building = int(refs.cases.iloc[0].building_id)
run = infer(
    refs,
    location=location,
    buildings=[building],
    models=["FF-EH-24-L", "GRU-EH-24-L"],
    checkpoints=models,
    checkpoint_sha256=model_pin,
    save_hourly=["FF-EH-24-L"],
    output=Path("runs/panel"),
)

# In a later session, only the run directory is necessary.
run = AnnualRun(Path("runs/panel"))
case_id = run.cases.index[0]
values = run.read("FF-EH-24-L", case_id)  # float32 [8760, 7]
rows = run.summaries("GRU-EH-24-L", location=location)
annual = rows.loc[(rows.kind == "annual") & (rows.n_valid > 0)].copy()
annual["mae"] = annual.absolute_error_sum / annual.n_valid
```

## Acquisition, batching and clocks

The workstation and worker use the same progressive acquisition path. On a
cache miss the loader reads the necessary columns of the public ResStock
metadata, extracts the 12 recorded activity channels from the published state
file, and resolves the assigned AMY CSV or projected EPW archive member.
Metadata access can read a national column projection for each new upgrade
even for a single dwelling. Cache entries bind the source identity,
preparation version and prepared content digest. Reuse `--cache` across
queries. Use `--offline` to require a complete valid cache. Cloud workers
can use temporary local disk for the job. The first fetch needs access to
the original sources.

The runner groups by location, prefetches a batch and prepares the same
inputs once for all compatible checkpoints. `--batch-size` counts dwellings
(default two), each with up to six selected years. `--workers` controls
input threads (default four). Training partitions are unnecessary.

- Activities use 35,040 interval ends. Shift the published fixed-EST series
  to each dwelling's local standard clock once. Construction AMY determines
  weather-dependent building controls. Only the operating weather changes
  across horizons. Future EnergyPlus references are already local.
- January 1 supplies the preceding day's forcing at the year boundary.
  A model receives its own 1-, 8- or 24-hour history. The first output covers
  midnight to 01:00 on January 1. The last ends at midnight after December 31.
  The replay calendar has 8,760 hours and no daylight-saving clock changes.
- GRUs initialize separately for every case and carry hidden state across
  compute chunks (`--chunk-hours`, default 168). A separate GRU-only run
  with `--reset-every-hours 101` starts cold at hours 1, 102, 203 and so on,
  keeping the full forcing history each time. Use a separate output path
  for each cadence.

## Reading results

Choose a fresh output directory. A completed run has a `manifest.json` with
reference and model identities, transform and source hashes, runtime settings,
timings and checksums. An interrupted directory lacks a completion manifest.
`AnnualRun` verifies each file on first use against the trusted local manifest.
Keep the directory immutable.

- `cases.parquet` covers all requested predictions. Its `status` describes
  the reference. A missing simulation can still have a valid saved prediction.
- `<model>/hourly/<location>/<period>/<state>.parquet` holds one row group
  per dwelling-year for retained models. The columns after case ID and hour
  end follow `HourlyTargets.names` in order. Net electricity, delivered heating,
  delivered cooling, natural gas, propane and fuel oil are hourly mean kW.
  Indoor temperature (fourth channel) is °C. Summing mean kW over one-hour
  intervals gives kWh. Outputs are raw, without clipping or quality exclusions.
- `<model>/summaries/<location>.parquet` contains one row per target for
  each available year or contrast. Pass `columns=[...]` to `run.summaries`
  to read selected fields. Quality filtering, weighting and scientific
  scoring decisions belong downstream.

A contrast is the hourly series at `case_id` minus the series at
`from_case_id`. A full dwelling produces six annual series and nine contrasts
per target. A subset produces only the contrasts with both endpoints present.

| Kind | Destination minus origin | Count |
| --- | --- | ---: |
| retrofit | Upgraded minus baseline with identical operating weather in each period | 3 |
| climate | Mid or late minus current with state held fixed | 4 |
| combined | Mid or late upgraded minus current baseline | 2 |

Cross-period contrasts align local calendar hours in different weather
realizations. Each contrast uses the intersection of the two validity masks.
The default uses the audited EnergyPlus view and flags `uses_inferred_zero`.
`n_valid` is the matched hour count. Empty support has missing statistics.
For a second pass, `inference.statistics.summarize_years` takes case metadata
indexed by ID and aligned arrays of shape `[cases, 8760, 7]` for reference,
prediction and validity, plus an optional `inferred_zero` mask.

The stored statistics include sums, centered sums of squares and cross-products,
absolute reference sum, absolute and squared error sums, maximum absolute error,
minima and maxima with their first hour and the other series at that hour.
Reference and prediction percentiles are P1, P5 through P95 in steps of five,
and P99. Absolute error percentiles are P50, P75, P90, P95 and P99. Quantiles
use linear interpolation. Use the centered moments with between-group mean
corrections for pooled variance. Hourly event windows, coincident peaks and
arbitrary thresholds require retained traces.
