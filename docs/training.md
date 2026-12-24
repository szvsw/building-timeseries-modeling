# Training the hourly surrogates

The models predict seven hourly quantities for each dwelling. Six are mean
powers in kW (net electricity, delivered heating and cooling, natural gas,
propane and fuel oil). The seventh is mean indoor temperature in °C.

## Run one model

Use Python 3.13 and the installed `btm` command. From a source checkout,
prefix it with `uv run --locked`. The commands below use a revised training
manifest and its SHA-256 digest from a trusted source. This release currently
requires access to the prepared files. See [dataset access](datasets.md)
for cache locations and the optional S3 extra.

```sh
btm train list
btm data inspect "$manifest" --sha256 "$pin" --smoke
btm train fit --model FF-EH-24-L --release "$manifest" --sha256 "$pin" --dry-run
btm train fit --model FF-EH-24-L --release "$manifest" --sha256 "$pin" --smoke --output runs/ff24-smoke
```

Listing works offline. Pass either the model ID (`h24-ff-encoders-heads`)
or its [short name](#comparing-architectures) (`FF-EH-24-L`) to `--model`.
The dry run needs only the normalization file after
opening the manifest. The smoke run starts a fresh model on CPU by default.
It selects two small fitting PUMAs, one current and one future, using the
split alone. It reads up to 16 baseline dwellings per PUMA, performs two
updates of four sequences each and evaluates 32 development windows.
Smoke metrics serve as a pipeline check.

Use a fresh output directory for each fit. For a complete 300-epoch run,
install a CUDA-enabled build of PyTorch on a suitable GPU host. The checkout's
development environment uses CPU PyTorch on Windows and Linux x86-64.

```sh
btm data inspect "$manifest" --sha256 "$pin" --training
btm train fit --model h24-ff-encoders-heads --release "$manifest" --sha256 "$pin" --full --device cuda --output runs/ff24
```

The downloader verifies all selected files before fitting. Set `--cache DIR`
to retain files across invocations or add `--offline` to require a populated
cache. Alternatively, replace `--release ... --sha256 ...` with
`--data-root DIR` for a trusted, prepared tree. This bypasses manifest
verification and records no manifest digest. The split, normalization and
development panel must still agree.

The same procedure works in Python. Run one fit per process because it sets
thread counts, precision and the training seed.

```python
from pathlib import Path
from building_timeseries_modeling.releases import open_release
from building_timeseries_modeling.training.recipe import MATRICES, train

release = open_release(manifest, sha256=pin)
root = release.training(smoke=True).fetch()
status = train(
    MATRICES["full"][9],
    data_root=root,
    device="cpu",
    smoke=True,
    output=Path("runs/another-smoke"),
    manifest_sha256=release.sha256,
)
print(status["terminal_sha256"])
```

## Change the training schedule

The full data release supports different schedules. The downloader and
trainer use the same assignment function and read the same TOML file.
For example, save the following as `long.toml` to train for 600 epochs
with a 25-epoch refresh interval.

```toml
epochs = 600
refresh_every_epochs = 25
seed = 20261103
```

```sh
btm data inspect "$manifest" --sha256 "$pin" --config long.toml
btm data fetch "$manifest" --sha256 "$pin" --config long.toml
btm train fit --model h24-ff-encoders-heads --release "$manifest" --sha256 "$pin" --config long.toml --offline --device cuda --output runs/ff24-long
```

The first two commands are optional. Omit `--offline` to let the fit fetch
missing files. Each run starts with fresh weights. A longer fit reuses
verified inputs, independently of model checkpoints.

`epochs` sets the cosine schedule length. An optional `stop_after` runs
only the initial part of that schedule, including a final development
assessment and checkpoint. For a short pilot, the following file uses
epochs 1 through 21 of the default 300-epoch schedule. The resident data
refresh at epochs 1, 11 and 21.

```toml
refresh_every_epochs = 10
stop_after = 21
```

The defaults are 300 epochs, a 25-epoch refresh interval and seed 20261103.
The seed controls initialization, assignments and sampling. The fitted
transforms, fitting membership and development panel remain fixed. A change
to the holdout or normalization population requires new preparation.

```python
from building_timeseries_modeling.training.recipe import TrainingSchedule

schedule = TrainingSchedule.load(Path("long.toml"))
selection = release.training(schedule=schedule)
print(schedule.rotations, selection.size)
root = selection.fetch()
status = train(
    MATRICES["full"][9],
    root,
    output=Path("runs/ff24-long-python"),
    device="cuda",
    schedule=schedule,
    manifest_sha256=release.sha256,
)
```

## Comparing architectures

Each short name identifies four choices in the
[model matrix](../src/building_timeseries_modeling/training/matrix.py).
For example, `GRU-JH-08-S` uses recurrence, a joint head, eight hours of
weather and schedules, and the smaller parameter budget.

| Field | Codes |
| --- | --- |
| Temporal architecture | `FF` feedforward or `GRU` recurrent |
| Inputs and outputs | `JH` joint linear head without separate encoders or `EH` separate input encoders and specialized target heads |
| Forcing history | `01`, `08` or `24` hours including the predicted hour |
| Size | `L` large (full) or `S` small (quarter) |

The **cell index** identifies the same combination in both sizes.

| Forcing history | Feedforward | Feedforward with encoders and heads | GRU | GRU with encoders and heads |
| --- | ---: | ---: | ---: | ---: |
| 1 hour | 0 | 1 | 2 | 3 |
| 8 hours | 4 | 5 | 6 | 7 |
| 24 hours | 8 | 9 | 10 | 11 |

The encoders process static dwelling features and time-varying inputs
separately. Each output head specializes in one target. The recurrent models use
a gated recurrent unit (GRU) with 128 hidden units. Its state carries across
hours within each sequence and resets at the start of the next one. Neither
observed nor predicted physical outputs feed back into the GRU.

Both sizes keep the same depth, GRU state size and time resolution. The
first backbone layer's width varies to match a target of 4,455,094 trainable
parameters for large models and one quarter of that for small ones. Each
additional unit adds one weight per input, one per unit in the next layer,
one bias and two layer normalization parameters. Solve for the width at the
target count, round to the nearest multiple of 32 (large) or 8 (small) and
apply a minimum of 128. This reproduces all 24 fixed widths. Training uses
the recorded widths and verifies each model's exact trainable count.

## Prepared inputs

The [training recipe](../src/building_timeseries_modeling/training/recipe.py)
uses the complete current and future compaction catalog. It selects
only files needed for the requested rotations and shared inputs. All
24 architectures share the same selection for the same schedule.
Each downloaded tree uses the same relative paths.

| Relative path | Contents |
| --- | --- |
| `controls/transforms.pt` | Feature layout, target definitions and normalization fitted on the training population |
| `controls/split/`, `controls/inventory/` | Building assignments and inventory for sampling |
| `current/`, `future/` | Compacted simulation windows for current and future weather |
| `metadata/`, `weather/` | Dwelling attributes, option labels, geography and weather data |
| `panels/split/`, `panels/development/` | Evaluation assignments and fixed development windows |

The revised split excludes all 60 historical evaluation stations from fitting
and normalization, including two stations with multiple local time alignments.
The 427,854 fitting dwellings retain all 2,114 fitting PUMAs. The station
crosswalk is in `controls/split/station-crosswalk.parquet`. The underlying
files can contain other roles. Training filters to `role == "train"` before
admitting observations. The 20,000 development dwellings include held
stations and remain diagnostic only.

The bundled transforms use a separate fixed sample of 262,144 fitting
anchors from the first rotation, with 17 quarter-hour history points.
`controls/normalization.json` records the preparation settings and counts.
Every architecture starts from the same fitted transforms.

## Fitting

Each run starts with new network weights. The [sampling policy](../src/building_timeseries_modeling/training/selection.py)
assigns equal probability to current and future weather and, within each,
to baseline and upgraded cases. By default the training set held in memory refreshes
every 25 epochs. Each epoch draws a total of four sequences per admitted
observation on average.

The revised recipe generates
window offsets, permutations and sequence starts on the CPU once per epoch.
Feature gathering, forward passes and optimization run on the selected
device. Repeated fits should have comparable behavior. Floating-point
arithmetic and accelerator kernels can still change weights and predictions.

A [training sequence](../src/building_timeseries_modeling/training/autoregressive.py)
contains 24 consecutive hourly targets drawn from a 48-hour simulation window.
Each target hour aggregates four quarter-hour intervals. All cells choose
sequences eligible for the longest history before cropping the input for
each prediction. Histories of 1, 8 and 24 hours use 5, 33 and 97 quarter-hour
values respectively, including both endpoints.

The loss averages the standardized mean squared error over targets with
valid labels. Missing values are masked independently for each hour and
target. The paper recipe uses batches of up to 2,048 sequences and AdamW
with a cosine learning rate schedule from `1e-3` to `1e-6` over 300 epochs.

## Assessment

The recipe evaluates the fixed development panel every five epochs and
saves checkpoints every 25 epochs. Both also happen on the final executed
epoch. The predictor uses that epoch's weights regardless of development
scores. The paper schedule ends at epoch 300.

[Development monitoring](../src/building_timeseries_modeling/training/seasonal.py) scores the second day
of each fixed 48-hour window. It applies the panel's climate and case
weights separately to each target, then averages the seven standardized
mean squared errors. The report also breaks down results by hour.
The revised run ends after fitting. Scientific testing uses the separate
full-year references. For the original seasonal test and GRU restart
comparison, use the [v1 scripts](../examples/paper_training/README.md).

Check `status.json` for completion and the terminal file digests. Its
`cell` and `short_name` fields identify the architecture. The same pair
appears in `recipe.json` under `cell.name` and `cell.short_name`.
`predictor.pt` contains the fitted predictor. The numbered checkpoints
also retain training state. `recipe.json` records the data bindings, model,
sampling, software and device settings. `history.jsonl` holds optimizer
counts and development diagnostics. Assignment and observation tables,
exposure summaries and sequence budgets distinguish available observations
from sampled examples. Keep these records with the predictor.
