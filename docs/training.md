# Training the hourly surrogates

The models predict seven hourly quantities for each dwelling. Six are mean
powers in kW (net electricity, delivered heating and cooling, natural gas,
propane and fuel oil). The seventh is mean indoor temperature in °C.

The [paper training example](../examples/paper_training/README.md) shows
how to inspect the architectures and build a fresh model. Training and scoring
use prepared simulation records that are separate from the inference examples.
The scripts start from those records and omit simulation and data preparation.

## Comparing architectures

Each row in [the model matrix](../examples/paper_training/matrix.py) specifies
three choices. The **cell index** identifies the same combination in both sizes.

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

The first hidden layer's width varies across cells to keep parameter counts
similar within a size. The full models have about 4.46 million parameters.
The quarter-size models have about 1.11 million. Both sizes keep the same
network depth, GRU state size and time resolution.

## Prepared inputs

[The training script](../examples/paper_training/train.py) reads paths
relative to a local data root. These files must describe the same feature
layout, building assignments and simulation records.

| Relative path | Contents |
| --- | --- |
| `controls/transforms.pt` | Feature layout, target definitions and normalization fitted on the training population |
| `controls/split/`, `controls/inventory/` | Building assignments and inventory for sampling |
| `current/`, `future/` | Compacted simulation windows for current and future weather |
| `metadata/`, `weather/` | Dwelling attributes, option labels, geography and weather data |
| `panels/split/`, `panels/development/` | Evaluation assignments and fixed development windows |
| `panels/test/` | Held-out windows for final assessment |

## Fitting

Each run starts with new network weights. The [sampling policy](../src/building_timeseries_modeling/training/selection.py)
assigns equal probability to current and future weather and, within each,
to baseline and upgraded cases. The training set held in memory refreshes
every 25 epochs. Each epoch draws a total of four sequences per admitted
observation on average.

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
saves checkpoints every 25 epochs. The final predictor always uses the
weights at epoch 300, regardless of the development scores.

[Assessment](../examples/paper_training/assess.py) scores the second day
of each fixed 48-hour window. It applies the panel's climate and case
weights separately to each target, then averages the seven standardized
mean squared errors. The report also breaks down results by hour.
For a GRU, `--reset` additionally compares the final five hours with and
without resetting the state before hour 20 while keeping the forcing
history fixed.
