# Original paper training recipe

These scripts replay the historical v1 fits and seasonal assessment.
For the revised station holdout and the installed `btm train` command,
see [Training the hourly surrogates](../../docs/training.md).

Inspect the 24 model configurations, build a fresh network, or trace the training and evaluation code. Run these commands from the library root with Python 3.13 and [uv](https://docs.astral.sh/uv/).

## Inspect the models

These commands print the architecture tables as JSON. They require no datasets or checkpoints.

```sh
uv run --locked python examples/paper_training/matrix.py
uv run --locked python examples/paper_training/matrix.py --size quarter
```

A **cell** is one configuration. Cell 9 is the 24-hour feedforward model with separate input encoders and output heads. Cell 11 adds a gated recurrent unit (GRU). The same indices identify their smaller counterparts.

## Build a model without training

With the companion repository `building-timeseries-modeling-examples` checked out next to this repository, extract the normalization parameters and feature layout from a supplied predictor. Choose a new output file for the first command.

```sh
uv run --locked python examples/paper_training/matrix.py --export-transforms ../building-timeseries-modeling-examples/models/feedforward.pt --output artifacts/demo/controls/transforms.pt
uv run --locked python examples/paper_training/train.py --data-root artifacts/demo --cell 9 --size quarter --dry-run
```

The dry run initializes a new quarter-size network, loads the shared transforms, checks the parameter count and prints the configuration. It transfers no learned network weights. If you already have the prepared data, point `--data-root` at its root and skip the export.

## Fit and evaluate with prepared data

The [training guide](../../docs/training.md) describes the inputs and methods. This repository omits the prepared training dataset and evaluation panels. The commands below assume both are available locally under `data/paper`.

The first command runs a **full 300-epoch fit**, which can be expensive on CPU. For a one-epoch check, add `--smoke` and use a separate output directory. This still requires prepared data. With a CUDA-enabled PyTorch installation, use `--device cuda`.

Use fresh output directories for each run. Reserve the test panel for the final predictor.

```sh
uv run --locked python examples/paper_training/train.py --data-root data/paper --cell 9 --size full --device cpu --output artifacts/fit-09
uv run --locked python examples/paper_training/assess.py --predictor artifacts/fit-09/predictor.pt --panel data/paper/panels/test --output artifacts/test-09
```

The fit records its settings in `recipe.json` and progress in `history.jsonl`. Assessment writes weighted metrics in `assessment.json` and predictions in `predictions.npy` ordered by window, hour and target.
