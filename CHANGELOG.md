# Changelog

This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Release numbers use the [Semantic Versioning](https://semver.org/spec/v2.0.0.html) format.

## [Unreleased]

### Added

- Score [retained hourly predictions](docs/scoring-hourly.md) by location and
  combine results with `btm evaluate reduce`. Select daily peaks, error
  histograms, load-duration curves, reset age and weather windows. Separate
  suites cover coincident electricity demand and exposure screening with
  average precision and ROC AUC. Set the prior cooling interval and minimum
  whole-outage duration in the hourly suite. Request `best_at_recall: true`
  to report the highest precision and F1 at each recall floor.
- Measure indoor overheating, including consecutive exceedance hours and
  windows following scheduled cooling loss. Compare exposure totals, sweep
  classification cutoffs and inspect precision at requested recall levels
  with the [Python scoring functions](docs/scoring.md#heat-exposure-and-screening).
- Request `standardized_mse: true` on hourly condition analyses to compare
  models by averaging the seven target MSEs divided by their fitting variances.
  The scorer exports a separate composite table and records the shared scales.
- Compute quantiles and histograms of individual dwelling-year scores from
  saved hourly summaries, including paired changes. Export the individual
  scores with `btm evaluate score --save-observations`.
- Inspect and score saved annual runs with `btm evaluate inspect`, `list` and
  `score`. Select named analyses in YAML and export pooled or grouped results
  with support counts, weighting rules and prediction provenance.
- Use `--checkpoints hourly-models-v1` for the 24 revised terminal predictors.
  Recorded replay resolves the registered manifest checksum and saves it with
  the run. Access to the S3 collection is required.
- List and fit all 24 model configurations by stable ID or short name with
  `btm train`. A shared schedule controls training and file selection. The
  recipe supports smoke runs, development diagnostics and a fixed terminal
  checkpoint.
- Replay recorded dwelling-years with `btm evaluate infer` on CPU or GPU.
  Share prepared inputs across models, optionally reset recurrent state at
  fixed intervals and retain hourly predictions for selected models.
- Read saved predictions and summaries with `AnnualRun`. Compare individual
  years and paired changes in weather, retrofit status or both.
- Read individual EnergyPlus dwelling-years and inspect source masks, audited
  thermal zeros and quality flags through `evaluation.References`.
- Inspect and fetch selected research files with `btm data` or Python. Verify
  pinned manifests and cached files, with optional S3 access and offline reuse.

### Changed

- Projected weather downloads retry temporary failures up to five times,
  with randomized exponential backoff and support for `Retry-After`.
  Errors identify the archive host and weather file.
- `Surrogate.predict()` now batches up to 128 schedule realizations on CUDA
  and 32 on CPU, with 512 hours per network pass. The previous limits remain
  available through `batch_size=8, chunk_hours=168`.

## [0.1.0] - 2026-12-21

### Added

- Sample U.S. dwellings from ResStock, condition on known characteristics,
  and replace categorical priors. Inventory sampling preserves dwelling IDs
  and draws each partially observed dwelling once per trial.
- Prepare sampled or fully specified dwellings, generate household schedules,
  and read EPW weather files. Compare changes in operating weather with
  explicit HVAC resizing or capacity overrides.
- Predict hourly energy use and indoor temperature for a full year or a
  shorter period with feedforward and recurrent models. Aggregate named
  tensors by dwelling, trial, or schedule and export results to pandas or xarray.
- Inspect the paper's 24 model configurations and use the training and
  evaluation scripts with separately prepared simulation data.

[Unreleased]: https://github.com/szvsw/building-timeseries-modeling/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/szvsw/building-timeseries-modeling/releases/tag/v0.1.0
