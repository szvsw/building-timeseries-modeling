# Changelog

This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Release numbers use the [Semantic Versioning](https://semver.org/spec/v2.0.0.html) format.

## [Unreleased]

### Added

- List and fit all 24 model configurations with `btm train`. The revised
  recipe supports selective smoke downloads, development diagnostics and
  a fixed terminal checkpoint.

- Read individual EnergyPlus dwelling-years and inspect source masks, audited
  thermal zeros and quality flags through `evaluation.References`.
- Inspect and fetch selected research files with `btm data` or Python. Verify
  pinned manifests and cached files, with optional S3 access and offline reuse.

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
