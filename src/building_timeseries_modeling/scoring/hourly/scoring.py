"""Run a named set of chronological analyses on one locally cached location."""

from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from building_timeseries_modeling.evaluation import HourlyTargets, References
from building_timeseries_modeling.scoring import PredictionCollection

from ...assets import _digest
from .._artifacts import write_manifest
from . import metrics
from .inputs import Location
from .reset_age import ResetAgeAccumulator
from .specification import DailyPeak, Duration, Errors, Exposure, HourlySuite, Operation, ResetAge
from .temperature_windows import ExposurePlan, TemperatureWindows, by_cooling

KEYS = ["short_name", "variant", "period", "state_kind", "target", "unit"]


def daily_tables(rows: pd.DataFrame, levels: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores, quantiles = [], []
    for group, part in rows.groupby(KEYS, sort=False):
        assert isinstance(group, tuple)
        labels = dict(zip(KEYS, group, strict=True))
        scores.append(labels | metrics.pool_peaks(part))
        for metric in ("mae", "rmse", "bias", "r2", "median_abs_error", "timing_mae_hours"):
            values = part[metric].dropna().to_numpy()
            q = (
                np.quantile(values, levels, method="inverted_cdf")
                if len(values)
                else np.full(len(levels), np.nan)
            )
            for level, value in zip(levels, q, strict=True):
                quantiles.append(
                    dict(
                        **labels,
                        metric=metric,
                        n_defined=len(values),
                        n_undefined=len(part) - len(values),
                        quantile=level,
                        value=value,
                        metric_unit={"r2": "1", "timing_mae_hours": "h"}.get(
                            metric, labels["unit"]
                        ),
                    )
                )
    return pd.DataFrame(scores), pd.DataFrame(quantiles)


@contextmanager
def timed(timings: dict[str, float], key: str) -> Iterator[None]:
    start = perf_counter()
    yield
    timings[key] = timings.get(key, 0.0) + perf_counter() - start


def score_batches(
    location: Location,
    analyses: dict[str, Operation],
    size: int,
    *,
    timings: dict[str, float] | None = None,
    weather_cache: Path | None = None,
    download_weather: bool = False,
) -> dict[str, pd.DataFrame]:
    """Share every batch. Keep only per-series statistics and additive histogram counts."""
    rows = defaultdict(list)
    counts = {}
    resets = {
        k: ResetAgeAccumulator(control_cadences=tuple(op.control_cadences))
        for k, op in analyses.items()
        if isinstance(op, ResetAge)
    }
    if timings is None:
        timings = {}
    t0 = perf_counter()
    windows = {
        k: ExposurePlan.prepare(
            location,
            op,
            weather_cache or location.references.release._cache.directory.parent,
            download_weather=download_weather,
        )
        for k, op in analyses.items()
        if isinstance(op, TemperatureWindows)
    }
    timings["prepare_windows"] = perf_counter() - t0
    for batch in location.batches(size):
        cases, config = batch.cases, batch.configuration
        cell = (config.short_name, config.variant, cases.period.iloc[0], cases.state_kind.iloc[0])
        for name, op in analyses.items():
            with timed(timings, "score_" + name):
                if isinstance(op, ResetAge):
                    resets[name].add(batch)
                    continue
                if isinstance(op, TemperatureWindows):
                    rows[name].append(windows[name].score(batch))
                    if op.queries and op.weather_demand:
                        rows[name + "_demand"].append(windows[name].demand(batch))
                    continue
                targets = ["indoor_temperature"] if isinstance(op, Exposure) else op.columns
                for target in targets:
                    i = HourlyTargets.names.index(target)
                    y, p, valid = (
                        batch.reference[:, :, i],
                        batch.prediction[:, :, i],
                        batch.valid[:, :, i],
                    )
                    fields = (*cell, target, HourlyTargets.units[i])
                    if isinstance(op, Errors):
                        e = (p - y)[valid]
                        for kind, x, spec in (
                            ("signed", e, op.signed),
                            ("absolute", np.abs(e), op.absolute),
                        ):
                            key = (name, fields, kind, cases.climate_zone.iloc[0])
                            counts[key] = counts.get(key, 0) + metrics.counts(x, spec)
                        continue
                    meta = dict(zip(KEYS, fields, strict=True))
                    meta.update(
                        case_id=cases.index,
                        building_id=cases.building_id.to_numpy(),
                        n_valid=valid.sum(axis=1),
                    )
                    if isinstance(op, DailyPeak):
                        rows[name].append(
                            metrics.daily_peaks(
                                y, p, valid, at_reference_hour=op.at_reference_hour
                            ).assign(**meta)
                        )
                    elif isinstance(op, Duration):
                        rows[name].append(
                            pd.DataFrame(dict(**meta, w1=metrics.duration_distance(y, p, valid)))
                        )
                    else:
                        meta["unit"] = "degC h"
                        for threshold in op.thresholds_c:
                            rows[name].append(
                                pd.DataFrame(
                                    dict(
                                        **meta,
                                        threshold_c=threshold,
                                        reference_degree_hours=metrics.degree_hours(
                                            y, valid, threshold
                                        ),
                                        prediction_degree_hours=metrics.degree_hours(
                                            p, valid, threshold
                                        ),
                                    )
                                )
                            )
    t0 = perf_counter()
    by_zone = defaultdict(list)
    totals = {}
    for (name, fields, kind, zone), values in counts.items():
        op = analyses[name]
        assert isinstance(op, Errors)
        spec = op.signed if kind == "signed" else op.absolute
        by_zone[name].append(
            metrics.histogram(values, spec).assign(
                **dict(zip(KEYS, fields, strict=True)), error_kind=kind, climate_zone=zone
            )
        )
        key3 = (name, fields, kind)
        totals[key3] = totals.get(key3, 0) + values
    for (name, fields, kind), values in totals.items():
        op = analyses[name]
        assert isinstance(op, Errors)
        spec = op.signed if kind == "signed" else op.absolute
        rows[name].append(
            metrics.histogram(values, spec).assign(
                **dict(zip(KEYS, fields, strict=True)), error_kind=kind
            )
        )
    members = ["building_id", "construction_amy_id", "climate_zone", "period", "state_kind"]
    result = {
        "coverage": location.coverage,
        "membership": location.cases[members].rename_axis("case_id").reset_index(),
    }
    for name, parts in by_zone.items():
        result[name + "_by_zone"] = pd.concat(parts, ignore_index=True)
    for key, item in analyses.items():
        if isinstance(item, ResetAge):
            result[key] = resets[key].frame()
            continue
        table = pd.concat(rows[key], ignore_index=True)
        if isinstance(item, TemperatureWindows):
            if item.queries:
                result[key + "_events"] = windows[key].weather.events
                if item.weather_demand:
                    result[key + "_demand"] = pd.concat(
                        rows[key + "_demand"], ignore_index=True
                    ).sort_values(
                        ["short_name", "variant", "query", "target", "case_id"], ignore_index=True
                    )

            result[key + "_by_cooling"] = by_cooling(table)
            table.sort_values(
                ["short_name", "variant", "case_id", "query", "threshold_c"],
                inplace=True,
                ignore_index=True,
            )
        elif "case_id" in table:
            table.sort_values(
                [*KEYS, "building_id"], kind="stable", inplace=True, ignore_index=True
            )
        result[key] = table
        if isinstance(item, DailyPeak):
            result[key + "_scores"], result[key + "_quantiles"] = daily_tables(
                table, item.quantiles
            )
    timings["finalize_tables"] = perf_counter() - t0
    timings["read_reference"] = location.reference_seconds
    timings["read_prediction"] = location.prediction_seconds
    return result


def select_location(
    predictions: PredictionCollection,
    references: References,
    site: str,
    suite: HourlySuite,
    *,
    models: list[str] | None = None,
    variants: list[str] | None = None,
) -> Location:
    """Intersect the suite and optional model filters, retaining requested hourly files."""
    predictions = predictions.at_location(site)
    allowed = predictions.select(suite.models, suite.variants)
    requested = predictions.select(models, variants)
    chosen = tuple(c for c in allowed if c in requested)
    if suite.models == ["all"] and (not models or models == ["all"]):
        chosen = tuple(
            c
            for c in chosen
            if all(c.model in r.manifest["save_hourly"] for r in predictions.runs_for(c))
        )
    if not chosen:
        raise ValueError("No matching hourly configurations")
    if all(c.variant == "continuous" for c in chosen) and any(
        isinstance(op, ResetAge) and not op.control_cadences for op in suite.analyses.values()
    ):
        raise ValueError("Select a periodic GRU or set control_cadences for continuous runs")
    return Location.select(
        predictions,
        references,
        site=site,
        configurations=chosen,
        periods=list(suite.periods),
        states=list(suite.states),
        population=suite.population,
    )


def score_site(
    predictions: PredictionCollection,
    references: References,
    site: str,
    suite: HourlySuite,
    output: Path,
    *,
    models: list[str] | None = None,
    variants: list[str] | None = None,
    batch_size: int = 16,
    weather: bool = False,
    weather_cache: Path | None = None,
    download_weather: bool = False,
    csv: bool = False,
) -> dict:
    """Write one location. Weather queries require an explicit cache or download opt-in.

    Set weather=True to enable cached weather, or download_weather=True to also fetch
    missing sources. Annual and interruption windows need no external weather files.
    """
    if output.exists():
        raise ValueError("Use a fresh output directory")
    if download_weather and references.release._cache.offline:
        raise ValueError("Weather downloads conflict with an offline reference release")
    start = perf_counter()
    suite, skipped = suite.resolve_weather(weather or download_weather)
    location = select_location(
        predictions, references, site, suite, models=models, variants=variants
    )
    timings = {"open": perf_counter() - start}
    tables = score_batches(
        location,
        suite.analyses,
        batch_size,
        weather_cache=weather_cache,
        download_weather=download_weather,
        timings=timings,
    )
    save_start = perf_counter()
    output.mkdir(parents=True)
    # Save the actual filter result, even when a run had extra summary-only models.
    suite = suite.model_copy(
        update={
            "models": sorted({c.short_name for c in location.configs}),
            "variants": sorted({c.variant for c in location.configs}),
        }
    )
    (output / "specification.yaml").write_text(
        yaml.safe_dump(suite.model_dump(), sort_keys=False), encoding="utf-8", newline="\n"
    )
    for name, table in tables.items():
        table.to_parquet(output / f"{name}.parquet", compression="zstd", index=False)
        if csv:
            table.to_csv(output / f"{name}.csv", index=False)
    outputs = {f.name: _digest(f) for f in sorted(output.iterdir())}
    timings["save"] = perf_counter() - save_start
    report = dict(
        kind="hourly",
        timings=timings,
        skipped_weather_queries=skipped,
        location=site,
        reference_sha256=references.release.sha256,
        reference_view="audited",
        specification_sha256=outputs["specification.yaml"],
        prediction_manifests=location.predictions.manifest_hashes,
        configurations=[
            dict(
                model=c.model,
                short_name=c.short_name,
                transforms_sha256=location.predictions.runs_for(c)[0].manifest["models"][c.model][
                    "transforms_sha256"
                ],
                variant=c.variant,
                checkpoint_sha256=location.predictions.runs_for(c)[0].manifest["models"][c.model][
                    "checkpoint_sha256"
                ],
            )
            for c in location.configs
        ],
        cases=len(location.cases),
        batch_size=batch_size,
        seconds=perf_counter() - start,
        rows={k: len(t) for k, t in tables.items()},
        outputs=outputs,
    )
    return write_manifest(output, report)
