"""Reduce disjoint hourly location results without reopening predictions or weather."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from building_timeseries_modeling.scoring import Analysis
from building_timeseries_modeling.scoring.distributions import _quantiles
from building_timeseries_modeling.scoring.metrics import Observations, _metrics, weights

from ...assets import _digest
from ...releases import _path
from .._artifacts import write_manifest
from .specification import (
    DailyPeak,
    Duration,
    Errors,
    Exposure,
    HourlySuite,
    ResetAge,
    TemperatureWindows,
)

_MODEL = ["short_name", "variant"]
_CELL = ["period", "state_kind"]
_TARGET = ["target", "unit"]
_SUPPORT = [*_CELL, "climate_zone", *_TARGET]
_MOMENTS = ["reference_mean", "reference_m2", "absolute_sum", "squared_sum", "signed_sum"]
_DAILY = ["mae", "rmse", "bias", "r2", "median_abs_error", "timing_mae_hours"]


def _specification(root: Path) -> bytes:
    # The native CLI writes CRLF on Windows. Ignore only that transport difference.
    return (root / "specification.yaml").read_bytes().replace(b"\r\n", b"\n")


def _inputs(inputs: list[Path]):
    """Require one suite, reference, set of checkpoints and one copy of each home."""
    if not inputs:
        raise ValueError("No location results supplied")
    sites, members, coverage = {}, [], []
    common = {}
    for root in inputs:
        path = root / "manifest.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("kind", "hourly") != "hourly" or "location" not in record:
            raise ValueError(f"Expected an hourly location manifest at {root}")
        site = record["location"]
        if site in sites:
            raise ValueError(f"Duplicate location {site}")
        sites[site] = _digest(path)
        key = {k: record[k] for k in ("reference_sha256", "reference_view", "configurations")}
        key["specification_sha256"] = hashlib.sha256(_specification(root)).hexdigest()
        if common and key != common:
            raise ValueError(f"Incompatible suite, reference or checkpoints at {site}")
        common = key
        required = {"specification.yaml", "membership.parquet", "coverage.parquet"}
        spec = HourlySuite.from_yaml(root / "specification.yaml")
        for name, op in spec.analyses.items():
            required.add(f"{name}.parquet")
            if isinstance(op, Errors):
                required.add(f"{name}_by_zone.parquet")
            if isinstance(op, TemperatureWindows) and op.weather_demand and op.queries:
                required.add(f"{name}_demand.parquet")
        if not required.issubset(record["outputs"]):
            raise ValueError(f"Missing core tables at {site}")
        for name in record["outputs"]:
            if Path(_path(name)).name != name:
                raise ValueError("Invalid result path")
            if _digest(root / name) != record["outputs"][name]:
                raise ValueError(f"Checksum mismatch for {site}/{name}")
        cases = pd.read_parquet(root / "membership.parquet")
        counts = pd.read_parquet(root / "coverage.parquet")
        if not cases.construction_amy_id.eq(site).all() or cases.isna().to_numpy().any():
            raise ValueError(f"Invalid membership at {site}")
        observed = cases.groupby(_CELL, observed=True).size()
        eligible = counts.set_index(_CELL, verify_integrity=True).n_eligible
        if (
            not observed.index.isin(eligible.index).all()
            or len(cases) != record["cases"]
            or len(cases) != eligible.sum()
            or not (observed.reindex(eligible.index, fill_value=0) == eligible).all()
        ):
            raise ValueError(f"Membership disagrees with coverage at {site}")
        members.append(cases)
        coverage.append(counts)
    panel = pd.concat(members, ignore_index=True)
    if (
        panel.duplicated(["building_id", *_CELL]).any()
        or panel.groupby("building_id").construction_amy_id.nunique().gt(1).any()
    ):
        raise ValueError("Overlapping dwellings")
    panel = panel.set_index("case_id", verify_integrity=True)
    totals = pd.concat(coverage).groupby(_CELL, as_index=False).sum(numeric_only=True)
    return common | dict(location_manifests=sites), panel, totals


def _read(inputs, table, columns, model, panel, key, expected):
    """Project and select one configuration at a time. Check the case join before pooling."""
    predicate = [(k, "==", v) for k, v in model.items()]
    parts = []
    for root in inputs:
        frame = pd.read_parquet(
            root / f"{table}.parquet", columns=["case_id", *columns], filters=predicate
        )
        indices = panel.index.get_indexer(frame.pop("case_id"))
        if (indices < 0).any():
            raise ValueError(f"Unexpected case in {table}")
        frame["_row"] = indices
        parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    del parts
    if (
        len(data) != len(panel) * len(expected)
        or set(data[key].unique()) != set(expected)
        or data.duplicated(["_row", key]).any()
    ):
        raise ValueError(f"Incomplete or repeated case results in {table}")
    index = data.pop("_row").to_numpy()
    for col in [*_CELL, "climate_zone", "building_id"]:
        data[col] = panel[col].to_numpy()[index]
    return data


def _views(frame: pd.DataFrame, keys: list[str]):
    """Keep pooled rows distinct from period and physical-state cells."""
    for grouping, by in [("pooled", keys), ("period_state", [*keys, *_CELL])]:
        for label, part in frame.groupby(by, observed=True):
            assert isinstance(label, tuple)
            yield dict(grouping=grouping, **dict(zip(by, label, strict=True))), part


def _weights(part: pd.DataFrame, count: str | None, policy: Analysis):
    """Call the standard scorer on this metric's positive support only."""
    n = part[count].to_numpy() if count else np.ones(len(part))
    homes = pd.factorize(part.building_id)[0] if count is None else np.zeros(len(n), dtype=np.intp)
    current = part.period.eq("current").to_numpy(bool)
    zones = pd.factorize(part.climate_zone)[0]
    for mode, w, share in weights(n, homes, current, zones, policy, distribution=count is None):
        if mode == "equal_hour" and count in ("n_days", "n_timed"):
            mode = "equal_day"
        yield mode, w, share


def _pooled(frame: pd.DataFrame, count: str, policy: Analysis):
    """Merge within-group moments and between-group variation before computing R²."""
    part = frame.loc[frame[count] > 0]
    obs = Observations(
        part[count].to_numpy(),
        *(part[key].to_numpy() for key in _MOMENTS),
        inferred=np.zeros(len(part), dtype=bool),
        unit=str(frame.unit.iloc[0]),
    )
    for mode, w, share in _weights(part, count, policy):
        metrics = (
            _metrics(obs, np.arange(len(part)), w)
            if len(part)
            else dict.fromkeys(["mae", "rmse", "bias", "r2"])
        )
        yield dict(
            weighting=mode,
            current_weight=share,
            n_zones=part.climate_zone.nunique(),
            **{count: int(obs.count.sum())},
            **metrics,
        )


def _daily(part: pd.DataFrame, policy: Analysis):
    # A flat maximum still has a magnitude. Give the unique-maximum subset its own weights.
    timed = part.loc[part.n_timed > 0]
    for score, (mode, w, share) in zip(
        _pooled(part, "n_days", policy), _weights(timed, "n_timed", policy), strict=True
    ):
        assert mode == score["weighting"]
        yield dict(
            **score,
            n_series=len(part),
            n_defined=int((part.n_days > 0).sum()),
            n_timed=int(timed.n_timed.sum()),
            timing_current_weight=share,
            timing_n_zones=timed.climate_zone.nunique(),
            timing_mae_hours=float(w @ timed.timing_sum) if len(w) else None,
        )


def _distribution(part: pd.DataFrame, metric: str, levels: np.ndarray, policy: Analysis):
    """Lower empirical quantiles of individual dwelling-years, including yearly medians."""
    defined = part.loc[part[metric].notna()]
    x = defined[metric].to_numpy()
    order = np.argsort(x)
    for mode, w, share in _weights(defined, None, policy):
        row = dict(
            metric=metric,
            weighting=mode,
            current_weight=share,
            n_defined=len(x),
            n_undefined=len(part) - len(x),
            n_dwellings=defined.building_id.nunique(),
            n_zones=defined.climate_zone.nunique(),
        )
        if metric == "w1":
            row.update(mean_w1=float(w @ x) if len(x) else None, n_hours=int(defined.n_valid.sum()))
        values = _quantiles(x[order], w[order], levels)
        for level, value in zip(levels, values, strict=True):
            yield dict(**row, quantile=level, value=value)


def _histograms(part: pd.DataFrame, policy: Analysis):
    """Combine raw counts on the common bin grid, then derive weighted probability masses."""
    bins = (
        pd.DataFrame(part[["bin_index", "bin_kind", "left", "right"]])
        .drop_duplicates()
        .sort_values("bin_index")
    )
    if not np.array_equal(bins.bin_index.to_numpy(), np.arange(-1, len(bins) - 1)):
        raise ValueError("Inconsistent histogram bins")
    raw = part.groupby("bin_index")["count"].sum().to_numpy()
    active = part.loc[part["count"] > 0]
    for mode, w, share in _weights(active, "count", policy):
        mass = np.bincount(
            active.bin_index.to_numpy() + 1,
            weights=w * active["count"].to_numpy(),
            minlength=len(raw),
        )
        yield bins.assign(
            count=raw,
            n_hours=raw.sum(),
            weighting=mode,
            current_weight=share,
            mass=mass if len(w) else np.nan,
        )


def _temperature(part: pd.DataFrame, policy: Analysis, *, cold: bool = False):
    """Report complete-window exposures and errors beside explicit missing-event counts."""
    complete = part.loc[part.status == "complete"]
    for mode, w, share in _weights(complete, None, policy):
        row = dict(
            weighting=mode,
            current_weight=share,
            n_cases=len(part),
            n_complete=len(complete),
            n_no_event=int((part.status == "no_event").sum()),
            n_incomplete=int((part.status == "incomplete").sum()),
            n_dwellings=complete.building_id.nunique(),
            n_zones=complete.climate_zone.nunique(),
            n_hours=int(complete.n_hours.sum()),
        )
        row["mean_hourly_mae_c"] = float(w @ complete.mae_c) if len(w) else None
        quantities = [
            "degree_hours",
            "hours_below" if cold else "hours_above",
            "min_c" if cold else "max_c",
        ]
        if "reference_longest_run_hours" in part:
            quantities.append("longest_run_hours")
        for quantity in quantities:
            ref = complete["reference_" + quantity].to_numpy()
            pred = complete["prediction_" + quantity].to_numpy()
            for key, values in [
                ("mean_reference", ref),
                ("mean_prediction", pred),
                ("mae", np.abs(pred - ref)),
                ("bias", pred - ref),
            ]:
                row[f"{key}_{quantity}"] = float(w @ values) if len(w) else None
            if len(w):
                mse = float(w @ np.square(pred - ref))
                center = ref - ref[0]
                variance = float(w @ np.square(center - w @ center))
                row[f"rmse_{quantity}"] = np.sqrt(mse)
                row[f"r2_{quantity}"] = 1 - mse / variance if variance > 0 else None
            else:
                row[f"rmse_{quantity}"] = row[f"r2_{quantity}"] = None
        yield row


def _indoor_hours(part: pd.DataFrame, policy: Analysis):
    """Reconstruct matched temperature moments from the complete windows only."""
    moments = part.assign(
        n_valid=part.n_hours.where(part.status == "complete", 0),
        reference_mean=part.reference_mean_c,
        absolute_sum=part.mae_c * part.n_hours,
        squared_sum=part.rmse_c**2 * part.n_hours,
        signed_sum=part.bias_c * part.n_hours,
        unit="degC",
    )
    for row in _pooled(moments, "n_valid", policy):
        yield dict(
            **row, unit="degC", n_cases=len(part), n_complete=int((moments.n_valid > 0).sum())
        )


def _case_tables(inputs, model, panel, name, op, result, policy: Analysis):
    """Pool one analysis and model at a time. Analyses need no companion tables."""
    if isinstance(op, DailyPeak):
        metrics = _DAILY[:-1] if op.at_reference_hour else _DAILY
        daily = _read(
            inputs,
            name,
            [*_TARGET, *metrics, *_MOMENTS, "n_days", "n_timed", "timing_sum"],
            model,
            panel,
            "target",
            op.columns,
        )
        for labels, part in _views(daily, _TARGET):
            data = model | labels
            scores = (
                _pooled(part, "n_days", policy) if op.at_reference_hour else _daily(part, policy)
            )
            result[name + "_scores"].extend(data | row for row in scores)
            for metric in metrics:
                unit = {"r2": "1", "timing_mae_hours": "h"}.get(metric, labels["unit"])
                result[name + "_quantiles"].extend(
                    dict(**data, metric_unit=unit, **row)
                    for row in _distribution(part, metric, np.array(op.quantiles), policy)
                )
        del daily
    elif isinstance(op, Duration):
        duration = _read(
            inputs, name, [*_TARGET, "w1", "n_valid"], model, panel, "target", op.columns
        )
        for labels, part in _views(duration, _TARGET):
            result[name].extend(
                model | labels | row
                for row in _distribution(part, "w1", np.array(op.quantiles), policy)
            )
        return (
            duration.groupby(_SUPPORT, as_index=False, observed=True).n_valid.sum().assign(**model)
        )
    elif isinstance(op, TemperatureWindows):
        _temperature_tables(inputs, model, panel, name, op.model_dump(), result, policy)
    elif isinstance(op, Exposure):
        years = _read(
            inputs,
            name,
            ["threshold_c", "reference_degree_hours", "prediction_degree_hours"],
            model,
            panel,
            "threshold_c",
            op.thresholds_c,
        )
        for labels, part in _views(years, ["threshold_c"]):
            complete = part.dropna(subset=["reference_degree_hours", "prediction_degree_hours"])
            for mode, weights, share in _weights(complete, None, policy):
                stats = _scalar_scores(
                    complete.reference_degree_hours.to_numpy(),
                    complete.prediction_degree_hours.to_numpy(),
                    weights,
                )
                result[name].append(
                    dict(
                        **model,
                        **labels,
                        weighting=mode,
                        current_weight=share,
                        n_cases=len(part),
                        n_complete=len(complete),
                        unit="degC h",
                        **stats,
                    )
                )
    return None


def _scalar_scores(y, p, w):
    if not len(y):
        return dict.fromkeys(["mae", "rmse", "bias", "r2"])
    error = p - y
    mse = w @ (error**2)
    delta = y - y[0]
    variance = w @ (delta - w @ delta) ** 2
    return dict(
        mae=float(w @ np.abs(error)),
        rmse=float(np.sqrt(mse)),
        bias=float(w @ error),
        r2=1 - mse / variance if variance > 0 else None,
    )


def _temperature_tables(inputs, model, panel, name, options, result, policy: Analysis):
    weather = [q["name"] for q in options["queries"]]
    cold = options.get("cold_queries", [])
    hot = [q for q in weather if q not in cold]
    if options.get("weather_demand"):
        for target, events in (
            ("net_electricity", weather),
            ("delivered_cooling", hot),
            ("delivered_heating", cold),
        ):
            if events:
                _weather_demand(
                    inputs, model, panel, name + "_demand", target, events, result, policy
                )

    hot.append("annual")
    if options["include_cooling_outage"]:
        hot.append("cooling_outage")
    if options.get("onset_hours"):
        hot.extend(["active_outage", *(f"first_{n}h" for n in options["onset_hours"])])
    _windows(inputs, model, panel, name, options, hot, result, policy, cold=False)
    if cold:
        _windows(inputs, model, panel, name, options, cold, result, policy, cold=True)


def _weather_demand(inputs, model, panel, name, target, queries, result, policy: Analysis):
    """Match weather hours for power errors, and compare independent within-window peaks."""
    columns = [
        "query",
        "unit",
        "status",
        "n_valid",
        "n_hours",
        *_MOMENTS,
        "reference_peak_kw",
        "prediction_peak_kw",
    ]
    data = _read(inputs, name, columns, dict(**model, target=target), panel, "query", queries)
    if not data.unit.eq("kW").all():
        raise ValueError("Expected power in kW")
    for labels, part in _views(data, ["query"]):
        complete = part.status.eq("complete")
        if not (complete == ((part.n_valid == part.n_hours) & (part.n_hours > 0))).all():
            raise ValueError("Mismatched weather-window demand coverage")
        meta = dict(
            **model,
            **labels,
            target=target,
            unit="kW",
            n_cases=len(part),
            n_complete=int(complete.sum()),
        )
        hours = part.assign(n_valid=part.n_valid.where(complete, 0))
        for row in _pooled(hours, "n_valid", policy):
            result[name].append(dict(**meta, quantity="hourly", **row))
        peaks = part.loc[complete]
        y = peaks.reference_peak_kw.to_numpy()
        error = peaks.prediction_peak_kw.to_numpy() - y
        obs = Observations(
            np.ones(len(peaks), dtype=np.int64),
            y,
            np.zeros(len(peaks)),
            np.abs(error),
            error**2,
            error,
            inferred=np.zeros(len(peaks), dtype=bool),
            unit="kW",
        )
        for mode, w, share in _weights(peaks, None, policy):
            stats = (
                _metrics(obs, np.arange(len(peaks)), w)
                if len(peaks)
                else dict.fromkeys(["mae", "rmse", "r2", "bias"])
            )
            result[name].append(
                dict(
                    **meta,
                    quantity="peak",
                    weighting=mode,
                    current_weight=share,
                    n_zones=peaks.climate_zone.nunique(),
                    n_valid=len(peaks),
                    **stats,
                )
            )


def _windows(inputs, model, panel, name, options, queries, result, policy: Analysis, *, cold: bool):
    direction = "below" if cold else "above"
    extreme = "min_c" if cold else "max_c"
    columns = [
        "query",
        "cooling_availability",
        "has_cooling",
        "n_hours",
        "status",
        "mae_c",
        *[
            f"{side}_{quantity}"
            for side in ("reference", "prediction")
            for quantity in (f"hours_{direction}", "degree_hours", extreme)
        ],
    ]
    if options.get("longest_run"):
        columns.extend(["reference_longest_run_hours", "prediction_longest_run_hours"])
    thresholds = options["cold_thresholds_c" if cold else "thresholds_c"]
    for i, threshold in enumerate(thresholds):
        # The worker repeats hourly statistics on each exposure threshold.
        extra = ["rmse_c", "bias_c", "reference_m2", "reference_mean_c"] if i == 0 else []
        selector = dict(**model, threshold_c=threshold)
        if options.get("cold_queries"):
            selector["direction"] = direction
        temp = _read(inputs, name, columns + extra, selector, panel, "query", queries)
        for strata in [[], ["has_cooling"], ["has_cooling", "cooling_availability"]]:
            for labels, part in _views(temp, ["query", *strata]):
                data = dict(
                    **model, **labels, direction=direction, stratum=strata[-1] if strata else "all"
                )
                result[name].extend(
                    dict(**data, threshold_c=threshold, **row)
                    for row in _temperature(part, policy, cold=cold)
                )
                if i == 0:
                    result[name + "_hourly"].extend(
                        data | row for row in _indoor_hours(part, policy)
                    )
        del temp


def _check_support(rows: pd.DataFrame, counts: str, support: pd.DataFrame):
    """Check summed bins and reset hours against independent per-case matched hours."""
    keys = [*_MODEL, *_SUPPORT]
    actual = rows.groupby(keys, observed=True)[counts].sum()
    expected = support.set_index(keys, verify_integrity=True).n_valid
    if actual.to_dict() != expected.to_dict():
        raise ValueError(f"Aggregate {counts} does not match per-zone duration coverage")


def _reduce_bins(inputs, name, support, policy: Analysis):
    hist = pd.concat(
        [pd.read_parquet(root / f"{name}_by_zone.parquet") for root in inputs],
        ignore_index=True,
    )
    for kind in ("signed", "absolute"):
        _validate_support(hist.loc[hist.error_kind.eq(kind)], "count", support)
    bins = []
    for labels, part in _views(hist, [*_MODEL, *_TARGET, "error_kind"]):
        for table in _histograms(part, policy):
            bins.append(table.assign(**labels))
    return pd.concat(bins, ignore_index=True)


def _validate_support(rows, counts, support):
    # If the caller also requests W1, check shared target counts independently.
    if support is not None:
        keys = set(rows.target) & set(support.target)
        if keys:
            _check_support(
                rows.loc[rows.target.isin(keys)], counts, support.loc[support.target.isin(keys)]
            )


def _reduce_clocks(inputs, name, configs, controls, support, policy: Analysis):
    axes = [*_MODEL, "reset_every_hours", "phase", "age_hours", *_TARGET]
    resets = pd.concat(
        [
            pd.read_parquet(
                root / f"{name}.parquet",
                columns=[*axes, *_CELL, "climate_zone", "n_valid", "n_possible", *_MOMENTS],
            )
            for root in inputs
        ],
        ignore_index=True,
    )
    variants = {c["variant"] for c in configs}
    cadences = {int(v[6:-1]) for v in variants if v != "continuous"}
    if "continuous" in variants:
        cadences.update(controls)
    if set(resets.reset_every_hours.unique()) != cadences:
        raise ValueError("Unexpected reset clocks")
    if support is not None:
        for cadence in cadences:
            selected = support.variant.eq(f"reset-{cadence}h")
            if cadence in controls:
                selected |= support.variant.eq("continuous")
            _validate_support(
                resets.loc[resets.reset_every_hours.eq(cadence)], "n_valid", support.loc[selected]
            )
    result = []
    for labels, part in _views(resets, axes):
        n_possible = int(part.n_possible.sum())
        result.extend(
            dict(**labels, n_possible=n_possible, **row) for row in _pooled(part, "n_valid", policy)
        )
    return pd.DataFrame(result)


def reduce_hourly(inputs: list[Path], output: Path) -> dict:
    """Reduce only the supplied locations. The output receipt identifies the population."""
    if output.exists():
        raise ValueError("Select a fresh output directory")
    report, panel, coverage = _inputs(inputs)
    suite = _specification(inputs[0])
    spec = HourlySuite.from_yaml(inputs[0] / "specification.yaml")
    analyses = spec.analyses
    policy = Analysis(
        series="condition",
        quantity="hourly",
        weighting=["equal_hour", "equal_climate_zone"],
        period_balance=spec.period_balance,
    )
    output.mkdir(parents=True)
    (output / "specification.yaml").write_bytes(suite)
    rows = {}

    def write(table, frame):
        frame.to_parquet(output / f"{table}.parquet", index=False, compression="zstd")
        rows[table] = len(frame)

    write("coverage", coverage)
    result = defaultdict(list)
    support = []
    for config in report["configurations"]:
        model = {key: config[key] for key in _MODEL}
        for name, op in analyses.items():
            if isinstance(op, (Errors, ResetAge)):
                continue
            counts = _case_tables(inputs, model, panel, name, op, result, policy)
            if counts is not None:
                support.append(counts)
    for name, records in result.items():
        write(name, pd.DataFrame(records))
    matched = pd.concat(support, ignore_index=True).drop_duplicates() if support else None
    for name, op in analyses.items():
        if isinstance(op, Errors):
            write(name, _reduce_bins(inputs, name, matched, policy))
        if isinstance(op, ResetAge):
            write(
                name,
                _reduce_clocks(
                    inputs, name, report["configurations"], op.control_cadences, matched, policy
                ),
            )
    report.update(
        kind="hourly",
        cases=len(panel),
        dwellings=panel.building_id.nunique(),
        rows=rows,
        period_balance=spec.period_balance,
        outputs={path.name: _digest(path) for path in sorted(output.iterdir())},
    )
    return write_manifest(output, report)
