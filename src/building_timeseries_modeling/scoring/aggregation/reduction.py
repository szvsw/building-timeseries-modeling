"""Combine nested electricity groups from disjoint historical weather locations."""

import json
from contextlib import ExitStack
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ...assets import _digest
from .._artifacts import write_manifest
from .specification import AggregationSuite

_KEYS = ["model", "short_name", "variant", "series", "group_size"]
_TABLES = ["membership", "coverage", "groups"]


def _check_site(record, membership, coverage, groups) -> set[int]:
    """Each ordering defines all nested prefixes and is shared across models and states."""
    site = record["location"]
    suite = record["suite"]
    draws = suite["sampling"]["draws_per_location"]
    sizes = suite["sampling"]["group_sizes"]
    maximum = max(sizes)
    for table in (membership, coverage, groups):
        if not table.location.eq(site).all():
            raise ValueError(f"Unexpected location in {site}")
    if (
        sorted(coverage.series) != sorted(suite["series"])
        or not coverage.n_draws.eq(draws).all()
        or not coverage.n_assigned.eq(coverage.n_eligible + coverage.n_quarantined).all()
        or coverage.n_eligible.nunique() != 1
        or sorted(membership.draw) != list(range(draws))
    ):
        raise ValueError(f"Inconsistent coverage or draws at {site}")
    homes = set()
    for ids in membership.ordered_building_ids:
        if len(ids) != maximum or len(set(ids)) != maximum or pd.isna(ids).any():
            raise ValueError(f"Incomplete or repeated group members at {site}")
        homes.update(ids)
    if len(homes) > coverage.n_eligible.iloc[0]:
        raise ValueError(f"Sample exceeds eligible population at {site}")

    configurations: list[dict[str, str]] = record["configurations"]
    expected = {
        (config["model"], config["short_name"], config["variant"], series, size, draw)
        for config in configurations
        for series, size, draw in product(suite["series"], sizes, range(draws))
    }
    keys = groups[[*_KEYS, "draw"]]
    if len(groups) != len(expected) or set(keys.itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Missing, repeated or unexpected group at {site}")
    return homes


def _summarize(groups: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    """Give each draw equal weight, with linear interpolation at each quantile."""
    result = []
    for key, part in groups.groupby(_KEYS, observed=True):
        assert isinstance(key, tuple)
        labels = dict(zip(_KEYS, key, strict=True))
        for column, series in part.drop(columns=["location", "draw", *_KEYS]).items():
            data = series.dropna().to_numpy(dtype=np.float64)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite result for {column}")
            values = np.quantile(data, levels) if len(data) else np.full(len(levels), np.nan)
            result.append(
                pd.DataFrame(
                    dict(
                        **labels,
                        metric=column,
                        quantile=levels,
                        value=values,
                        n_groups=len(part),
                        n_defined=len(data),
                    )
                )
            )
    return pd.concat(result, ignore_index=True)


def pooled_daily(rows: pd.DataFrame, size: int, metrics: list[str]) -> dict:
    """Pool group-days directly, retaining variation between groups and locations for R²."""
    y = rows.reference_kw.to_numpy(dtype=np.float64)
    p = rows.prediction_kw.to_numpy(dtype=np.float64)
    if len(y) == 0 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected complete daily peak pairs")
    error = p - y
    factor = 1000 / size
    result = dict(
        n_days=len(rows),
        p95_abs_error_w_per_home=float(np.quantile(np.abs(error), 0.95) * factor),
    )
    if "r2" in metrics:
        centered = y - y[0]
        sst = np.square(centered - centered.mean()).sum()
        result["r2"] = 1 - np.square(error).sum() / sst if sst > 0 else np.nan
    for metric, fn in (
        ("mae", lambda: np.abs(error).mean()),
        ("rmse", lambda: np.sqrt(np.square(error).mean())),
        ("bias", lambda: error.mean()),
    ):
        if metric in metrics:
            value = fn()
            result[f"{metric}_kw"] = value
            result[f"{metric}_w_per_home"] = value * factor
    if "timing_mae" in metrics:
        timing = (rows.prediction_hour - rows.reference_hour).dropna()
        result["n_timed"] = len(timing)
        result["timing_mae_hours"] = timing.abs().mean() if len(timing) else np.nan
    return result


def _write_days(table, writer, groups, site, draws):
    """Write one row group per location, model, series and size for bounded pooling."""
    keys = table.select(["location", *_KEYS, "draw", "day"]).to_pandas(strings_to_categorical=True)
    by_config = keys.groupby(_KEYS, sort=False, observed=True).indices
    if not keys.location.eq(site).all() or by_config.keys() != groups.groupby(_KEYS).indices.keys():
        raise ValueError(f"Unexpected daily peak grouping at {site}")
    if not keys.day.between(1, 365).all() or not keys.draw.between(0, draws - 1).all():
        raise ValueError(f"Invalid draw or day at {site}")
    index = 365 * keys.draw.to_numpy(dtype=np.int64) + keys.day.to_numpy()
    expected = np.arange(1, 365 * draws + 1)
    for positions in by_config.values():
        if not np.array_equal(np.sort(index[positions]), expected):
            raise ValueError(f"Missing or duplicate daily peaks at {site}")
        writer.write_table(table.take(positions))


def _daily_scores(path: Path, groups: pd.DataFrame, metrics: list[str]):
    """Load four numerical columns for a single size and configuration at a time."""
    columns = ["reference_kw", "prediction_kw", "reference_hour", "prediction_hour"]
    for key in groups.groupby(_KEYS, observed=True).indices:
        assert isinstance(key, tuple)
        labels = dict(zip(_KEYS, key, strict=True))
        filters = [(k, "==", v) for k, v in labels.items()]
        days = pd.read_parquet(path, columns=columns, filters=filters)
        yield labels | pooled_daily(days, int(labels["group_size"]), metrics)


def reduce_aggregation(inputs: list[Path], output: Path) -> dict:
    """Combine the supplied locations only. The final receipt names the exact inputs."""
    if not inputs or output.exists():
        raise ValueError("Supply location results and a fresh output directory")
    common, sites, homes = {}, {}, set()
    parts = {name: [] for name in _TABLES}
    days_path = output / "daily_peaks.parquet"
    writer = None
    output.mkdir(parents=True)
    with ExitStack() as stack:
        for root in sorted(inputs):
            manifest = root / "manifest.json"
            record = json.loads(manifest.read_bytes())
            if "location" not in record or "suite" not in record:
                raise ValueError(f"Expected a single aggregation result from {root}")
            site = record["location"]
            spec = root / "specification.yaml"
            if (
                _digest(spec) != record["specification_sha256"]
                or AggregationSuite.from_yaml(spec).model_dump() != record["suite"]
            ):
                raise ValueError(f"Changed aggregation specification at {site}")
            if not common:
                (output / "specification.yaml").write_bytes(spec.read_bytes())
            if site in sites:
                raise ValueError(f"Duplicate location {site}")
            sites[site] = _digest(manifest)
            settings = {
                k: record[k]
                for k in ("schema", "reference_sha256", "reference_view", "configurations", "suite")
            }
            if record["schema"] != 1 or (common and common != settings):
                raise ValueError(f"Incompatible suite, reference or checkpoints at {site}")
            common = settings
            suite = common["suite"]
            daily = "daily_peak" in suite["analyses"]
            names = [*_TABLES, "daily_peaks"] if daily else _TABLES
            for name in names:
                path = root / f"{name}.parquet"
                info = record["files"][path.name]
                if path.stat().st_size != info["bytes"] or _digest(path) != info["sha256"]:
                    raise ValueError(f"File mismatch at {site}/{path.name}")
                if pq.ParquetFile(path).metadata.num_rows != info["rows"]:
                    raise ValueError(f"Incorrect row count at {site}/{path.name}")
            data = {name: pd.read_parquet(root / f"{name}.parquet") for name in _TABLES}
            sampled = _check_site(record, **data)
            if homes.intersection(sampled):
                raise ValueError(f"Repeated dwellings across sites at {site}")
            homes.update(sampled)
            for name, frame in data.items():
                parts[name].append(frame)
            if daily:
                table = pq.read_table(root / days_path.name)
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(days_path, table.schema, compression="zstd")
                    )
                _write_days(
                    table, writer, data["groups"], site, suite["sampling"]["draws_per_location"]
                )
                del table

    tables = {k: pd.concat(p, ignore_index=True) for k, p in parts.items()}
    groups = tables["groups"]
    suite = common["suite"]
    tables["summary"] = _summarize(groups, suite["summary"]["quantiles"])
    if writer is not None:
        tables["daily_scores"] = pd.DataFrame(
            _daily_scores(days_path, groups, suite["analyses"]["daily_peak"])
        )
    for name, frame in tables.items():
        frame.to_parquet(output / f"{name}.parquet", index=False, compression="zstd")
    files = {}
    for path in sorted(output.glob("*.parquet")):
        files[path.name] = dict(
            sha256=_digest(path),
            bytes=path.stat().st_size,
            rows=pq.ParquetFile(path).metadata.num_rows,
        )
    result = dict(
        **common,
        specification_sha256=_digest(output / "specification.yaml"),
        location_manifests=sites,
        files=files,
    )
    return write_manifest(output, result)
