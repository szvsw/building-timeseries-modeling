"""Empirical distributions of within-year scores, including paired changes."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .metrics import Group, weights
from .panel import Panel
from .specification import DIMENSIONS, METRICS, Analysis, Histogram


def _scores(sample: Group) -> dict[str, np.ndarray]:
    """One value per nonempty series. Constant references only suppress R²."""
    obs, pos = sample.obs, sample.positions
    n = obs.count[pos]
    m2, sse = obs.m2[pos], obs.squared[pos]
    ratio = np.divide(sse, m2, out=np.full(len(pos), np.nan), where=m2 > 0)
    return dict(
        mae=obs.absolute[pos] / n, rmse=np.sqrt(sse / n), bias=obs.signed[pos] / n, r2=1 - ratio
    )


def _quantiles(ordered: np.ndarray, w: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """First sample reaching each cumulative probability. Preserve both extrema."""
    if not len(ordered):
        return np.full(len(levels), np.nan)
    uniform = np.all(w == w[0])
    cdf = np.arange(1, len(w) + 1) / len(w) if uniform else np.cumsum(w)
    ranks = np.minimum(np.searchsorted(cdf, levels), len(w) - 1)
    # Long cumulative sums can round an exact boundary just below a requested
    # rank. Recheck only close boundaries with a pairwise sum of the prefix.
    if not uniform:
        eps = np.finfo(float).eps
        for i in np.flatnonzero(np.abs(cdf[ranks - 1] - levels) <= len(w) * eps):
            if ranks[i] and w[: ranks[i]].sum() >= levels[i] - 8 * eps:
                ranks[i] -= 1
        for i in np.flatnonzero(np.abs(cdf[ranks] - levels) <= len(w) * eps):
            if ranks[i] + 1 < len(w) and w[: ranks[i] + 1].sum() < levels[i] - 8 * eps:
                ranks[i] += 1
    ranks[levels == 1] = len(w) - 1
    return ordered[ranks]


def _bins(x: np.ndarray, spec: Histogram):
    edges = np.linspace(spec.minimum, spec.maximum, spec.bins + 1)
    if not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
        raise ValueError("Histogram edges must be finite and strictly increasing")
    # Position zero is underflow. Include the final right edge in the last regular bin.
    indices = np.searchsorted(edges, x, side="right")
    indices[x == edges[-1]] = spec.bins
    columns = dict(
        bin_index=np.arange(-1, spec.bins + 1),
        bin_kind=np.asarray(["underflow", *(["regular"] * spec.bins), "overflow"], dtype=object),
        left=np.r_[-np.inf, edges],
        right=np.r_[edges, np.inf],
        count=np.bincount(indices, minlength=spec.bins + 2),
    )
    return indices, columns


@dataclass
class _Blocks:
    """Store group labels once per vector until constructing the result table."""

    labels: list[dict] = field(default_factory=list)
    vectors: list[dict[str, np.ndarray]] = field(default_factory=list)

    def append(self, labels: dict, **columns: np.ndarray) -> None:
        self.labels.append(labels)
        self.vectors.append(columns)

    def frame(self) -> pd.DataFrame | None:
        if not self.labels:
            return None
        lengths = [len(next(iter(v.values()))) for v in self.vectors]
        index = np.repeat(np.arange(len(lengths)), lengths)
        result = pd.DataFrame(self.labels).take(index).reset_index(drop=True)
        for key in self.vectors[0]:
            result[key] = np.concatenate([v[key] for v in self.vectors])
        return result


# One unweighted row per included series, independent of the number of weighting schemes.
OBSERVATION_SCHEMA = pa.schema(
    [
        *(
            (k, pa.string())
            for k in (
                "analysis",
                "model",
                "short_name",
                "variant",
                "series",
                "target",
                "unit",
                "case_id",
                "from_case_id",
            )
        ),
        *((k, pa.int64() if k == "upgrade" else pa.string()) for k in DIMENSIONS),
        ("building_id", pa.int64()),
        ("n_valid", pa.int16()),
        ("uses_inferred_zero", pa.bool_()),
        *((k, pa.float64()) for k in METRICS),
    ]
)


def _write_series(
    writer: pq.ParquetWriter,
    labels: dict,
    panel: Panel,
    sample: Group,
    metrics: dict[str, np.ndarray],
    analysis: Analysis,
) -> None:
    dest = panel.cases.iloc[panel.end[sample.panel_rows]]
    start = panel.start[sample.panel_rows]
    columns = {key: dest.get(key) for key in (*DIMENSIONS, "building_id")}
    columns.update(
        case_id=dest.index,
        from_case_id=panel.cases.index.take(start).where(start >= 0),
        n_valid=sample.obs.count[sample.positions],
        uses_inferred_zero=sample.obs.inferred[sample.positions],
    )
    arrays = []
    for f in OBSERVATION_SCHEMA:
        if f.name in METRICS:
            array = metrics[f.name] if f.name in analysis.metrics else None
        elif f.name in columns:
            array = columns[f.name]
        else:
            array = [labels[f.name]] * len(dest)
        arrays.append(
            pa.nulls(len(dest), f.type)
            if array is None
            else pa.array(array, type=f.type, from_pandas=True)
        )
    writer.write_table(pa.Table.from_arrays(arrays, schema=OBSERVATION_SCHEMA))


@dataclass
class Distributions:
    quantiles: _Blocks = field(default_factory=_Blocks)
    histograms: _Blocks = field(default_factory=_Blocks)
    writer: pq.ParquetWriter | None = None

    def add(self, analysis: Analysis, labels: dict, panel: Panel, sample: Group) -> None:
        options = analysis.distribution
        if options is None:
            return
        metrics = _scores(sample)
        if self.writer is not None and len(sample.positions):
            _write_series(self.writer, labels, panel, sample, metrics, analysis)
        levels = np.asarray(options.quantiles)
        for metric in analysis.metrics:
            defined = np.isfinite(metrics[metric])
            if np.any(~defined & ((metric != "r2") | (sample.obs.m2[sample.positions] != 0))):
                raise ValueError(f"Nonfinite {metric} on defined support")
            x = metrics[metric][defined]
            homes, zones = sample.homes[defined], sample.zones[defined]
            order = np.argsort(x, kind="stable") if levels.size else None
            spec = options.histogram
            if isinstance(spec, dict):
                spec = spec.get(metric)
            bins = _bins(x, spec) if spec else None
            for mode, w, share in weights(
                np.ones(len(x)), homes, sample.current[defined], zones, analysis, distribution=True
            ):
                meta = dict(
                    **labels,
                    metric=metric,
                    weighting=mode,
                    current_weight=share,
                    metric_unit="1" if metric == "r2" else sample.obs.unit,
                    n_defined=len(x),
                    n_undefined=len(defined) - len(x),
                    n_defined_dwellings=len(pd.unique(homes)),
                    n_defined_zones=len(pd.unique(zones)),
                )
                if order is not None:
                    self.quantiles.append(
                        meta, quantile=levels, value=_quantiles(x[order], w[order], levels)
                    )
                if bins is not None:
                    indices, columns = bins
                    size = len(columns["count"])
                    mass = (
                        np.bincount(indices, weights=w, minlength=size)
                        if len(x)
                        else np.full(size, np.nan)
                    )
                    self.histograms.append(meta, **columns, mass=mass)
