"""Physical-unit summaries of matched hourly predictions and paired changes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..evaluation import HourlyTargets

_HOURS = 8760
_WIDTH = len(HourlyTargets.names)
_BLOCK = 16
# Extrema supply P0 and P100.
_PERCENTILES = (1, *range(5, 100, 5), 99)
_ERROR_PERCENTILES = (50, 75, 90, 95, 99)


@dataclass(frozen=True)
class Contrast:
    """Compare two (period, state_kind) endpoints within a dwelling, end minus start."""

    kind: str
    start: tuple[str, str]
    end: tuple[str, str]


CONTRASTS = (
    *(
        Contrast("retrofit", (period, "baseline"), (period, "upgraded"))
        for period in ("current", "mid", "late")
    ),
    *(
        Contrast("climate", ("current", state), (period, state))
        for period in ("mid", "late")
        for state in ("baseline", "upgraded")
    ),
    *(
        Contrast("combined", ("current", "baseline"), (period, "upgraded"))
        for period in ("mid", "late")
    ),
)


def _pairs(cases: pd.DataFrame) -> pd.DataFrame:
    """Return row positions into this batch. A missing sibling only removes its contrasts."""
    if cases.index.hasnans or not cases.index.is_unique:
        raise ValueError("Expected unique case IDs")
    if (
        not cases.period.isin(["current", "mid", "late"]).all()
        or not cases.state_kind.isin(["baseline", "upgraded"]).all()
    ):
        raise ValueError("Unknown period or state")
    if (
        cases.building_id.isna().any()
        or cases.duplicated(["building_id", "period", "state_kind"]).any()
    ):
        raise ValueError("Missing dwelling or duplicate condition")
    for keys, field in (
        (["building_id"], "current_pair_id"),
        (["building_id"], "construction_amy_id"),
        (["building_id", "period"], "operating_weather_id"),
        (["building_id", "state_kind"], "physical_state_hash"),
    ):
        counts = cases.groupby(keys, sort=False, observed=True)[field].nunique().to_numpy()
        if cases[field].isna().to_numpy().any() or (counts > 1).any():
            raise ValueError(f"Inconsistent {field} in dwelling panel")
    future = cases.loc[cases.period.ne("current")]
    if len(future) and (
        future.projection_id.isna().any()
        or (future.groupby("building_id").projection_id.nunique() > 1).any()
    ):
        raise ValueError("Unmatched future projection")

    pairs = [("annual", -1, i) for i in range(len(cases))]
    for _, group in cases.reset_index(drop=True).groupby("building_id", sort=False):
        positions = {
            (period, state): i
            for i, period, state in zip(group.index, group.period, group.state_kind, strict=True)
        }
        for c in CONTRASTS:
            if c.start in positions and c.end in positions:
                pairs.append((c.kind, positions[c.start], positions[c.end]))
    return pd.DataFrame(pairs, columns=pd.Index(["kind", "start", "end"]))


def _percentiles(
    x: np.ndarray, levels: tuple[int, ...], n: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Linear interpolation of the sorted valid prefix of each row."""
    # Sorting contiguous rows once is faster here than partitioning on many distinct ranks.
    ordered = np.sort(x if valid.all() else np.where(valid, x, np.nan), axis=1)
    ranks = np.maximum(n - 1, 0)[:, None] * (np.asarray(levels) / 100)
    low = np.take_along_axis(ordered, np.floor(ranks).astype(int), axis=1)
    high = np.take_along_axis(ordered, np.ceil(ranks).astype(int), axis=1)
    fraction = ranks - np.floor(ranks)
    delta = high - low
    return np.where(fraction < 0.5, low + fraction * delta, high - (1 - fraction) * delta).astype(
        np.float32
    )


def _summarize(y: np.ndarray, p: np.ndarray, valid: np.ndarray) -> pd.DataFrame:
    """Reduce contiguous [series, hour] rows over a common reference mask."""
    n = valid.sum(axis=1)
    complete = valid.all()
    if not complete:
        y[~valid] = 0
        p[~valid] = 0
    error = p - y
    absolute = np.abs(error)
    rows = np.arange(len(n))
    out = {
        "target": np.tile(HourlyTargets.names, len(n) // _WIDTH),
        "unit": np.tile(HourlyTargets.units, len(n) // _WIDTH),
        "n_valid": n.astype(np.int16),
        "reference_abs_sum": np.abs(y).sum(1),
        "absolute_error_sum": absolute.sum(1),
        "squared_error_sum": np.square(error).sum(1),
        "absolute_error_max": absolute.max(1),
    }

    def moments(label: str, x: np.ndarray, other_label: str, other: np.ndarray) -> np.ndarray:
        total = x.sum(1)
        out[label + "_sum"] = total
        for op, extreme, fill in (("min", np.argmin, np.inf), ("max", np.argmax, -np.inf)):
            indices = extreme(x if complete else np.where(valid, x, fill), axis=1)
            out[f"{label}_{op}"] = x[rows, indices]
            out[f"{label}_{op}_hour"] = pd.array(
                np.where(n > 0, indices + 1, np.nan), dtype="Int16"
            )
            out[f"{other_label}_at_{label}_{op}"] = other[rows, indices]
        centered = x - (total / np.maximum(n, 1))[:, None]
        if not complete:
            centered[~valid] = 0
        centered[out[label + "_min"] == out[label + "_max"]] = 0
        out[label + "_m2"] = np.square(centered).sum(1)
        return centered

    dy = moments("reference", y, "prediction", p)
    dp = moments("prediction", p, "reference", y)
    out["cross_m2"] = (dy * dp).sum(1)
    for field, x, grid in (
        ("reference", y, _PERCENTILES),
        ("prediction", p, _PERCENTILES),
        ("absolute_error", absolute, _ERROR_PERCENTILES),
    ):
        values = _percentiles(x, grid, n, valid)
        for level, column in zip(grid, values.T, strict=True):
            out[f"{field}_p{level:02d}"] = column
    data = pd.DataFrame(out)
    if (n == 0).any():
        data.loc[n == 0, data.columns.difference(["target", "unit", "n_valid"])] = np.nan
    return data


def _block(
    pairs: pd.DataFrame,
    reference: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    inferred_zero: np.ndarray | None,
) -> pd.DataFrame:
    start, end = pairs.start.to_numpy(), pairs.end.to_numpy()
    paired = start >= 0
    source = start[paired]
    ok = valid[end]
    ok[paired] &= valid[source]

    def series(values: np.ndarray) -> np.ndarray:
        # Subtract in float64 before computing any statistics of the difference.
        result = values[end].astype(np.float64, copy=False)
        if source.size:
            result[paired] -= values[source]
        return np.ascontiguousarray(result.transpose(0, 2, 1)).reshape(-1, _HOURS)

    rows = _summarize(
        series(reference), series(prediction), ok.transpose(0, 2, 1).reshape(-1, _HOURS)
    )
    if inferred_zero is None:
        rows["uses_inferred_zero"] = False
    else:
        used = inferred_zero[end]
        used[paired] |= inferred_zero[source]
        rows["uses_inferred_zero"] = (used & ok).any(axis=1).ravel()
    return rows


def summarize_years(
    cases: pd.DataFrame,
    reference: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    *,
    inferred_zero: np.ndarray | None = None,
) -> pd.DataFrame:
    """Summarize one model's recorded years and the available within-dwelling contrasts.

    Supply release case metadata indexed by case_id and CPU arrays of shape
    [cases, 8760, 7] in that order, using HourlyTargets names and physical units.
    Use complete dwelling panels per batch when all nine contrasts are wanted.
    A subset emits its own annual rows and only the differences it can identify.
    Inputs may use raw or derived references. For derived values, pass the already
    applied inferred_zero mask to mark affected statistics.

    Each row is one case or difference and one target. Contrast signs are destination
    (case_id) minus origin (from_case_id), matching local calendar hours valid at both
    endpoints. Hour ends range from 1 to 8760, ties select the first. Empty support
    has n_valid=0 and missing statistics. Percentiles use linear interpolation and
    float32 storage. Moments and sums use float64. Numeric workspace is bounded to
    16 sets of seven series in addition to input and output storage.
    """
    shape = (len(cases), _HOURS, _WIDTH)
    if not len(cases) or any(x.shape != shape for x in (reference, prediction, valid)):
        raise ValueError(f"Expected nonempty annual arrays with shape {shape}")
    if valid.dtype != np.bool_:
        raise ValueError("Expected a boolean validity mask")
    if inferred_zero is not None and (
        inferred_zero.shape != shape or inferred_zero.dtype != np.bool_
    ):
        raise ValueError("Expected a boolean mask of valid inferred zeros")
    for offset in range(0, len(cases), _BLOCK):
        part = slice(offset, offset + _BLOCK)
        if np.any(valid[part] & ~np.isfinite(reference[part])):
            raise ValueError("Nonfinite value on reference support")
        if not np.isfinite(prediction[part]).all():
            raise ValueError("Nonfinite prediction")
        if inferred_zero is not None and np.any(
            inferred_zero[part] & (~valid[part] | (reference[part] != 0))
        ):
            raise ValueError("Inferred zeros must be valid and zero")

    pairs = _pairs(cases)
    parts = [
        _block(pairs.iloc[offset : offset + _BLOCK], reference, prediction, valid, inferred_zero)
        for offset in range(0, len(pairs), _BLOCK)
    ]
    result = pd.concat(parts, ignore_index=True)
    end = pairs.end.to_numpy()
    case_ids = cases.index.to_numpy(dtype=object)
    origins = case_ids[pairs.start.to_numpy()]
    origins[pairs.start.to_numpy() < 0] = None
    for label, values in (
        ("kind", pairs.kind.to_numpy()),
        ("from_case_id", origins),
        ("case_id", case_ids[end]),
        ("location", cases.construction_amy_id.to_numpy()[end]),
        ("period", cases.period.to_numpy()[end]),
        ("state_kind", cases.state_kind.to_numpy()[end]),
    ):
        result[label] = pd.array(np.repeat(values, _WIDTH), dtype="string")
    return result
