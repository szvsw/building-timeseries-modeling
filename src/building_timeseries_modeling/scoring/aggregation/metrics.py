"""Coincident net demand in kW. Each row is a draw of dwellings on one local clock."""

from collections.abc import Iterator

import numpy as np
import pandas as pd

from ..hourly.metrics import _errors, _ratio, duration_distance

METRICS = {
    "hourly": ("mae", "rmse", "r2", "bias", "wape"),
    "annual_peak": ("absolute_error", "relative_error", "error_at_reference_peak"),
    "daily_peak": ("mae", "rmse", "r2", "bias", "timing_mae"),
    "duration": ("wasserstein_1",),
    "annual_energy": ("absolute_error", "bias"),
}


def nested_sums(
    series: np.ndarray, orders: np.ndarray, sizes: list[int]
) -> Iterator[tuple[int, np.ndarray]]:
    """Extend each draw's sum one prefix at a time. Sum [home, hour] kW in float64."""
    if not sizes or sizes[0] < 1 or sizes != sorted(set(sizes)):
        raise ValueError("Expected distinct increasing positive group sizes")
    if series.ndim != 2 or orders.ndim != 2 or not len(orders) or orders.shape[1] < sizes[-1]:
        raise ValueError("Expected [home, hour] series and [draw, rank] orders")
    indices = orders[:, : sizes[-1]]
    if (
        not np.issubdtype(indices.dtype, np.integer)
        or np.any((indices < 0) | (indices >= len(series)))
        or np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0)
    ):
        raise ValueError("Each draw needs distinct in-range dwelling row indices")
    total = np.zeros((len(orders), series.shape[1]), dtype=np.float64)
    start = 0
    for size in sizes:
        for draw, extra in enumerate(indices[:, start:size]):
            total[draw] += series[extra].sum(axis=0, dtype=np.float64)
        yield size, total.copy()
        start = size


def _scores(y: np.ndarray, p: np.ndarray, prefix: str, metrics: list[str]) -> dict[str, np.ndarray]:
    """Each draw has its own reference variance, including for daily peak errors."""
    e = p - y
    absolute = np.abs(e).sum(axis=1)
    # Subtract the first value to preserve zero variance on constant series.
    centered = y - y[:, :1]
    centered -= centered.mean(axis=1, keepdims=True)
    values = _errors(
        np.full(len(y), y.shape[1]),
        absolute,
        np.square(e).sum(axis=1),
        e.sum(axis=1),
        np.square(centered).sum(axis=1),
    )
    result = {}
    for key in metrics:
        if key == "wape":
            result["hourly_wape_pct"] = 100 * _ratio(absolute, np.abs(y).sum(axis=1))
        elif key in values:
            unit = "" if key == "r2" else "_kw"
            result[f"{prefix}_{key}{unit}"] = values[key]
    return result


def _peaks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep tied maxima for magnitude. Only a unique peak identifies an hour end."""
    peak = x.max(axis=-1)
    unique = (x == peak[..., None]).sum(axis=-1) == 1
    hour = np.where(unique, x.argmax(axis=-1) + 1, np.nan)
    return peak, hour


def measure(
    y: np.ndarray, p: np.ndarray, size: int, analyses: dict[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Score complete [draw, 8760] power sums. Optional daily rows are draw-major."""
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    if size < 1 or y.ndim != 2 or y.shape[1] != 8760 or y.shape != p.shape:
        raise ValueError("Expected a positive group size and matching full years")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Coincident groups require complete finite profiles")
    results = {}
    daily = None
    if selected := analyses.get("hourly"):
        results.update(_scores(y, p, "hourly", selected))
    if selected := analyses.get("annual_peak"):
        ref, hr = _peaks(y)
        pred, hp = _peaks(p)
        results.update(
            reference_peak_kw=ref,
            prediction_peak_kw=pred,
            reference_peak_hour=hr,
            prediction_peak_hour=hp,
            peak_bias_kw=pred - ref,
        )
        if "absolute_error" in selected:
            results["peak_absolute_error_kw"] = np.abs(pred - ref)
        if "relative_error" in selected:
            results["peak_ape_pct"] = 100 * _ratio(np.abs(pred - ref), ref)
        if "error_at_reference_peak" in selected:
            at_peak = p[np.arange(len(p)), y.argmax(axis=1)]
            results["error_at_reference_peak_kw"] = np.where(np.isfinite(hr), at_peak - ref, np.nan)
    if selected := analyses.get("daily_peak"):
        ref, hr = _peaks(y.reshape(-1, 365, 24))
        pred, hp = _peaks(p.reshape(-1, 365, 24))
        results.update(_scores(ref, pred, "daily", selected))
        if "timing_mae" in selected:
            gap = np.abs(hp - hr)
            count = np.isfinite(gap).sum(axis=1)
            results["daily_n_timed"] = count
            results["daily_timing_mae_hours"] = _ratio(np.nansum(gap, axis=1), count)
        daily = pd.DataFrame(
            dict(
                day=np.tile(np.arange(1, 366, dtype=np.int16), len(y)),
                reference_kw=ref.ravel(),
                prediction_kw=pred.ravel(),
                reference_hour=hr.ravel(),
                prediction_hour=hp.ravel(),
            )
        )
    if analyses.get("duration"):
        results["w1_kw"] = duration_distance(y, p, np.ones(y.shape, dtype=bool))
    if selected := analyses.get("annual_energy"):
        ref, pred = y.sum(axis=1), p.sum(axis=1)
        results.update(reference_energy_kwh=ref, prediction_energy_kwh=pred)
        if "absolute_error" in selected:
            results["energy_absolute_error_kwh"] = np.abs(pred - ref)
        if "bias" in selected:
            results["energy_bias_kwh"] = pred - ref

    for name, value in list(results.items()):
        if name.endswith("_kw") and name not in {"reference_peak_kw", "prediction_peak_kw"}:
            results[name.removesuffix("_kw") + "_w_per_home"] = 1000 * value / size
    return pd.DataFrame(results), daily
