"""Float64 operations on [dwelling-year, local hour] arrays for a single target."""

import numpy as np
import pandas as pd

from building_timeseries_modeling.scoring import Histogram


def _ratio(x, n):
    return np.divide(x, n, out=np.full(np.shape(n), np.nan), where=n > 0)


def _errors(n, absolute, squared, signed, m2):
    return dict(
        mae=_ratio(absolute, n),
        rmse=np.sqrt(_ratio(squared, n)),
        bias=_ratio(signed, n),
        r2=1 - _ratio(squared, m2),
    )


def daily_peaks(
    y: np.ndarray, p: np.ndarray, valid: np.ndarray, *, at_reference_hour: bool = False
) -> pd.DataFrame:
    """Compare daily maxima or score the prediction at the unique reference peak hour.

    Only complete local days count. Independent maxima allow ties for magnitude
    and require unique peaks for timing. At the reference hour only the reference
    peak must be unique. There is no timing measurement on this second panel.
    """
    if y.ndim != 2 or y.shape[1] % 24 or p.shape != y.shape or valid.shape != y.shape:
        raise ValueError("Expected matching whole days starting at local midnight")
    shape = (len(y), -1, 24)
    ok = valid.reshape(shape).all(axis=-1)

    def peaks(a):
        days = a.reshape(shape)
        peak = days.max(axis=-1)
        unique = (days == peak[..., None]).sum(axis=-1) == 1
        return np.where(ok, peak, 0.0), days.argmax(axis=-1), unique

    ref, hr, ur = peaks(y)
    if at_reference_hour:
        ok &= ur
        ref = np.where(ok, ref, 0.0)
        at_peak = np.take_along_axis(p.reshape(shape), hr[..., None], axis=-1)[..., 0]
        pred = np.where(ok, at_peak, 0.0)
        timing = n_timed = np.zeros(len(y), dtype=np.int64)
    else:
        pred, hp, up = peaks(p)
        timed = ok & ur & up
        timing = np.where(timed, np.abs(hp - hr), 0).sum(axis=1)
        n_timed = timed.sum(axis=1)
    n = ok.sum(axis=1)
    diff = pred - ref
    mae_sum = np.abs(diff).sum(axis=1)
    sse = np.square(diff).sum(axis=1)
    signed = diff.sum(axis=1)
    base = ref[np.arange(len(y)), ok.argmax(axis=1)]
    mean = base + np.where(ok, ref - base[:, None], 0).sum(axis=1) / np.maximum(n, 1)
    m2 = np.where(ok, (ref - mean[:, None]) ** 2, 0).sum(axis=1)
    med = np.full(len(y), np.nan)
    keep = n > 0
    med[keep] = np.nanmedian(np.where(ok[keep], np.abs(diff[keep]), np.nan), axis=1)
    return pd.DataFrame(
        dict(
            n_days=n,
            n_timed=n_timed,
            timing_mae_hours=_ratio(timing, n_timed),
            median_abs_error=med,
            **_errors(n, mae_sum, sse, signed, m2),
            reference_mean=np.where(keep, mean, np.nan),
            reference_m2=m2,
            absolute_sum=mae_sum,
            squared_sum=sse,
            signed_sum=signed,
            timing_sum=timing,
        )
    )


def pool_peaks(rows: pd.DataFrame) -> dict:
    """Combine daily errors over all days, including between-dwelling peak variation."""
    active = rows.loc[rows.n_days > 0]
    n = int(active.n_days.sum())
    timed = int(active.n_timed.sum())
    median, mean, m2 = np.nan, np.nan, 0.0
    if n:
        # Center first to preserve exactly zero variance on constant references.
        offset = active.reference_mean - active.reference_mean.iloc[0]
        center = (offset * active.n_days).sum() / n
        mean = active.reference_mean.iloc[0] + center
        m2 = (active.reference_m2 + (offset - center) ** 2 * active.n_days).sum()
        median = np.quantile(active.median_abs_error, 0.5, method="inverted_cdf")
    errors = _errors(n, rows.absolute_sum.sum(), rows.squared_sum.sum(), rows.signed_sum.sum(), m2)
    return dict(
        n_series=len(rows),
        n_defined=len(active),
        n_days=n,
        n_timed=timed,
        timing_mae_hours=float(_ratio(rows.timing_sum.sum(), timed)),
        median_abs_error=median,
        reference_mean=mean,
        **{k: float(v) for k, v in errors.items()},
    )


def duration_distance(y: np.ndarray, p: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Empirical W1 for equally weighted matched hours, in the original physical units."""
    if valid.all():
        return np.abs(np.sort(p, axis=1) - np.sort(y, axis=1)).mean(axis=1)

    # The same number of invalid hours sorts to the end of both arrays.
    def sorted_valid(x):
        return np.sort(np.where(valid, x, np.nan), axis=1)

    delta = np.abs(sorted_valid(p) - sorted_valid(y))
    return _ratio(np.nansum(delta, axis=1), valid.sum(axis=1))


def counts(error: np.ndarray, bins: Histogram) -> np.ndarray:
    """Underflow, regular bins including the final right edge, overflow."""
    edges = np.linspace(bins.minimum, bins.maximum, bins.bins + 1)
    return np.r_[
        (error < edges[0]).sum(), np.histogram(error, bins=edges)[0], (error > edges[-1]).sum()
    ]


def histogram(values: np.ndarray, bins: Histogram) -> pd.DataFrame:
    edges = np.linspace(bins.minimum, bins.maximum, bins.bins + 1)
    total = values.sum()
    return pd.DataFrame(
        dict(
            bin_index=np.arange(-1, bins.bins + 1),
            bin_kind=["underflow", *(["regular"] * bins.bins), "overflow"],
            left=np.r_[-np.inf, edges],
            right=np.r_[edges, np.inf],
            count=values,
            n_hours=total,
            mass=values / total if total else np.nan,
        )
    )


def degree_hours(x: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    """One-hour means above a dry-bulb threshold. Require the entire window."""
    return np.where(valid.all(axis=1), np.maximum(x - threshold, 0).sum(axis=1), np.nan)
