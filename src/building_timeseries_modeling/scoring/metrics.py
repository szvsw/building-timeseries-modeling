"""Pooled metrics from per-series statistics. All reductions use float64."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..evaluation import HourlyTargets
from .panel import Panel
from .specification import Analysis


@dataclass
class Observations:
    """Each row represents a set of matched hours or one scalar comparison."""

    count: np.ndarray
    mean: np.ndarray
    m2: np.ndarray
    absolute: np.ndarray
    squared: np.ndarray
    signed: np.ndarray
    inferred: np.ndarray
    unit: str


def observations(
    panel: Panel, values: dict[str, np.ndarray], rows: np.ndarray, target: int, quantity: str
) -> Observations:
    """Make a target's observations without combining different years or homes."""
    unit = HourlyTargets.units[target]
    n = values["n_valid"][rows, target]
    inferred = values["uses_inferred_zero"][rows, target]
    y = values["reference_sum"][rows, target]
    p = values["prediction_sum"][rows, target]
    if quantity == "hourly":
        return Observations(
            n,
            y / np.maximum(n, 1),
            values["reference_m2"][rows, target],
            values["absolute_error_sum"][rows, target],
            values["squared_error_sum"][rows, target],
            p - y,
            inferred,
            unit,
        )
    complete = n == 8760
    if quantity == "annual":
        if unit == "degC":
            y, p = y / 8760, p / 8760
        else:
            unit = "kWh"
    elif quantity == "peak_change":
        a, b = panel.start[rows], panel.end[rows]
        complete &= (values["n_valid"][a, target] == 8760) & (values["n_valid"][b, target] == 8760)
        y = values["reference_max"][b, target] - values["reference_max"][a, target]
        p = values["prediction_max"][b, target] - values["prediction_max"][a, target]
    else:
        field = {"maximum": "max", "minimum": "min"}[quantity]
        y = values["reference_" + field][rows, target]
        p = values["prediction_" + field][rows, target]
    e = p - y
    return Observations(
        complete.astype(np.int16), y, np.zeros_like(y), np.abs(e), e * e, e, inferred, unit
    )


def _normalize(weights: np.ndarray, counts: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Give each represented stratum unit total mass."""
    return weights / np.bincount(strata, weights=weights * counts)[strata]


def _metrics(obs: Observations, mask: np.ndarray, w: np.ndarray) -> dict[str, float | None]:
    # w is a weight per observation. Retain between-series variation, including
    # when the input is a single dwelling-level value with zero within-series M2.
    mean = obs.mean[mask]
    mass = w * obs.count[mask]
    offset = mean - mean[0]
    variance = np.sum(w * obs.m2[mask] + mass * (offset - np.sum(mass * offset)) ** 2)
    mse = np.sum(w * obs.squared[mask])
    if not np.isfinite(mse) or not np.isfinite(variance) or mse < 0 or variance < 0:
        raise ValueError("Invalid matched moments")
    result = dict(
        mae=np.sum(w * obs.absolute[mask]),
        rmse=np.sqrt(mse),
        r2=1 - mse / variance if variance > 0 else None,
        bias=np.sum(w * obs.signed[mask]),
    )
    if not all(np.isfinite(v) for v in result.values() if v is not None):
        raise ValueError("Nonfinite matched statistics")
    return result


def weights(
    n: np.ndarray,
    homes: np.ndarray,
    current: np.ndarray,
    zones: np.ndarray,
    analysis: Analysis,
    *,
    distribution: bool = False,
):
    """Rebuild weights on the defined support of each reported statistic."""
    modes = analysis.distribution_weights if distribution else analysis.weighting
    if not len(n):
        for mode in modes:
            yield mode, np.empty(0), None
        return
    bucket = (
        current.astype(np.intp)
        if analysis.period_balance == "current_future"
        else np.zeros(len(n), dtype=np.intp)
    )
    w = np.ones(len(n))
    if distribution or analysis.quantity != "hourly":
        # Average eligible scalar observations within each dwelling first.
        w = _normalize(w, n, homes * 2 + bucket)
    for weighting in modes:
        weight = w
        if weighting == "equal_climate_zone":
            weight = _normalize(weight, n, zones * 2 + bucket)
        weight = _normalize(weight, n, bucket)
        weight /= np.sum(weight * n)
        yield weighting, weight, float(np.sum((weight * n)[current]))


@dataclass
class Group:
    """One target and group, after all population, pairing and validity filters."""

    obs: Observations
    positions: np.ndarray
    panel_rows: np.ndarray
    homes: np.ndarray
    current: np.ndarray
    zones: np.ndarray

    def pooled(self, analysis: Analysis):
        n = self.obs.count[self.positions]
        for mode, weight, share in weights(n, self.homes, self.current, self.zones, analysis):
            metrics = _metrics(self.obs, self.positions, weight) if len(n) else {}
            yield dict(
                weighting=mode,
                current_weight=share,
                **{k: metrics.get(k) for k in analysis.metrics},
            )


def evaluate(panel: Panel, values: dict[str, np.ndarray], analysis: Analysis):
    """Report denominators even for an assigned group with zero usable records."""
    rows = panel.indices(analysis.series)
    cases = panel.cases
    cols = list(
        dict.fromkeys(
            ["period", "state_kind", "_building", "_full", "climate_zone", *analysis.group_by]
        )
    )
    if analysis.population != "all_available":
        cols.append("severe_home")
    if missing := set(cols).difference(cases.columns):
        raise ValueError(f"Missing population/grouping fields: {sorted(missing)}")
    frame = cases[cols].iloc[panel.end[rows]]
    keep = (frame.period.isin(analysis.periods) & frame.state_kind.isin(analysis.states)).to_numpy()
    frame = frame.loc[keep]
    rows = rows[keep]
    if not len(rows):
        return
    groups = {(): np.arange(len(rows))}
    if analysis.group_by:
        groups = frame.groupby(analysis.group_by, dropna=False, observed=True).indices
    severe = np.zeros(len(rows), dtype=bool)
    if analysis.population != "all_available":
        severe = frame.severe_home.to_numpy(dtype=bool)
    full = frame._full.to_numpy(dtype=bool)
    current = frame.period.eq("current").to_numpy(dtype=bool)
    homes = frame._building.to_numpy(dtype=np.intp)
    zones = pd.factorize(frame.climate_zone)[0]
    ready = panel.ready[rows]
    excluded = ready & severe
    incomplete = ready & ~severe & ~full & (analysis.population == "complete_panel")
    eligible = ready & ~excluded & ~incomplete
    targets = HourlyTargets.names if analysis.targets == "all" else analysis.targets
    for target in targets:
        obs = observations(
            panel, values, rows, HourlyTargets.names.index(target), analysis.quantity
        )
        valid = eligible & (obs.count > 0)
        for key, index in groups.items():
            labels = key if isinstance(key, tuple) else (key,)
            group = dict(zip(analysis.group_by, labels, strict=True))
            chosen = valid[index]
            selection = index[chosen]
            counts = dict(
                target=target,
                unit=obs.unit,
                **group,
                n_dwellings=len(pd.unique(homes[selection])),
                n_series=len(selection),
                n_observations=int(obs.count[selection].sum()),
                n_zones=len(pd.unique(zones[selection])),
            )
            coverage = dict(
                **counts,
                n_predictions=len(index),
                n_available=int(ready[index].sum()),
                n_unavailable=int((~ready[index]).sum()),
                n_quarantined=int(excluded[index].sum()),
                n_incomplete_panel=int(incomplete[index].sum()),
                n_invalid_target=int(eligible[index].sum() - len(selection)),
                n_inferred_zero=int(obs.inferred[selection].sum()),
            )
            sample = Group(
                obs,
                selection,
                rows[selection],
                homes[selection],
                current[selection],
                zones[selection],
            )
            yield coverage, counts, sample
