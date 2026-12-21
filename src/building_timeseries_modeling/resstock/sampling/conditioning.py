"""Bounded sparse variable elimination, compiled once into direct Torch draws.

Only evidence ancestors participate. Sparse joins preserve deterministic
geographic mappings without constructing their Cartesian products. Restricted
factors retain likelihoods: never renormalize individual rows before elimination.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from .tables import CompiledTable, from_entries

if TYPE_CHECKING:
    from .sampler import Sampler

WEIGHT = "weight"


@dataclass(frozen=True)
class ConditioningReport:
    evidence_nodes: tuple[str, ...]
    elimination_order: tuple[str, ...]
    peak_factor_entries: int
    retained_entries: int
    log_evidence_probability: float

    @property
    def evidence_probability(self) -> float:
        return math.exp(self.log_evidence_probability)


class ConditioningSizeExceeded(ValueError):
    """Exact compilation exceeded its explicit sparse-entry budget."""


class EmptySupport(ValueError):
    """No positive joint probability for the requested evidence."""


@dataclass
class _Factor:
    scope: tuple[str, ...]
    frame: pd.DataFrame


def _check_size(entries: int, limit: int) -> None:
    if entries > limit:
        raise ConditioningSizeExceeded(
            f"Exact conditioning needs {entries:,} sparse entries (limit {limit:,}); "
            "increase the explicit limit or use rejection_sample with a candidate budget"
        )


def _check_support(frame: pd.DataFrame) -> None:
    if frame.empty or not (frame[WEIGHT] > 0).any():
        raise EmptySupport("Evidence has zero probability in these tables")


def _keys(frame: pd.DataFrame, parents: tuple[str, ...], radices: tuple[int, ...]) -> np.ndarray:
    keys = np.zeros(len(frame), dtype=np.int64)
    for parent, radix in zip(parents, radices, strict=True):
        keys = keys * radix + frame[parent].to_numpy(dtype=np.int64)
    return keys


def _factor(
    table: CompiledTable,
    fixed: set[str],
    domains: dict[str, np.ndarray],
    limit: int,
    joint: _Factor | None = None,
) -> _Factor:
    table = table.to("cpu")
    offsets = table.offsets.numpy()
    cdf = table.cdf.numpy()
    # Filter dependency rows before expanding their possible outcomes. With a
    # known PUMA, only a tiny fraction of a national table is relevant.
    keys = table.keys.numpy()
    parents = {}
    eligible = np.ones(len(keys), dtype=bool)
    if joint is not None and table.parents:
        # A joint carries the actual parent combinations. Filtering only on
        # marginal domains would admit many unrelated rows in a mixed stock.
        eligible &= np.isin(keys, _keys(joint.frame, table.parents, table.radices))
    for parent, radix in reversed(tuple(zip(table.parents, table.radices, strict=True))):
        keys, labels = np.divmod(keys, radix)
        if parent in domains:
            eligible &= np.isin(labels, domains[parent])
        if parent not in fixed:
            parents[parent] = labels

    rows = np.flatnonzero(eligible)
    lengths = offsets[rows + 1] - offsets[rows]
    # Map contiguous output positions back to the original sparse CDF entries.
    starts = np.cumsum(lengths) - lengths
    entries = np.arange(lengths.sum()) + np.repeat(offsets[rows] - starts, lengths)
    weights = np.diff(cdf[entries], prepend=0)
    weights[starts] = cdf[offsets[rows]]
    columns = {name: np.repeat(labels[rows], lengths) for name, labels in parents.items()}
    columns[table.name] = table.options.numpy()[entries]
    keep = weights > 0
    if table.name in domains:
        keep &= np.isin(columns[table.name], domains[table.name])
    _check_size(int(keep.sum()), limit)
    scope = tuple(name for name in (*table.parents, table.name) if name not in fixed)
    frame = pd.DataFrame({name: columns[name][keep] for name in scope} | {WEIGHT: weights[keep]})
    _check_support(frame)
    return _Factor(scope, frame)


def _prune(factors: list[_Factor]) -> None:
    """Propagate zero support through shared domains before multiplying factors."""
    changed = True
    while changed:
        changed = False
        domains: dict[str, np.ndarray] = {}
        for factor in factors:
            for name in factor.scope:
                values = np.unique(factor.frame[name].to_numpy(dtype=np.int64))
                domains[name] = np.intersect1d(domains[name], values) if name in domains else values
        for factor in factors:
            keep = np.ones(len(factor.frame), dtype=bool)
            for name in factor.scope:
                keep &= np.isin(factor.frame[name].to_numpy(dtype=np.int64), domains[name])
            if not keep.all():
                factor.frame = factor.frame.loc[keep].reset_index(drop=True)
                _check_support(factor.frame)
                changed = True


def _multiply(left: _Factor, right: _Factor, limit: int) -> _Factor:
    common = [name for name in left.scope if name in right.scope]
    if common:
        # Count a potentially large join before allocating its expanded rows.
        a = cast(pd.Series, left.frame.groupby(common, sort=False).size()).rename("a").reset_index()
        b = (
            cast(pd.Series, right.frame.groupby(common, sort=False).size())
            .rename("b")
            .reset_index()
        )
        sizes = a.merge(b, on=common)
        entries = int((sizes["a"] * sizes["b"]).sum())
        _check_size(entries, limit)
        frame = left.frame.merge(right.frame, on=common, suffixes=("_a", "_b"))
    else:
        _check_size(len(left.frame) * len(right.frame), limit)
        frame = left.frame.merge(right.frame, how="cross", suffixes=("_a", "_b"))
    frame[WEIGHT] = frame.pop(WEIGHT + "_a") * frame.pop(WEIGHT + "_b")
    frame = frame.loc[frame[WEIGHT] > 0]
    _check_support(frame)
    return _Factor(tuple(dict.fromkeys((*left.scope, *right.scope))), frame)


def _draw_table(name: str, factor: _Factor, cardinalities: dict[str, int]) -> CompiledTable:
    parents = tuple(parent for parent in factor.scope if parent != name)
    radices = tuple(cardinalities[parent] for parent in parents)
    if math.prod(radices) > np.iinfo(np.int64).max:
        raise ConditioningSizeExceeded("Posterior dependency index exceeds int64 capacity")
    keys = _keys(factor.frame, parents, radices)
    return from_entries(
        name,
        parents,
        radices,
        keys,
        factor.frame[name].to_numpy(dtype=np.int64),
        factor.frame[WEIGHT].to_numpy(dtype=np.float64),
    )


def ancestors(sampler: Sampler, evidence: Iterable[str]) -> tuple[str, ...]:
    """Required variables in draw order, including the observations themselves."""
    needed = set(evidence)
    for name, table in reversed(sampler._tables.items()):
        if name in needed:
            needed.update(table.parents)
    return tuple(name for name in sampler._tables if name in needed)


def inventory_joint(sampler: Sampler, observations: pd.DataFrame, *, limit: int) -> _Factor | None:
    """Share one small joint distribution across rows with the same observed fields.

    Extend in topological order, retaining the last prefix that reached an
    observation. Every retained variable has all its parents. Restricting the
    domains to labels present in this group is safe since we ultimately index
    the joint by the exact observed tuple. Normalize only after that lookup.
    """
    domains: dict[str, np.ndarray] = {
        name: np.unique(observations[name].to_numpy()) for name in observations
    }
    # Visit each observation's ancestors just in time. For instance, a later
    # floor-area observation must not expand income before we narrow vintage.
    order = dict.fromkeys(
        name
        for field in sampler._tables
        if field in observations
        for name in ancestors(sampler, [field])
    )
    joint = result = None
    bound: list[str] = []
    for name in order:
        table = sampler._tables[name]
        try:
            factor = _factor(table, set(), domains, limit, joint)
            joint = factor if joint is None else _multiply(joint, factor, limit)
        except ConditioningSizeExceeded:
            break
        if name in observations:
            bound.append(name)
            if len(bound) > 1:
                # Restrict to observed combinations, not their Cartesian product.
                # Repeated buildings must never change their profile's likelihood.
                wanted = observations.reindex(columns=bound).drop_duplicates()
                joint.frame = joint.frame.merge(wanted, on=bound)
                _check_support(joint.frame)
            result = joint
    return result


def compile_condition(
    sampler: Sampler,
    known: dict[str, tuple[int, ...]],
    *,
    max_factor_entries: int,
    max_total_entries: int,
) -> tuple[dict[str, CompiledTable], ConditioningReport]:
    if max_factor_entries <= 0 or max_total_entries <= 0:
        raise ValueError("Conditioning entry budgets must be positive")
    order = ancestors(sampler, known)
    factors: list[_Factor] = []
    peak = 0
    fixed = {name for name, codes in known.items() if len(codes) == 1}
    domains = {name: np.asarray(codes) for name, codes in known.items()}
    for name in order:
        # Propagate support as we read tables, before applying the sparse
        # budgets. For example, a known county can rule out most PUMAs before
        # materializing the national income factor. Keep the original weights.
        factor = _factor(sampler._tables[name], fixed, domains, max_factor_entries)
        for variable in factor.scope:
            domains[variable] = np.unique(factor.frame[variable].to_numpy(dtype=np.int64))
        peak = max(peak, len(factor.frame))
        _check_size(sum(len(f.frame) for f in factors) + len(factor.frame), max_total_entries)
        factors.append(factor)
    _prune(factors)
    pending = set().union(*(set(f.scope) for f in factors))
    cardinalities = {spec.name: len(spec.categories) for spec in sampler.categories}
    buckets: list[CompiledTable] = []
    retained = 0
    log_scale = 0.0
    while pending:
        domain_sizes = {
            name: min(len(np.unique(f.frame[name].to_numpy())) for f in factors if name in f.scope)
            for name in pending
        }

        costs = {}
        for name in pending:
            neighbors = {p for f in factors if name in f.scope for p in f.scope}
            costs[name] = (math.prod(domain_sizes[p] for p in neighbors), order.index(name))
        # Dense domain estimates can badly mis-rank deterministic geography.
        # If a proposed join is too large, try the other elimination variables
        # before declaring that the explicit compilation budget is insufficient.
        failure: ConditioningSizeExceeded | None = None
        for name in sorted(pending, key=costs.__getitem__):
            selected = sorted((f for f in factors if name in f.scope), key=lambda f: len(f.frame))
            remaining = [f for f in factors if name not in f.scope]
            joint = selected[0]
            try:
                for factor in selected[1:]:
                    joint = _multiply(joint, factor, max_factor_entries)
                    peak = max(peak, len(joint.frame))
                    _check_size(
                        retained + len(joint.frame) + sum(len(f.frame) for f in remaining),
                        max_total_entries,
                    )
            except ConditioningSizeExceeded as error:
                failure = error
                continue
            break
        else:
            assert failure is not None
            raise failure
        factors = remaining
        peak = max(peak, len(joint.frame))
        # Whole-factor scaling preserves the posterior and evidence likelihood.
        maximum = float(joint.frame[WEIGHT].max())
        log_scale += math.log(maximum)
        joint.frame[WEIGHT] /= maximum
        retained += len(joint.frame)
        _check_size(retained + sum(len(f.frame) for f in factors), max_total_entries)
        buckets.append(_draw_table(name, joint, cardinalities).to(sampler.device))
        others = tuple(p for p in joint.scope if p != name)
        if others:
            reduced = cast(
                pd.DataFrame,
                joint.frame.groupby(list(others), sort=False, as_index=False)[WEIGHT].sum(),
            )
        else:
            reduced = pd.DataFrame({WEIGHT: [joint.frame[WEIGHT].sum()]})
        factors.append(_Factor(others, reduced))
        pending.remove(name)
    log_probability = log_scale + sum(math.log(float(f.frame[WEIGHT].iloc[0])) for f in factors)
    tables = {}
    for name, codes in known.items():
        if len(codes) == 1:
            tables[name] = from_entries(
                name,
                (),
                (),
                np.array([0], dtype=np.int64),
                np.array(codes, dtype=np.int64),
                np.ones(1),
            ).to(sampler.device)
    tables.update({table.name: table for table in reversed(buckets)})
    tables.update({name: table for name, table in sampler._tables.items() if name not in order})
    return tables, ConditioningReport(
        order, tuple(t.name for t in buckets), peak, retained, log_probability
    )
