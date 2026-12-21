"""Independent posterior draws for buildings with different known attributes."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pd
import torch

from .conditioning import EmptySupport
from .plan import BATCH_SIZE, InventoryPlan
from .tables import source_name

if TYPE_CHECKING:
    from .sampler import SampleBatch, Sampler


class InventorySampler:
    """A fixed inventory of observed buildings, created by ``sampler.condition(frame)``.

    Each row has a unique building ID in the index. Missing cells leave the
    attribute unconstrained. Use string option labels, including for numbers
    such as "3" and the literal ResStock option "None".
    """

    def __init__(
        self,
        sampler: Sampler,
        known: pd.DataFrame,
        *,
        max_factor_entries: int,
        max_total_entries: int,
    ):
        if not len(known):
            raise ValueError("Provide at least one building")
        if (
            isinstance(known.index, pd.MultiIndex)
            or not known.index.is_unique
            or known.index.hasnans
        ):
            raise ValueError("Use a single index of unique, nonmissing building IDs")
        if max_factor_entries <= 0 or max_total_entries <= 0:
            raise ValueError("Conditioning entry budgets must be positive")
        self.building_ids = known.index.copy()
        self._sampler = sampler
        self._max_factor_entries = max_factor_entries
        self._max_total_entries = max_total_entries

        # Encode once per column. The -1 missing code stays in the grouping
        # keys so that different sets of observed attributes remain distinct.
        self._labels = {spec.name: spec.categories for spec in sampler.categories}
        columns = {}
        seen = set()
        for field, values in known.items():
            if not isinstance(field, str):
                raise ValueError(f"Expected a characteristic name, got {field!r}")
            name = source_name(field)
            if name not in self._labels or name in seen:
                raise ValueError(f"Unknown or duplicate evidence field: {field}")
            seen.add(name)
            try:
                codes = pd.Categorical(values, categories=self._labels[name]).codes
            except TypeError as error:
                raise ValueError(f"Use string labels or missing values for {field}") from error
            invalid = (codes < 0) & values.notna().to_numpy()
            if invalid.any():
                row = int(np.flatnonzero(invalid)[0])
                raise ValueError(
                    f"Invalid label {values.iloc[row]!r} for {field} at building "
                    f"{known.index[row]}. Use string option labels or missing values."
                )
            if name in sampler._required:
                label = sampler._required[name]
                wrong = (codes >= 0) & (codes != self._labels[name].index(label))
                if wrong.any():
                    row = int(np.flatnonzero(wrong)[0])
                    raise ValueError(
                        f'Expected "{label}" for {field} at building {known.index[row]}'
                    )
                # Already included in every posterior, including missing cells.
                continue
            columns[name] = codes
        self._evidence = pd.DataFrame(columns, index=pd.RangeIndex(len(known)))
        self._compiled: list[tuple[np.ndarray, InventoryPlan | Sampler]] | None = None

    def compile(self) -> Self:
        """Retain conditional tables for repeated sampling from this inventory."""
        if self._compiled is None:
            self._compiled = list(self._plans())
        return self

    def _exact(self, positions: np.ndarray) -> Iterator[tuple[np.ndarray, Sampler]]:
        """Yield indices into positions and a sampler per distinct evidence tuple."""
        subset = self._evidence.iloc[positions]
        for group in subset.groupby(list(subset.columns), sort=False).indices.values():
            members = positions[group]
            row = subset.iloc[group[0]]
            evidence = {name: self._labels[name][code] for name, code in row.items() if code >= 0}
            try:
                population = self._sampler.condition(
                    evidence,
                    max_factor_entries=self._max_factor_entries,
                    max_total_entries=self._max_total_entries,
                )
            except ValueError as error:
                ids = self.building_ids.take(members[:5]).tolist()
                raise type(error)(f"Building IDs {ids}: {error}") from error
            yield group, population

    def _plans(self) -> Iterator[tuple[np.ndarray, InventoryPlan | Sampler]]:
        """Share the same elimination work across rows observing the same fields."""
        if not len(self._evidence.columns):
            yield np.arange(len(self.building_ids)), self._sampler
            return
        present = self._evidence.ge(0)
        patterns = present.groupby(list(present.columns), sort=False).indices
        for positions in patterns.values():
            fields = present.columns[present.iloc[positions[0]]]
            if not len(fields):
                yield positions, self._sampler
                continue
            observations = self._evidence.loc[positions, fields]
            limit = min(self._max_factor_entries, self._max_total_entries)
            try:
                plan = InventoryPlan.build(self._sampler, observations, limit)
            except EmptySupport:
                # Retry individually for diagnostics on unsupported combinations.
                plan = None
            if plan is None:
                for group, population in self._exact(positions):
                    yield positions[group], population
            else:
                yield positions, plan

    @torch.no_grad()
    def sample(
        self,
        *,
        trials: int = 1,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> SampleBatch:
        """Draw each building once per trial, in the original building order.

        Each draw is independent, including for identical observations. Empty
        rows use the parent population. Only the returned codes scale with the
        entire number of trials times buildings.
        """
        from .sampler import SampleBatch

        if type(trials) is not int or trials <= 0:
            raise ValueError("trials must be a positive integer")
        parent = self._sampler
        generator = parent._generator(generator, seed)
        size = len(self.building_ids)
        codes = torch.empty(
            (trials * size, len(parent.categories)), dtype=torch.int64, device=parent.device
        )

        def fill(destination: torch.Tensor, population: Sampler) -> None:
            try:
                batch = population.sample(len(destination), generator=generator)
            except ValueError as error:
                ids = self.building_ids.take((destination[:5] % size).cpu().numpy()).tolist()
                raise type(error)(f"Building IDs {ids}: {error}") from error
            codes[destination] = batch.codes

        plans = self._plans() if self._compiled is None else self._compiled
        for positions, plan in plans:
            buildings = torch.as_tensor(positions, device=parent.device)
            count = trials * len(positions)
            for start in range(0, count, BATCH_SIZE):
                slots = torch.arange(start, min(start + BATCH_SIZE, count), device=parent.device)
                rows = slots % len(positions)
                destination = (slots // len(positions)) * size + buildings[rows]
                if not isinstance(plan, InventoryPlan):
                    fill(destination, plan)
                    continue
                try:
                    completed, draws = plan.draw(parent, rows, generator)
                except ValueError as error:
                    ids = self.building_ids.take((destination[:5] % size).cpu().numpy()).tolist()
                    raise type(error)(f"Batch including building IDs {ids}: {error}") from error
                codes[destination[completed]] = draws
                if len(completed) < len(rows):
                    missing = torch.ones_like(rows, dtype=torch.bool)
                    missing[completed] = False
                    # Group unfilled slots by the original observations. Never
                    # relax evidence or copy a previous successful dwelling.
                    remaining = destination[missing]
                    pending = (remaining % size).cpu().numpy()
                    for group, population in self._exact(pending):
                        fill(remaining[torch.as_tensor(group, device=parent.device)], population)

        return SampleBatch(codes, parent.categories, self.building_ids, trials)
