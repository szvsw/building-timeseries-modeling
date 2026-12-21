"""Batched conditional draws for inventories with a common set of observed fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .conditioning import WEIGHT, EmptySupport, _Factor, ancestors, inventory_joint
from .tables import CompiledTable, from_entries

if TYPE_CHECKING:
    from .sampler import Sampler

# Bound intermediate allocations independently of inventory or trial count.
BATCH_SIZE = 65_536
_MAX_JOINT_ENTRIES = 262_144
# Bound the cost of rare evidence before using the exact profile compiler.
# A few hard rows may use more than the average without holding up a whole batch.
_PROPOSALS_PER_DRAW = 32
_MAX_ATTEMPTS = 4096


@dataclass
class _Joint:
    """One joint CDF per distinct tuple of observations, shared across buildings.

    A CDF outcome identifies a whole supported configuration of the ancestors,
    preserving their correlations.
    """

    profiles: Tensor
    distribution: CompiledTable
    configurations: dict[str, Tensor]

    @classmethod
    def build(cls, sampler: Sampler, observations: pd.DataFrame, joint: _Factor) -> _Joint:
        # Match each support row to the corresponding observed profile once.
        # Joining on individual buildings would duplicate the joint many times.
        bound = [name for name in observations if name in joint.scope]
        labels = pd.MultiIndex.from_frame(observations.reindex(columns=bound))
        unique = labels.unique()
        profiles = unique.get_indexer(labels)
        keys = unique.get_indexer(pd.MultiIndex.from_frame(joint.frame.reindex(columns=bound)))
        keep = keys >= 0
        if np.unique(keys[keep]).size != len(unique):
            # Let the ordinary compiler identify the impossible building IDs.
            raise EmptySupport("Missing inventory profile")
        support = joint.frame.loc[keep]
        distribution = from_entries(
            "configuration",
            ("profile",),
            (len(unique),),
            keys[keep],
            np.arange(len(support)),
            support[WEIGHT].to_numpy(),
        ).to(sampler.device)

        configurations = {name: _codes(sampler, support, name) for name in joint.scope}
        return cls(torch.as_tensor(profiles, device=sampler.device), distribution, configurations)

    def draw(self, rows: Tensor, generator: torch.Generator) -> dict[str, Tensor]:
        configuration = self.distribution.draw(
            {"profile": self.profiles[rows]}, len(rows), generator
        )
        return {name: values[configuration] for name, values in self.configurations.items()}


def _codes(sampler: Sampler, frame: pd.DataFrame, name: str) -> Tensor:
    values = frame[name].to_numpy(dtype=np.int64, copy=True)
    return torch.from_numpy(values).to(sampler.device)


@dataclass
class InventoryPlan:
    """Draw from the shared table, then test remaining observations on fresh candidates."""

    joint: _Joint | None
    targets: dict[str, Tensor]
    order: tuple[str, ...]

    @classmethod
    def build(
        cls, sampler: Sampler, observations: pd.DataFrame, limit: int
    ) -> InventoryPlan | None:
        # A small shared table is optional. Without one, test all observations
        # on draws of their ancestors, e.g. floor area with no known geography.
        factor = inventory_joint(sampler, observations, limit=min(limit, _MAX_JOINT_ENTRIES))
        if factor is None and limit < _MAX_JOINT_ENTRIES:
            # Respect tighter explicit compilation budgets on individual profiles.
            return None
        joint = None if factor is None else _Joint.build(sampler, observations, factor)
        targets = {
            name: _codes(sampler, observations, name)
            for name in observations
            if joint is None or name not in joint.configurations
        }
        for name, (code,) in sampler._evidence({}).items():
            targets[name] = torch.full((len(observations),), code, device=sampler.device)
        return cls(joint, targets, ancestors(sampler, targets))

    def _propose(
        self, parent: Sampler, rows: Tensor, slots: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, dict[str, Tensor]]:
        codes = {} if self.joint is None else self.joint.draw(rows[slots], generator)
        for name in self.order:
            if name not in codes:
                codes[name] = parent._tables[name].draw(codes, len(slots), generator)
            if name in self.targets:
                keep = codes[name] == self.targets[name][rows[slots]]
                slots = slots[keep]
                codes = {key: values[keep] for key, values in codes.items()}
                if not len(slots):
                    break
        return slots, codes

    def draw(
        self, parent: Sampler, rows: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor]:
        """Return completed slot indices and their draws. Unfilled slots need exact inference."""
        slots = torch.arange(len(rows), device=parent.device)
        if not self.targets:
            _, codes = self._propose(parent, rows, slots, generator)
            return slots, parent._complete(codes, len(rows), generator).codes

        # Start with one proposal per (trial, building). Grow only for the
        # remaining slots, bounding both total work and temporary storage.
        budget = max(_MAX_ATTEMPTS, _PROPOSALS_PER_DRAW * len(rows))
        attempts = 0
        pending = torch.ones_like(slots, dtype=torch.bool)
        known = () if self.joint is None else tuple(self.joint.configurations)
        accepted = {name: torch.empty_like(slots) for name in (*known, *self.order)}
        active = slots
        while len(active) and budget >= len(active) and attempts < _MAX_ATTEMPTS:
            count = min(
                1 + attempts, _MAX_ATTEMPTS - attempts, min(budget, BATCH_SIZE) // len(active)
            )
            attempts += count
            proposals = active.repeat_interleave(count)
            budget -= len(proposals)
            matches, codes = self._propose(parent, rows, proposals, generator)
            if len(matches):
                # After filtering, proposals for each slot are still adjacent.
                first = torch.ones_like(matches, dtype=torch.bool)
                first[1:] = matches[1:] != matches[:-1]
                won = matches[first]
                for name, values in codes.items():
                    accepted[name][won] = values[first]
                pending[won] = False
            active = active[pending[active]]

        if len(active):
            slots = slots[~pending]
            accepted = {name: values[slots] for name, values in accepted.items()}
        if not len(slots):
            return slots, slots.new_empty((0, len(parent.categories)))
        return slots, parent._complete(accepted, len(slots), generator).codes
