"""One explicit current/future policy for partition choices and example quotas.

This module plans selections; it does not load files, assign building roles, or
expand features. Tensor pools contain admitted window indices on one device.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

SELECTION_CONTRACT = "mixed-resstock-selection-v1"
GROUPS = {
    "conventional_hvac": (1, 2, 3),
    "space_heat_pumps": (4, 5, 6, 7, 8),
    "water_heating": (9, 10),
    "envelope": (11, 12, 13, 14, 15, 16, 17, 29, 30),
    "deep_retrofit": (18, 31, 32),
    "hvac_flexibility": (24, 25, 26, 27, 28),
}


def stable_seed(seed: int, stream: str, *identity: str | int) -> int:
    """Portable 63-bit seed; independent of Python hashing and traversal order."""
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    body = json.dumps([SELECTION_CONTRACT, seed, stream, *identity], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(body.encode()).digest()[:8], "big") % (2**63)


class UpgradeFamily(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(min_length=1)
    upgrades: tuple[int, ...] = Field(min_length=1)
    probability: float = Field(gt=0, le=1, allow_inf_nan=False)


@dataclass(frozen=True)
class SelectionLeaf:
    leaf_id: str
    probability: float
    source: Literal["current", "future"]
    state_kind: Literal["baseline", "upgraded"]
    upgrade: int | None = None
    family: str | None = None
    period: str | None = None
    track: int | None = None


class SelectionPolicy(BaseModel):
    """Conditional branch probabilities. Zero-probability branches are disabled.

    A bounded fixture may explicitly disable branches or reduce the families.
    Available files or admitted pools never modify this policy automatically.
    Future upgraded leaves deliberately have no second family/upgrade draw.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    current_fraction: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    current_baseline_fraction: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    future_mid_fraction: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    future_baseline_fraction: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    future_track_zero_fraction: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    families: tuple[UpgradeFamily, ...] = tuple(
        UpgradeFamily(name=name, upgrades=ids, probability=1 / len(GROUPS))
        for name, ids in GROUPS.items()
    )

    @model_validator(mode="after")
    def validate_families(self) -> SelectionPolicy:
        names = [family.name for family in self.families]
        ids = [upgrade for family in self.families for upgrade in family.upgrades]
        if len(set(names)) != len(names) or len(set(ids)) != len(ids):
            raise ValueError("Families and upgrade memberships must be unique")
        if any(upgrade not in range(1, 33) or upgrade in range(19, 24) for upgrade in ids):
            raise ValueError("Family upgrades must be 1..32 excluding EV upgrades 19..23")
        if not math.isclose(sum(f.probability for f in self.families), 1, abs_tol=1e-12, rel_tol=0):
            raise ValueError("Family probabilities must sum to one")
        return self

    def leaves(self) -> tuple[SelectionLeaf, ...]:
        current = self.current_fraction
        baseline = self.current_baseline_fraction
        leaves = [SelectionLeaf("current/upgrade=0", current * baseline, "current", "baseline", 0)]
        for family in sorted(self.families, key=lambda x: x.name):
            for upgrade in sorted(family.upgrades):
                leaves.append(
                    SelectionLeaf(
                        f"current/upgrade={upgrade}",
                        current * (1 - baseline) * family.probability / len(family.upgrades),
                        "current",
                        "upgraded",
                        upgrade,
                        family.name,
                    )
                )
        for period, period_p in (
            ("mid", self.future_mid_fraction),
            ("late", 1 - self.future_mid_fraction),
        ):
            kinds: tuple[tuple[Literal["baseline", "upgraded"], float], ...] = (
                ("baseline", self.future_baseline_fraction),
                ("upgraded", 1 - self.future_baseline_fraction),
            )
            for kind, kind_p in kinds:
                for track, track_p in (
                    (0, self.future_track_zero_fraction),
                    (1, 1 - self.future_track_zero_fraction),
                ):
                    leaves.append(
                        SelectionLeaf(
                            f"future/period={period}/state_kind={kind}/track={track}",
                            (1 - current) * period_p * kind_p * track_p,
                            "future",
                            kind,
                            period=period,
                            track=track,
                        )
                    )
        return tuple(
            sorted((leaf for leaf in leaves if leaf.probability > 0), key=lambda leaf: leaf.leaf_id)
        )

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.leaves())


@dataclass(frozen=True)
class AssignmentPlan:
    """Persist before loading. Omitted observations never cause another draw."""

    rows: pd.DataFrame
    policy: SelectionPolicy
    seed: int
    residency: int

    def save(self, path: Path) -> None:
        metadata = {
            b"selection_contract": SELECTION_CONTRACT.encode(),
            b"policy": self.policy.model_dump_json().encode(),
            b"seed": str(self.seed).encode(),
            b"residency": str(self.residency).encode(),
        }
        table = pa.Table.from_pandas(self.rows, preserve_index=False)
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            pq.write_table(table, output)


def plan_assignments(
    pumas: Iterable[str], policy: SelectionPolicy, *, seed: int, residency: int
) -> AssignmentPlan:
    """One independent draw per PUMA; reordering/subsetting PUMAs preserves choices."""
    identities = list(pumas)
    if (
        not identities
        or any(not isinstance(p, str) or not p for p in identities)
        or len(set(identities)) != len(identities)
        or residency < 0
    ):
        raise ValueError("Provide unique nonempty PUMA identities and a nonnegative residency")
    leaves = policy.table()
    cumulative = leaves.probability.to_numpy().cumsum()
    cumulative[-1] = 1.0
    identities.sort()
    chosen = [
        int(
            np.searchsorted(
                cumulative,
                np.random.default_rng(stable_seed(seed, "assignments", residency, puma)).random(),
                side="right",
            )
        )
        for puma in identities
    ]
    rows = leaves.iloc[chosen].reset_index(drop=True)
    rows.insert(0, "puma", identities)
    return AssignmentPlan(rows, policy, seed, residency)


def example_quotas(policy: SelectionPolicy, count: int, *, seed: int) -> dict[str, int]:
    """Unbiased seeded rounding, exact total, each quota within one of its expectation."""
    if count < 0:
        raise ValueError("Example budget must be nonnegative")
    leaves = policy.leaves()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(leaves))
    cumulative = np.cumsum([count * leaves[i].probability for i in order])
    edges = np.floor(cumulative + rng.random()).astype(np.int64)
    edges[-1] = count
    amounts = np.diff(np.r_[0, edges])
    unordered = {leaves[i].leaf_id: int(n) for i, n in zip(order, amounts, strict=True)}
    return {leaf.leaf_id: unordered[leaf.leaf_id] for leaf in leaves}


@dataclass(frozen=True)
class WindowDraw:
    indices: Tensor
    quotas: dict[str, int]
    # Unshuffled draws retained only as views for optional, out-of-band accounting.
    by_leaf: dict[str, Tensor]
    pool_sizes: dict[str, int]

    def exposure(self, observation_rows: Tensor) -> pd.DataFrame:
        """Summarize reuse outside the batch path; synchronizes device counts."""
        records = []
        for leaf, selected in self.by_leaf.items():
            unique_windows = int(selected.unique().numel())
            records.append(
                {
                    "leaf_id": leaf,
                    "presentations": len(selected),
                    "pool_windows": self.pool_sizes[leaf],
                    "presentations_per_pool_window": len(selected) / self.pool_sizes[leaf],
                    "unique_windows": unique_windows,
                    "unique_observations": int(observation_rows[selected].unique().numel()),
                    "repeated_window_draws": len(selected) - unique_windows,
                }
            )
        return pd.DataFrame(records)


def draw_windows(
    pools: Mapping[str, Tensor],
    policy: SelectionPolicy,
    *,
    count: int,
    seed: int,
    residency: int,
    epoch: int,
    stream: Literal["training", "normalization"] = "training",
    cpu_sampling: bool = False,
) -> WindowDraw:
    """Uniform replacement draws per leaf, then one shuffle using a private generator.

    Call once per epoch (or normalization sample), outside feature expansion.
    Every positive-probability pool is required, even when rounding gives it zero
    draws. Callers set the natural budget to four times admitted observations or
    use an explicit matched-benchmark budget. Anchors are selected subsequently.
    With cpu_sampling, generate offsets and the permutation on the CPU regardless
    of accelerator type. The pools and returned indices stay on their device.
    """
    required = {leaf.leaf_id for leaf in policy.leaves()}
    missing = sorted(leaf for leaf in required if leaf not in pools or pools[leaf].numel() == 0)
    if missing:
        raise ValueError(f"Empty positive-probability leaf pools: {missing}")
    if set(pools) != required:
        raise ValueError(f"Unexpected leaf pools: {sorted(set(pools) - required)}")
    if residency < 0 or epoch < 0:
        raise ValueError("Residency and epoch must be nonnegative")
    device = next(iter(pools.values())).device
    if any(x.ndim != 1 or x.dtype != torch.int64 or x.device != device for x in pools.values()):
        raise ValueError("Pools must be int64 vectors on one device")
    quotas = example_quotas(
        policy, count, seed=stable_seed(seed, stream, residency, epoch, "quota")
    )
    rng_device = torch.device("cpu") if cpu_sampling else device
    generator = torch.Generator(device=rng_device).manual_seed(
        stable_seed(seed, stream, residency, epoch, "windows")
    )
    draws = []
    for leaf, n in quotas.items():
        offsets = torch.randint(len(pools[leaf]), (n,), device=rng_device, generator=generator)
        draws.append(pools[leaf][offsets.to(device)])
    joined = torch.cat(draws)
    order = torch.randperm(count, device=rng_device, generator=generator)
    indices = joined[order.to(device)]
    by_leaf = dict(zip(quotas, joined.split(list(quotas.values())), strict=True))
    return WindowDraw(indices, quotas, by_leaf, {leaf: len(pool) for leaf, pool in pools.items()})
