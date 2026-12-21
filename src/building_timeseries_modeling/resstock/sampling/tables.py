"""Read conditional probability tables and compile sparse, canonical tensor indices."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ..encoding import CategorySpec, canonical_name


def source_name(name: str) -> str:
    return name if name.startswith("in.") else canonical_name(name)


@dataclass(frozen=True)
class ProbabilityTable:
    """One characteristic's distribution, independent of a sampling device.

    ``probabilities`` is [dependency row, option], in ``options`` order. Entries
    are nonnegative relative weights, normalized separately per row. Each
    dependency maps a parent name to one label per row. No dependencies means
    exactly one row. Names may be upstream names or canonical ``in.*`` names.
    Zero-weight options retain their canonical indices but are never drawn.
    """

    name: str
    options: tuple[str, ...]
    probabilities: Tensor
    dependencies: Mapping[str, Sequence[str]] = field(default_factory=dict)

    @classmethod
    def from_frame(cls, name: str, frame: pd.DataFrame) -> ProbabilityTable:
        if not frame.columns.is_unique:
            raise ValueError(f"Duplicate table columns: {name}")
        options = [c for c in frame if c.startswith("Option=")]
        return cls(
            name,
            tuple(c.removeprefix("Option=") for c in options),
            torch.from_numpy(frame[options].to_numpy(dtype=np.float64, copy=True)),
            {
                c.removeprefix("Dependency="): tuple(frame[c].astype(str))
                for c in frame
                if c.startswith("Dependency=")
            },
        )

    @classmethod
    def read(cls, path: Path) -> ProbabilityTable:
        """Read an upstream TSV; descriptive non-probability columns are ignored."""
        path = Path(path)
        # pandas would silently rename duplicate headers, losing probability mass.
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader((s for s in stream if not s.startswith("#")), delimiter="\t"))
        if len(header) != len(set(header)):
            raise ValueError(f"Duplicate table columns: {path}")
        frame = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
        return cls.from_frame(path.stem, frame)

    @classmethod
    def independent(cls, name: str, weights: Mapping[str, float]) -> ProbabilityTable:
        """Replace a characteristic by an independent distribution over these labels.

        Equal weights give a uniform distribution. This removes its original
        dependencies; it changes the model and is distinct from conditioning.
        """
        return cls(
            name, tuple(weights), torch.tensor([list(weights.values())], dtype=torch.float64)
        )


@dataclass(frozen=True)
class CompiledTable:
    name: str
    parents: tuple[str, ...]
    radices: tuple[int, ...]
    keys: Tensor
    offsets: Tensor
    cdf: Tensor
    options: Tensor
    search_steps: int

    def draw(self, codes: Mapping[str, Tensor], rows: int, generator: torch.Generator) -> Tensor:
        keys = torch.zeros(rows, dtype=torch.int64, device=self.keys.device)
        for parent, radix in zip(self.parents, self.radices, strict=True):
            keys = keys * radix + codes[parent]
        positions = torch.searchsorted(self.keys, keys).clamp_max(len(self.keys) - 1)
        if not torch.equal(self.keys[positions], keys):
            raise ValueError(f"Reached an absent dependency row in {self.name}")
        low = self.offsets[positions]
        if self.search_steps == 0:
            return self.options[low]
        uniforms = torch.rand(
            rows, dtype=self.cdf.dtype, device=self.cdf.device, generator=generator
        )
        # Batched binary search gathers one CDF entry per sample at each step.
        # In particular, never materialize [sample, county/PUMA option] matrices.
        high = self.offsets[positions + 1] - 1
        for _ in range(self.search_steps):
            middle = (low + high) // 2
            right = uniforms >= self.cdf[middle]
            low = torch.where(right, middle + 1, low)
            high = torch.where(right, high, middle)
        return self.options[low]

    def to(self, device: str | torch.device) -> CompiledTable:
        return CompiledTable(
            self.name,
            self.parents,
            self.radices,
            self.keys.to(device),
            self.offsets.to(device),
            self.cdf.to(device),
            self.options.to(device),
            self.search_steps,
        )


def compile_table(table: ProbabilityTable, vocabulary: Mapping[str, CategorySpec]) -> CompiledTable:
    name = source_name(table.name)
    if not table.options or len(table.options) != len(set(table.options)):
        raise ValueError(f"Options must be nonempty and unique: {name}")
    labels = vocabulary[name].categories
    if set(table.options) - set(labels):
        raise ValueError(
            f"Noncanonical option labels in {name}: {set(table.options) - set(labels)}"
        )
    values = table.probabilities.detach().cpu().double().numpy().copy()
    if values.ndim != 2 or values.shape[1] != len(table.options) or not len(values):
        raise ValueError(f"Expected nonempty [dependency row, option] weights: {name}")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Weights must be finite and nonnegative: {name}")
    # Scale before summing so otherwise valid large relative weights cannot overflow.
    maximum = values.max(axis=1, keepdims=True)
    if (maximum <= 0).any():
        raise ValueError(f"Every dependency row needs positive probability mass: {name}")
    values /= maximum
    values /= values.sum(axis=1, keepdims=True)
    parents = tuple(source_name(p) for p in table.dependencies)
    if len(set(parents)) != len(parents):
        raise ValueError(f"Duplicate canonical dependencies: {name}")
    keys = np.zeros(len(values), dtype=np.int64)
    radices = []
    capacity = 1
    for parent, dependency in zip(parents, table.dependencies.values(), strict=True):
        categories = vocabulary[parent].categories
        radix = len(categories)
        capacity *= radix
        if capacity > np.iinfo(np.int64).max:
            raise ValueError(f"Dependency index exceeds int64 capacity: {name}")
        indices = pd.Categorical(dependency, categories=categories).codes.astype(np.int64)
        if len(indices) != len(values) or (indices < 0).any():
            raise ValueError(f"Invalid dependency labels/row count: {name}/{parent}")
        keys = keys * radix + indices
        radices.append(radix)
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate dependency rows (or multiple root rows): {name}")
    row, col = np.nonzero(values > 0)
    lookup = {label: i for i, label in enumerate(labels)}
    canonical = np.array([lookup[option] for option in table.options], dtype=np.int64)
    return from_entries(name, parents, tuple(radices), keys[row], canonical[col], values[row, col])


def from_entries(
    name: str,
    parents: tuple[str, ...],
    radices: tuple[int, ...],
    keys: np.ndarray,
    options: np.ndarray,
    weights: np.ndarray,
) -> CompiledTable:
    """Pack nonzero entries into CSR rows, with separately normalized row CDFs."""
    order = np.argsort(keys, kind="stable")
    keys, options, weights = keys[order], options[order], weights[order]
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    # Grouped accumulation avoids cancellation from subtracting large global sums.
    cdf = pd.Series(weights).groupby(inverse, sort=False).cumsum().to_numpy()
    cdf /= cdf[offsets[1:] - 1][inverse]
    cdf[offsets[1:] - 1] = 1.0
    return CompiledTable(
        name,
        parents,
        radices,
        torch.from_numpy(unique),
        torch.from_numpy(offsets),
        torch.from_numpy(cdf),
        torch.from_numpy(options),
        (int(counts.max()) - 1).bit_length(),
    )
