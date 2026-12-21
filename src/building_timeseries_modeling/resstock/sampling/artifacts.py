"""Portable compiled samplers: plain metadata and lossless CPU tensor buffers."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from ..encoding import CategorySpec
from .conditioning import ConditioningReport
from .tables import CompiledTable

if TYPE_CHECKING:
    from .sampler import Sampler

_BUFFERS = ("keys", "offsets", "cdf", "options")


class SamplerProvenance(BaseModel):
    """Input file identities at preparation, without machine-specific paths.

    Hashes identify input bytes, not verification against a published release.
    Overrides name replaced tables; their actual compiled values are in the artifact.
    Directly constructed samplers may have no source-file provenance.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    source_sha256: dict[str, str]
    overrides: tuple[str, ...] = ()


class _TableSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    parents: tuple[str, ...]
    radices: tuple[StrictInt, ...]
    search_steps: StrictInt = Field(ge=0)


class _SamplerSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    format: Literal["resstock-sampler"]
    version: Literal[1]
    categories: tuple[CategorySpec, ...]
    tables: tuple[_TableSpec, ...]
    provenance: SamplerProvenance | None
    conditioning: ConditioningReport | None


def save_sampler(path: Path, sampler: Sampler) -> None:
    """Atomically save buffers and metadata; never pickle a Sampler or an RNG."""
    spec = _SamplerSpec(
        format="resstock-sampler",
        version=1,
        categories=sampler.categories,
        tables=tuple(
            _TableSpec(
                name=t.name, parents=t.parents, radices=t.radices, search_steps=t.search_steps
            )
            for t in sampler._tables.values()
        ),
        provenance=sampler.provenance,
        conditioning=sampler.conditioning,
    )
    payload = {
        "spec": spec.model_dump(mode="json"),
        "tables": {
            name: {key: getattr(table, key).detach().cpu().contiguous() for key in _BUFFERS}
            for name, table in sampler._tables.items()
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _validate_buffers(table: CompiledTable, categories: Mapping[str, CategorySpec]) -> None:
    """Validate on CPU before any device transfer; no probability renormalization."""
    arrays = {}
    for name in _BUFFERS:
        tensor = getattr(table, name)
        dtype = torch.float64 if name == "cdf" else torch.int64
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.dtype != dtype
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.requires_grad
        ):
            raise ValueError(f"Invalid compiled sampler buffer: {table.name}/{name}")
        arrays[name] = tensor.numpy()
    keys, offsets, cdf, options = (arrays[name] for name in _BUFFERS)
    capacity = math.prod(table.radices)
    if (
        not len(keys)
        or capacity > np.iinfo(np.int64).max
        or keys[0] < 0
        or keys[-1] >= capacity
        or (keys[1:] <= keys[:-1]).any()
    ):
        raise ValueError(f"Invalid compiled dependency keys: {table.name}")
    if (
        len(offsets) != len(keys) + 1
        or offsets[0] != 0
        or offsets[-1] != len(cdf)
        or len(options) != len(cdf)
    ):
        raise ValueError(f"Invalid compiled row offsets: {table.name}")
    if ((offsets < 0) | (offsets > len(cdf))).any():
        raise ValueError(f"Invalid compiled row offsets: {table.name}")
    lengths = np.diff(offsets)
    if (lengths <= 0).any() or table.search_steps != (int(lengths.max()) - 1).bit_length():
        raise ValueError(f"Invalid compiled row lengths/search steps: {table.name}")
    if ((options < 0) | (options >= len(categories[table.name].categories))).any():
        raise ValueError(f"Invalid compiled option indices: {table.name}")
    if not np.isfinite(cdf).all() or ((cdf <= 0) | (cdf > 1)).any():
        raise ValueError(f"Invalid compiled probabilities: {table.name}")
    decreasing = cdf[1:] < cdf[:-1]
    decreasing[offsets[1:-1] - 1] = False  # CDFs reset at row boundaries.
    if decreasing.any() or (cdf[offsets[1:] - 1] != 1).any():
        raise ValueError(f"Invalid compiled row CDFs: {table.name}")


def load_sampler(
    path: Path, *, device: str | torch.device, mmap: bool, sampler_type: type[Sampler]
) -> Sampler:
    """Read a self-contained snapshot; source TSVs are neither opened nor required."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=mmap)
    if not isinstance(payload, dict) or set(payload) != {"spec", "tables"}:
        raise ValueError("Not a compiled ResStock sampler artifact")
    spec = _SamplerSpec.model_validate(payload["spec"])
    categories = {c.name: c for c in spec.categories}
    names = tuple(t.name for t in spec.tables)
    buffers = payload["tables"]
    if (
        not names
        or len(categories) != len(spec.categories)
        or len(set(names)) != len(names)
        or set(names) != set(categories)
        or not isinstance(buffers, dict)
        or set(buffers) != set(names)
    ):
        raise ValueError("Compiled sampler tables and canonical vocabularies do not match")
    tables: dict[str, CompiledTable] = {}
    for definition in spec.tables:
        name = definition.name
        if (
            len(set(definition.parents)) != len(definition.parents)
            or not set(definition.parents) <= tables.keys()
            or definition.radices
            != tuple(len(categories[p].categories) for p in definition.parents)
        ):
            raise ValueError(f"Invalid compiled dependency graph/radices: {name}")
        values = buffers[name]
        if not isinstance(values, dict) or set(values) != set(_BUFFERS):
            raise ValueError(f"Missing or unexpected compiled buffers: {name}")
        table = CompiledTable(
            name,
            definition.parents,
            definition.radices,
            **values,
            search_steps=definition.search_steps,
        )
        _validate_buffers(table, categories)
        tables[name] = table
    result = object.__new__(sampler_type)
    result._tables = tables
    result.categories = spec.categories
    result.device = torch.device("cpu")
    result.provenance = spec.provenance
    result.conditioning = spec.conditioning
    return result.to(device)
