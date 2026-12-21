"""Compile canonical building facts once; gather ordered resident static features.

There are no publication joins, interventions, weather, schedules or learned
statistics here. The bundled schema contains fixed release-wide option lookups.
Manual callers use the same canonical source columns as prepared building rows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .equipment_ratings import resolve_rating, water_heater_facts
from .rows import option_tables
from .static_state import _source, apply_applicability, update_state


@lru_cache(maxsize=1)
def _schema() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("static_schema.json").read_text(encoding="utf-8"))


def static_schema() -> dict[str, Any]:
    """An editable copy of the fixed ordering, units, categories and dependencies."""
    return deepcopy(_schema())


def _compile(
    rows: pd.DataFrame, fields: tuple[dict[str, Any], ...]
) -> tuple[np.ndarray, np.ndarray]:
    effective = apply_applicability(rows)
    sources: dict[str, tuple[pd.Series, pd.Series]] = {}

    def source(name: str) -> tuple[pd.Series, pd.Series]:
        if name not in sources:
            sources[name] = _source(effective, name)
        return sources[name]

    columns, statuses = [], []
    water = (
        water_heater_facts(effective)
        if any(f["name"].startswith("water_heater_efficiency_") for f in fields)
        else None
    )
    if water is not None:
        # Published installed volume wins over a fresh bedroom-based default.
        # Explicit descriptor generation replaces this source fact beforehand.
        volume, volume_status = source("out.params.size_water_heater..gal")
        water["tank_volume_gal"] = water["tank_volume_gal"].where(
            volume_status.ne(0), pd.to_numeric(volume, errors="coerce")
        )
    for field in fields:
        parent, status = source(field["source"])
        status = status.copy()
        value = parent.copy()
        active = status.eq(0)
        kind = field["kind"]
        if kind == "lookup":
            keys = cast(pd.Series, parent.astype("string"))
            for dependency in field["dependencies"][1:]:
                other, _ = source(dependency)
                keys = cast(pd.Series, keys + "\x1f" + other.astype("string").fillna(""))
            table = field["lookup"]
            invalid = active & ~keys.isin(table)
            if invalid.any():
                raise ValueError(
                    f"Unsupported source option for {field['name']}: "
                    f"{cast(pd.Series, keys[invalid]).unique().tolist()}"
                )
            value = keys.map({key: cell[0] for key, cell in table.items()})
            status.loc[active] = (
                cast(pd.Series, keys[active])
                .map({key: cell[1] for key, cell in table.items()})
                .astype(np.uint8)
            )
        elif kind == "floor_area":
            dwelling, dwelling_status = source("in.geometry_building_type_recs")
            tables = option_tables()
            types = {
                label: record["dwelling_type"]
                for label, record in tables["option_maps"]["in.geometry_building_type_recs"].items()
            }
            type_codes = dwelling.map(types).astype("Int64").astype("string")
            keys = parent.astype("string") + "|" + type_codes
            table = {
                f"{area}|{typ}": area_ft2 * 0.09290304
                for area, values in tables["floor_area_by_bin_and_type"].items()
                for typ, area_ft2 in values.items()
            }
            status = pd.Series(
                np.maximum(status, dwelling_status), index=rows.index, dtype=np.uint8
            )
            active = status.eq(0)
            if (active & ~keys.isin(table)).any():
                raise ValueError("Unsupported floor-area/building-type combination")
            value = keys.map(table)
        elif kind == "infiltration":
            text = parent.astype("string")
            status.loc[active & text.eq("None").fillna(False)] = 1
            active = status.eq(0)
            value = cast(
                pd.Series,
                pd.to_numeric(
                    text.str.extract(r"^(\d+(?:\.\d+)?) ACH50$", expand=False), errors="coerce"
                ),
            )
            if (active & value.isna()).any():
                raise ValueError("Infiltration requires a nonnegative ACH50 option")
        elif kind != "raw":
            raise ValueError(f"Unknown static transform: {kind}")

        value, status = resolve_rating(effective, field["name"], value, status, water)
        active = status.eq(0)
        if field["dtype"] == "categorical":
            codes = {label: i + 2 for i, label in enumerate(field["categories"])}
            encoded = value.astype("string").map(codes)
            if (active & encoded.isna()).any():
                raise ValueError(
                    f"Unsupported category for {field['name']}: "
                    f"{cast(pd.Series, value[active & encoded.isna()]).unique().tolist()}"
                )
            array = np.where(status.eq(2), 0, np.where(status.eq(1), 1, encoded.fillna(0)))
        else:
            if field["dtype"] == "boolean":
                value = value.map(
                    {True: 1.0, False: 0.0, "Yes": 1.0, "No": 0.0, "True": 1.0, "False": 0.0}
                )
            else:
                # Numeric None is a structural option, not a measured zero.
                status.loc[active & value.eq("None").fillna(False)] = 1
                value = cast(pd.Series, pd.to_numeric(value, errors="coerce"))
            active = status.eq(0)
            numeric = value.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.any(active.to_numpy() & ~np.isfinite(numeric)):
                raise ValueError(f"Invalid available numeric value: {field['name']}")
            array = np.where(active, numeric, 0.0)
        columns.append(np.asarray(array, dtype=np.float64))
        statuses.append(status.to_numpy(dtype=np.uint8))
    return np.column_stack(columns), np.column_stack(statuses)


@dataclass(frozen=True)
class StaticFeatures:
    """One ordered value and semantic status per example and feature.

    Category codes: 0 unknown, 1 not applicable, 2+i for schema.categories[i].
    Missing numeric/Boolean payloads are zero; status distinguishes those from
    available zero/false. Categories are IDs for embeddings or one-hot encoding,
    never an ordinal physical quantity. No training normalization is implied.
    """

    values: Tensor
    status: Tensor
    names: tuple[str, ...]

    @property
    def model_names(self) -> tuple[str, ...]:
        return (
            self.names
            + tuple(n + "__not_applicable" for n in self.names)
            + tuple(n + "__unknown" for n in self.names)
        )

    def model_input(self) -> Tensor:
        """Finite [B,3F]: values, N/A indicators, unknown indicators, in that order.

        This compact mixed-code representation exposes every semantic state.
        Embedding-based models may instead split categorical columns by schema.
        """
        return torch.cat(
            (
                self.values,
                (self.status == 1).to(self.values.dtype),
                (self.status == 2).to(self.values.dtype),
            ),
            dim=-1,
        )


@dataclass(frozen=True)
class StaticBatch:
    """Canonical source rows and a disposable, device-resident numeric cache.

    Use ``from_rows`` once at preparation, ``expand`` inside a minibatch loop,
    and ``with_updates`` to create a new coherent state. Source column names are
    documented in the schema. Unrequested fields incur no decoding/storage cost.
    """

    _rows: pd.DataFrame
    _values: Tensor
    _status: Tensor
    _fields: tuple[dict[str, Any], ...]
    _names: tuple[str, ...]

    @classmethod
    def from_rows(
        cls,
        rows: pd.DataFrame,
        *,
        fields: Sequence[str] | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> StaticBatch:
        if rows.empty or rows.columns.has_duplicates:
            raise ValueError("Provide nonempty canonical rows with unique columns")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        by_name = {field["name"]: field for field in _schema()["fields"]}
        names = tuple(by_name) if fields is None else tuple(fields)
        if not names or len(set(names)) != len(names) or set(names).difference(by_name):
            raise ValueError("Requested static fields must be known, nonempty and unique")
        definitions = tuple(by_name[name] for name in names)
        original = rows.reset_index(drop=True).copy(deep=True)
        values, status = _compile(original, definitions)
        tensor = torch.as_tensor(values, dtype=dtype, device=device)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("Static values overflow the requested floating point dtype")
        return cls(
            original,
            tensor,
            torch.as_tensor(status, dtype=torch.uint8, device=device),
            definitions,
            names,
        )

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    @property
    def schema(self) -> tuple[dict[str, Any], ...]:
        return deepcopy(self._fields)

    @property
    def source_rows(self) -> pd.DataFrame:
        """Copy of authoritative facts; editing it cannot stale this batch's cache."""
        return self._rows.copy(deep=True)

    @property
    def resident_bytes(self) -> int:
        return self._values.numel() * self._values.element_size() + self._status.numel()

    def with_updates(self, changes: Mapping[str, Any]) -> StaticBatch:
        """Replace canonical facts and recompile; clear stale dependent descriptors.

        Updates use source columns, never derived feature names. New source columns
        may fill previously unknown facts. Geometry edits retain installed sizes;
        equipment edits invalidate sizes unless explicit replacements are supplied.
        """
        supported = {d for field in _schema()["fields"] for d in field["dependencies"]}
        unsupported = set(changes).difference(supported | {s + "__status" for s in supported})
        if unsupported:
            raise ValueError(f"Unknown canonical source columns: {sorted(unsupported)}")
        rows = update_state(self._rows, changes)
        return self.from_rows(
            rows, fields=self.names, device=self._values.device, dtype=self._values.dtype
        )

    def to(self, device: str | torch.device) -> StaticBatch:
        return replace(self, _values=self._values.to(device), _status=self._status.to(device))

    def expand(self, state_rows: Tensor) -> StaticFeatures:
        """Two packed gathers; no parsing, pandas, source validation or row loops.

        state_rows is an on-device int64 vector indexing prepared states. It may
        repeat/reorder rows. Validate index shape/range when preparing the sampler.
        """
        return StaticFeatures(self._values[state_rows], self._status[state_rows], self.names)
