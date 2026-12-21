"""Compile canonical building facts into an explicit model-facing static layout."""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator
from torch import Tensor

from .expansion import FeatureBatch
from .static import StaticBatch, static_schema
from .static_state import _source


def canonical_name(characteristic: str) -> str:
    """Map an upstream characteristic name to its canonical source field."""
    return "in." + re.sub(r"[^a-z0-9]+", "_", characteristic.lower()).strip("_")


def category_tables(options: Path) -> dict[str, tuple[str, ...]]:
    """Read release option vocabularies once while building a static layout."""
    tables: dict[str, set[str]] = {}
    with Path(options).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source, delimiter="\t"):
            if len(row) > 1:
                name = canonical_name(row[0])
                tables.setdefault(name, set()).add(row[1])
    return {name: tuple(sorted(values)) for name, values in tables.items()}


class CategorySpec(BaseModel):
    """Fixed vocabulary: 0 unknown, 1 not applicable, then 2+i for each label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    categories: tuple[str, ...]

    @field_validator("categories")
    @classmethod
    def validate_categories(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("Category labels must be unique")
        if len(value) > np.iinfo(np.int16).max - 1:
            raise ValueError("Category vocabulary exceeds int16 storage")
        return value

    @property
    def size(self) -> int:
        """Embedding table size including the two semantic status codes."""
        return len(self.categories) + 2


@dataclass(frozen=True)
class CompiledStatic:
    """Unnormalized static tensors and a physical decoder bound to observation context.

    Each row binds state facts, annual activity statistics, and construction
    climate. Use PreparedObservations to compile explicit reference triples;
    different weather/realizations require different cache rows.

    ``numeric`` is [context,3*numeric_fields]: values (NaN when unavailable), then
    not-applicable flags, then unknown flags. ``categories`` is int16 [state,C];
    gather and convert to long when passing IDs to an embedding. ``zero_occupants``
    is a known-vacancy mask used when supplying occupancy realizations.
    """

    features: FeatureBatch
    numeric: Tensor
    categories: Tensor
    zero_occupants: Tensor

    @classmethod
    def allocate_like(cls, sample: CompiledStatic, count: int, device: str) -> CompiledStatic:
        """Allocate a reusable compiled-observation cache, initially unpopulated."""

        def allocate(value: Tensor) -> Tensor:
            return torch.empty((count, *value.shape[1:]), dtype=value.dtype, device=device)

        feature = sample.features
        assert feature._activity_inverse_hours is not None
        return cls(
            replace(
                feature,
                _values=allocate(feature._values),
                _monthly_temperature_c=allocate(feature._monthly_temperature_c),
                _activity_inverse_hours=allocate(feature._activity_inverse_hours),
                _derived={key: allocate(value) for key, value in feature._derived.items()},
                _model_weights=allocate(feature._model_weights),
            ),
            allocate(sample.numeric),
            allocate(sample.categories),
            allocate(sample.zero_occupants),
        )

    def write(self, rows: Tensor, source: CompiledStatic) -> CompiledStatic:
        """Replace complete context rows during blocking assembly, before admission.

        Existing resident views must not be consumed during writes. The returned
        descriptor reflects any newly present controls; tensor storage is reused.
        """
        a, b = self.features, source.features
        if a._names != b._names:
            raise ValueError("Compiled context layout mismatch")
        assert a._activity_inverse_hours is not None and b._activity_inverse_hours is not None
        for target, value in (
            (a._values, b._values),
            (a._monthly_temperature_c, b._monthly_temperature_c),
            (a._activity_inverse_hours, b._activity_inverse_hours),
            (a._model_weights, b._model_weights),
            *((a._derived[key], value) for key, value in b._derived.items()),
            (self.numeric, source.numeric),
            (self.categories, source.categories),
            (self.zero_occupants, source.zero_occupants),
        ):
            target[rows] = value.to(target.device)
        return replace(self, features=replace(a, _has_dr=a._has_dr or b._has_dr))

    def to(self, device: str | torch.device) -> CompiledStatic:
        return replace(
            self,
            features=self.features.to(device),
            numeric=self.numeric.to(device),
            categories=self.categories.to(device),
            zero_occupants=self.zero_occupants.to(device),
        )

    @property
    def resident_bytes(self) -> int:
        """Tensor payload bytes; excludes source DataFrames and Python overhead."""
        return self.features.resident_bytes + sum(
            value.numel() * value.element_size()
            for value in (self.numeric, self.categories, self.zero_occupants)
        )


class StaticLayout(BaseModel):
    """Immutable static encoding shared by all prepared chunks and panels.

    Build without an options table for the bundled schema alone. Supply the
    release's options TSV and available canonical source columns to append
    uncaptured source-option categories. Vocabulary order is stable and never
    inferred from a particular sampled batch. Pydantic runs at preparation only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    numeric_columns: tuple[StrictInt, ...]
    categorical_columns: tuple[StrictInt, ...]
    extras: tuple[str, ...] = ()
    category_specs: tuple[CategorySpec, ...]

    @model_validator(mode="after")
    def validate_layout(self) -> Self:
        schema = static_schema()["fields"]
        columns = (*self.numeric_columns, *self.categorical_columns)
        if any(column < 0 for column in columns) or len(set(columns)) != len(columns):
            raise ValueError("Static field indices must be unique and nonnegative")
        if any(column >= len(schema) for column in columns):
            raise ValueError("Static field index is outside the bundled schema")
        if any(schema[column]["dtype"] == "categorical" for column in self.numeric_columns):
            raise ValueError("Numeric columns must refer to numeric/boolean schema fields")
        if any(schema[column]["dtype"] != "categorical" for column in self.categorical_columns):
            raise ValueError("Categorical columns must refer to categorical schema fields")
        if len(self.category_specs) != len(self.categorical_columns) + len(self.extras):
            raise ValueError("Provide one category specification per categorical column/extra")
        for column, spec in zip(
            self.categorical_columns,
            self.category_specs[: len(self.categorical_columns)],
            strict=True,
        ):
            field = schema[column]
            if spec.name != field["name"] or spec.categories != tuple(
                field["categories"][: len(spec.categories)]
            ):
                raise ValueError(
                    f"Category specification for {field['name']} must match the schema or an "
                    "earlier vocabulary prefix"
                )
        if len({spec.name for spec in self.category_specs}) != len(self.category_specs):
            raise ValueError("Category specification names must be unique")
        if (
            tuple(spec.name for spec in self.category_specs[len(self.categorical_columns) :])
            != self.extras
        ):
            raise ValueError("Extra category specifications must match extras in order")
        return self

    @classmethod
    def build(
        cls, options: Path | None = None, *, source_columns: Sequence[str] = ()
    ) -> StaticLayout:
        schema = static_schema()["fields"]
        numeric = tuple(i for i, field in enumerate(schema) if field["dtype"] != "categorical")
        categorical = tuple(i for i, field in enumerate(schema) if field["dtype"] == "categorical")
        specs = [
            CategorySpec(name=field["name"], categories=tuple(field["categories"]))
            for field in schema
            if field["dtype"] == "categorical"
        ]
        covered = {dependency for field in schema for dependency in field["dependencies"]}
        tables = category_tables(options) if options is not None else {}
        extras = sorted(
            set(source_columns).intersection(tables)
            - covered
            - {"in.income", "in.tenure", "in.occupants", "in.bedrooms"}
        )
        extras = [
            name
            for name in extras
            if not name.startswith(
                (
                    "in.heating_setpoint",
                    "in.cooling_setpoint",
                    "in.demand_flexibility_hvac",
                    "in.demand_flexibility_random_shift",
                )
            )
        ]
        specs.extend(CategorySpec(name=name, categories=tables[name]) for name in extras)
        return cls(
            numeric_columns=numeric,
            categorical_columns=categorical,
            extras=tuple(extras),
            category_specs=tuple(specs),
        )

    @property
    def numeric_names(self) -> tuple[str, ...]:
        """Names in the same values/N/A/unknown order as ``CompiledStatic.numeric``."""
        fields = static_schema()["fields"]
        names = tuple(fields[i]["name"] for i in self.numeric_columns)
        return (
            *names,
            *(name + "__not_applicable" for name in names),
            *(name + "__unknown" for name in names),
        )

    @property
    def numeric_width(self) -> int:
        return 3 * len(self.numeric_columns)

    def compile(
        self,
        rows: pd.DataFrame,
        monthly_temperature_c: Tensor | NDArray,
        *,
        device: str | torch.device = "cpu",
        retain_source_rows: bool = True,
    ) -> CompiledStatic:
        """Resolve one bounded canonical chunk including annual means/DST dates."""
        batch = StaticBatch.from_rows(rows, device=device)
        static = batch.expand(torch.arange(len(rows), device=device))
        values = static.values[:, list(self.numeric_columns)]
        status = static.status[:, list(self.numeric_columns)]
        numeric = torch.cat(
            (
                torch.where(status == 0, values, torch.nan),
                (status == 1).float(),
                (status == 2).float(),
            ),
            dim=1,
        )
        categories = torch.empty(
            (len(rows), len(self.category_specs)), device=device, dtype=torch.int16
        )
        categories[:, : len(self.categorical_columns)] = static.values[
            :, list(self.categorical_columns)
        ].short()
        # Saved checkpoints retain their own vocabulary. Newly resolved labels
        # (e.g. EF versus UEF) use the existing unknown ID if not trained there.
        schema = static_schema()["fields"]
        for j, column in enumerate(self.categorical_columns):
            current = tuple(schema[column]["categories"])
            saved = self.category_specs[j].categories
            if current == saved:
                continue
            categories[:, j] = torch.where(categories[:, j] < len(saved) + 2, categories[:, j], 0)
        for j, name in enumerate(self.extras, len(self.categorical_columns)):
            source, statuses = _source(rows, name)
            labels = source.astype("string").str.replace(r"\.0$", "", regex=True)
            mapping = {value: i + 2 for i, value in enumerate(self.category_specs[j].categories)}
            ids = labels.map(mapping)
            invalid = statuses.eq(0) & ids.isna()
            if invalid.any():
                raise ValueError(f"Unsupported canonical option {name}: {labels[invalid].unique()}")
            encoded = np.where(statuses.eq(2), 0, np.where(statuses.eq(1), 1, ids.fillna(0)))
            categories[:, j] = torch.as_tensor(encoded.astype(np.int16), device=device)
        features = FeatureBatch.from_rows(
            rows,
            monthly_temperature_c=torch.as_tensor(monthly_temperature_c),
            device=device,
        )
        # The physical decoder above already validates these source choices.
        occupants, _ = _source(rows, "in.occupants")
        labels = occupants.astype("string").str.replace(r"\.0$", "", regex=True)
        vacant = torch.as_tensor(labels.eq("0").to_numpy(dtype=bool), device=device)
        if not retain_source_rows:
            features = features.compact()
        return CompiledStatic(features, numeric, categories, vacant)
