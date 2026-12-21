"""Optional, serialized static-input projections before fitting normalization.

Preparation and physical accounting retain their full source contract. A view
defines only which numeric quantities and category distinctions reach the NN.
Lookups contain fixed source-option semantics, never fitted population values.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor, nn

from ..features import ModelInputs
from ..resstock.encoding import CategorySpec, StaticLayout


class NumericLookup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    name: str
    source: str
    unit: str
    values: tuple[float, ...]
    statuses: tuple[Literal[0, 1, 2], ...]

    @model_validator(mode="after")
    def validate_table(self) -> NumericLookup:
        if len(self.values) != len(self.statuses) or self.statuses[:2] != (2, 1):
            raise ValueError("Numeric lookup must retain unknown and not-applicable codes")
        return self


class CategoricalLookup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    output: CategorySpec
    sources: tuple[str, ...]
    codes: tuple[int, ...]


class StaticViewSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    numeric_sources: tuple[str, ...]
    numeric_lookups: tuple[NumericLookup, ...] = ()
    categorical: tuple[CategoricalLookup, ...]

    @property
    def numeric_names(self) -> tuple[str, ...]:
        return self.numeric_sources + tuple(x.name for x in self.numeric_lookups)

    @property
    def numeric_width(self) -> int:
        return 3 * len(self.numeric_names)

    @property
    def category_specs(self) -> tuple[CategorySpec, ...]:
        return tuple(x.output for x in self.categorical)

    @model_validator(mode="after")
    def unique_names(self) -> StaticViewSpec:
        names = self.numeric_names + tuple(x.name for x in self.category_specs)
        if not names or len(names) != len(set(names)):
            raise ValueError("Static view names must be nonempty and unique")
        return self


class StaticView(nn.Module):
    """Raw full-layout inputs -> compact raw inputs, with separate N/A/unknown.

    Numeric order is values, N/A flags, unknown flags. Direct quantities remain
    differentiable. Dynamic histories are passed through without copying.
    Small loops are over feature definitions, never over buildings/examples.
    """

    direct: Tensor
    lookup_columns: Tensor
    lookup_offsets: Tensor
    lookup_values: Tensor
    lookup_status: Tensor

    def __init__(self, spec: StaticViewSpec, layout: StaticLayout):
        super().__init__()
        self.spec = spec
        self.source_numeric_count = len(layout.numeric_columns)
        names = layout.numeric_names[: self.source_numeric_count]
        categories = {x.name: (i, x.size) for i, x in enumerate(layout.category_specs)}
        direct = [names.index(name) for name in spec.numeric_sources]
        self.register_buffer("direct", torch.tensor(direct, dtype=torch.long))
        columns, offsets, values, statuses = [], [], [], []
        for feature in spec.numeric_lookups:
            column, size = categories[feature.source]
            if len(feature.values) != size:
                raise ValueError(f"Wrong numeric lookup size for {feature.name}")
            columns.append(column)
            offsets.append(len(values))
            values.extend(feature.values)
            statuses.extend(feature.statuses)
        for name, data, dtype in (
            ("lookup_columns", columns, torch.long),
            ("lookup_offsets", offsets, torch.long),
            ("lookup_values", values, torch.float32),
            ("lookup_status", statuses, torch.long),
        ):
            self.register_buffer(name, torch.tensor(data, dtype=dtype))
        self.category_columns: list[tuple[int, ...]] = []
        self.category_sizes: list[tuple[int, ...]] = []
        for i, feature in enumerate(spec.categorical):
            columns_and_sizes = [categories[name] for name in feature.sources]
            sizes = tuple(x[1] for x in columns_and_sizes)
            if not sizes or math.prod(sizes) != len(feature.codes):
                raise ValueError(f"Wrong categorical lookup size for {feature.output.name}")
            if min(feature.codes) < 0 or max(feature.codes) >= feature.output.size:
                raise ValueError(f"Invalid category code for {feature.output.name}")
            self.category_columns.append(tuple(x[0] for x in columns_and_sizes))
            self.category_sizes.append(sizes)
            self.register_buffer(
                f"category_table_{i}", torch.tensor(feature.codes, dtype=torch.long)
            )

    def forward(self, inputs: ModelInputs) -> ModelInputs:
        n = self.source_numeric_count
        values = inputs.static.index_select(1, self.direct)
        na = inputs.static.index_select(1, self.direct + n)
        unknown = inputs.static.index_select(1, self.direct + 2 * n)
        if self.spec.numeric_lookups:
            keys = inputs.categorical.index_select(1, self.lookup_columns).long()
            keys = keys + self.lookup_offsets
            status = self.lookup_status[keys]
            derived = torch.where(status == 0, self.lookup_values[keys], torch.nan)
            values = torch.cat((values, derived), 1)
            na = torch.cat((na, (status == 1).to(na.dtype)), 1)
            unknown = torch.cat((unknown, (status == 2).to(unknown.dtype)), 1)
        categories = []
        for i, (columns, sizes) in enumerate(
            zip(self.category_columns, self.category_sizes, strict=True)
        ):
            key = inputs.categorical[:, columns[0]].long()
            for column, size in zip(columns[1:], sizes[1:], strict=True):
                key = key * size + inputs.categorical[:, column].long()
            categories.append(getattr(self, f"category_table_{i}")[key])
        categorical = (
            torch.stack(categories, 1)
            if categories
            else inputs.categorical.new_empty((len(values), 0))
        )
        return ModelInputs(torch.cat((values, na, unknown), 1), categorical, inputs.dynamic)
