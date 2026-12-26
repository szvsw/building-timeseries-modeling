"""Settings for nested coincident groups on a shared local-standard clock."""

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..specification import _Loader
from .metrics import METRICS


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Predictor(Options):
    model: str
    variant: str


_Count = Annotated[int, Field(gt=0, strict=True)]


class Sampling(Options):
    seed: int = Field(strict=True)
    draws_per_location: _Count
    group_sizes: list[_Count] = Field(min_length=1)


class Summary(Options):
    quantiles: list[float] = Field(min_length=1)


class AggregationSuite(Options):
    """Draw nested dwelling groups on the same current-weather clock."""

    kind: Literal["aggregation"] = "aggregation"
    name: str = "coincident-electricity"
    version: Literal[1] = 1
    population: Literal["primary"] = "primary"
    locations: Literal["aggregation", "available"] = "aggregation"
    period: Literal["current"] = "current"
    target: Literal["net_electricity"] = "net_electricity"
    configurations: list[Predictor] = Field(min_length=1)
    series: list[Literal["baseline", "upgraded", "retrofit_change"]] = Field(min_length=1)
    sampling: Sampling
    analyses: dict[str, list[str]] = Field(min_length=1)
    summary: Summary

    @model_validator(mode="after")
    def validate_choices(self) -> Self:
        if any(p.model in ("", "all") or p.variant in ("", "all") for p in self.configurations):
            raise ValueError("Select explicit model and variant pairs")
        if len({(p.model, p.variant) for p in self.configurations}) != len(self.configurations):
            raise ValueError("Repeated model and variant")
        sizes = self.sampling.group_sizes
        levels = self.summary.quantiles
        if sizes != sorted(set(sizes)) or levels != sorted(set(levels)):
            raise ValueError("Expected distinct increasing sizes and quantiles")
        if not all(0 <= x <= 1 for x in levels):
            raise ValueError("Invalid quantile")
        if len(self.series) != len(set(self.series)):
            raise ValueError("Repeated series")
        for key, values in self.analyses.items():
            if (
                not values
                or set(values) - set(METRICS.get(key, ()))
                or len(values) != len(set(values))
            ):
                raise ValueError(f"Invalid selection for {key}: {values}")
        return self

    @property
    def states(self) -> list[str]:
        if "retrofit_change" in self.series:
            return ["baseline", "upgraded"]
        return sorted(self.series)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Parse an aggregation suite, rejecting unknown or duplicate fields."""
        try:
            spec = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid aggregation suite YAML: {error}") from error
        return cls.model_validate(spec)
