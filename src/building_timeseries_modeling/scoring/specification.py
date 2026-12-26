"""Explicit selections of implemented scientific operations, with safe YAML input."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..evaluation import HourlyTargets

PERIODS = ("current", "mid", "late")
STATES = ("baseline", "upgraded")
METRICS = ("mae", "rmse", "r2", "bias")
DIMENSIONS = (
    "period",
    "state_kind",
    "climate_zone",
    "retrofit_family",
    "product",
    "construction_amy_id",
    "upgrade",
    "gcm",
    "pathway",
)
SERIES = {
    "condition": "Individual dwelling-year",
    "retrofit": "Upgraded minus baseline under identical operating weather",
    "climate": "Future minus current for the same physical state",
    "combined": "Future upgraded minus current baseline",
}
OBSERVATIONS = {
    "hourly": "Matched local hour",
    "annual": "Complete year, energy (kWh) or mean temperature (degC)",
    "maximum": "Annual maximum of the selected series",
    "minimum": "Annual minimum of the selected series",
    "peak_change": "Difference of independent annual maxima (end minus start)",
}


def _check(values, choices, field: str) -> None:
    if not values or not set(values) <= set(choices) or len(values) != len(set(values)):
        raise ValueError(f"{field} must select distinct values from {', '.join(choices)}")


class Analysis(BaseModel):
    """One grouping of a quantity. Filters on paired series refer to the destination."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    description: str = ""
    series: Literal["condition", "retrofit", "climate", "combined"]
    quantity: Literal["hourly", "annual", "maximum", "minimum", "peak_change"]
    population: Literal["primary", "complete_panel", "all_available"] = "primary"
    period_balance: Literal["current_future", "observed"] = "current_future"
    targets: list[str] | Literal["all"] = "all"
    metrics: list[str] = Field(default_factory=lambda: list(METRICS))
    weighting: list[str]
    group_by: list[str] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=lambda: list(PERIODS))
    states: list[str] = Field(default_factory=lambda: list(STATES))

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.quantity == "peak_change" and self.series == "condition":
            raise ValueError("peak_change requires a paired series")
        if self.targets != "all":
            _check(self.targets, HourlyTargets.names, "targets")
        if self.group_by:
            _check(self.group_by, DIMENSIONS, "group_by")
        _check(self.periods, PERIODS, "periods")
        _check(self.states, STATES, "states")
        _check(self.metrics, METRICS, "metrics")
        basic = "equal_hour" if self.quantity == "hourly" else "equal_dwelling"
        _check(self.weighting, [basic, "equal_climate_zone"], "weighting")
        return self

    @property
    def grouping(self) -> str:
        return "+".join(self.group_by) or "pooled"

    def describe(self, name: str) -> str:
        details = {
            "Series": SERIES[self.series],
            "Observation": OBSERVATIONS[self.quantity],
            "Population": self.population,
            "Periods": ", ".join(self.periods),
            "States": ", ".join(self.states),
            "Targets": "all" if self.targets == "all" else ", ".join(self.targets),
            "Grouping": self.grouping,
            "Weighting": ", ".join(self.weighting),
            "Period balance": self.period_balance,
            "Metrics": ", ".join(self.metrics),
            "Requires": "Annual endpoint summaries"
            if self.quantity == "peak_change"
            else "Condition summaries"
            if self.series == "condition"
            else "Paired summaries",
        }
        heading = name + ("\n" + self.description.strip() if self.description else "")
        return heading + "\n" + "\n".join(f"  {key:<16} {value}" for key, value in details.items())


class _Loader(yaml.SafeLoader):
    """Catch accidental duplicate analyses or silently overwritten settings."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key near line {node.start_mark.line + 1}")
        return mapping


class ScoringSuite(BaseModel):
    """A named set of independently runnable analyses. YAML defaults expand once."""

    model_config = ConfigDict(extra="forbid")
    name: str = "custom"
    version: Literal[1] = 1
    analyses: dict[str, Analysis] = Field(min_length=1)

    @model_validator(mode="after")
    def check_names(self) -> Self:
        import re

        for key, analysis in self.analyses.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", key):
                raise ValueError(f"Invalid analysis name {key!r}")
            if analysis.name is not None and analysis.name != key:
                raise ValueError(f"Mismatched analysis name {key!r}")
        return self

    @classmethod
    def overview(cls) -> Self:
        return cls(
            name="overview",
            analyses={
                "hourly-accuracy": Analysis(
                    series="condition",
                    quantity="hourly",
                    group_by=["period", "state_kind"],
                    weighting=["equal_hour", "equal_climate_zone"],
                ),
            },
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        try:
            spec = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid suite YAML: {error}") from error
        if not isinstance(spec, dict) or not isinstance(spec.get("analyses"), dict):
            raise ValueError("Expected a suite with an analyses mapping")
        defaults = spec.pop("defaults", {})
        if not isinstance(defaults, dict) or not all(
            isinstance(a, dict) for a in spec["analyses"].values()
        ):
            raise ValueError("Expected mappings for defaults and individual analyses")
        spec["analyses"] = {k: defaults | a for k, a in spec["analyses"].items()}
        return cls.model_validate(spec)

    def select(
        self,
        names: list[str] | None = None,
        *,
        periods: list[str] | None = None,
        states: list[str] | None = None,
        targets: list[str] | None = None,
    ) -> Self:
        """Intersect user filters with each analysis. Never broaden a suite's scope."""
        if names and names != ["all"]:
            _check(names, self.analyses, "analyses")
        else:
            names = list(self.analyses)
        chosen = {}
        for key in names:
            data = self.analyses[key].model_dump()
            for field, values, choices in (
                ("periods", periods, PERIODS),
                ("states", states, STATES),
                ("targets", targets, HourlyTargets.names),
            ):
                if values and values != ["all"]:
                    _check(values, choices, field)
                    options = choices if data[field] == "all" else data[field]
                    data[field] = [x for x in options if x in values]
            if data["periods"] and data["states"] and data["targets"]:
                chosen[key] = Analysis.model_validate(data)
        if not chosen:
            raise ValueError("No analyses match the selection")
        return type(self)(name=self.name, version=self.version, analyses=chosen)
