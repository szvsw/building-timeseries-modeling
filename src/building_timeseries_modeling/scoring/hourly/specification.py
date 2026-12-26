"""Validated analysis selections for scoring full hourly trajectories."""

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from ...evaluation import HourlyTargets
from ...releases import _path
from ..specification import Histogram, _Loader
from .temperature_windows import TemperatureWindows


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Targets(Options):
    targets: list[str] | Literal["all"]

    @property
    def columns(self) -> list[str]:
        return list(HourlyTargets.names) if self.targets == "all" else self.targets

    @model_validator(mode="after")
    def validate_columns(self) -> Self:
        if (
            not self.columns
            or set(self.columns).difference(HourlyTargets.names)
            or len(self.columns) != len(set(self.columns))
        ):
            raise ValueError("Select distinct known targets")
        return self


Quantile = Annotated[float, Field(ge=0, le=1)]


class DailyPeak(Targets):
    operation: Literal["daily_peak"]
    at_reference_hour: bool = False
    quantiles: list[Quantile] = Field(default=[0.05, 0.25, 0.5, 0.75, 0.95], min_length=1)


class Errors(Targets):
    operation: Literal["hourly_errors"]
    signed: Histogram
    absolute: Histogram


class Duration(Targets):
    operation: Literal["wasserstein_1"]
    quantiles: list[Quantile] = Field(default=[0.05, 0.25, 0.5, 0.75, 0.95], min_length=1)


class Exposure(Options):
    operation: Literal["overheating"]
    thresholds_c: list[FiniteFloat] = Field(min_length=1)


class ResetAge(Options):
    operation: Literal["reset_age"]
    control_cadences: list[Annotated[int, Field(gt=0, le=8760)]] = Field(default_factory=list)


Operation = Annotated[
    DailyPeak | Errors | Duration | Exposure | ResetAge | TemperatureWindows,
    Field(discriminator="operation"),
]


class HourlySuite(Options):
    """Chronological analyses of selected cases, sharing one pass over saved predictions."""

    kind: Literal["hourly"] = "hourly"
    version: Literal[1] = 1
    models: list[str] = ["all"]
    variants: list[str] = ["all"]
    population: Literal["primary", "complete_panel", "all_available"] = "primary"
    period_balance: Literal["current_future", "observed"] = "current_future"
    periods: list[Literal["current", "mid", "late"]] = ["current", "mid", "late"]
    states: list[Literal["baseline", "upgraded"]] = ["baseline", "upgraded"]
    analyses: dict[str, Operation] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        names = {"coverage", "membership"}
        for key, item in self.analyses.items():
            _path(key)
            if "/" in key or not key.replace("-", "_").isidentifier():
                raise ValueError("Use simple analysis names")
            outputs = {key}
            if isinstance(item, Errors):
                outputs.add(key + "_by_zone")
            if isinstance(item, TemperatureWindows):
                outputs.update([key + "_events", key + "_by_cooling", key + "_hourly"])
                if item.weather_demand:
                    outputs.add(key + "_demand")
            if isinstance(item, ResetAge) and len(item.control_cadences) != len(
                set(item.control_cadences)
            ):
                raise ValueError("Duplicate reset control cadence")
            if isinstance(item, DailyPeak):
                outputs.update([key + "_scores", key + "_quantiles"])
            if isinstance(item, (DailyPeak, Duration)) and item.quantiles != sorted(
                set(item.quantiles)
            ):
                raise ValueError("Expected distinct increasing quantiles")
            if isinstance(item, Exposure) and len(set(item.thresholds_c)) != len(item.thresholds_c):
                raise ValueError("Duplicate exposure thresholds")
            if names & {name.lower() for name in outputs}:
                raise ValueError("Output name collision")
            names.update(name.lower() for name in outputs)
        for labels in (self.models, self.variants, self.periods, self.states):
            if not labels or len(labels) != len(set(labels)):
                raise ValueError("Expected a nonempty selection without duplicates")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Read an explicit list of operations. Reject duplicate analysis names."""
        try:
            return cls.model_validate(
                yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
            )
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid suite YAML: {exc}") from exc

    def select(
        self,
        names: list[str] | None = None,
        *,
        periods: list[str] | None = None,
        states: list[str] | None = None,
        targets: list[str] | None = None,
    ) -> Self:
        """Narrow an hourly suite. Whole-window and reset operations have fixed channels."""
        data = self.model_dump()
        for key, wanted in (("periods", periods), ("states", states)):
            if wanted and wanted != ["all"]:
                if set(wanted) - set(data[key]):
                    raise ValueError(f"Select {key} present in the suite")
                data[key] = wanted
        if names and names != ["all"]:
            if not set(names) <= self.analyses.keys() or len(set(names)) != len(names):
                raise ValueError("Select distinct analyses present in the suite")
            data["analyses"] = {name: data["analyses"][name] for name in names}
        if targets and targets != ["all"]:
            if set(targets) - set(HourlyTargets.names):
                raise ValueError("Unknown target")
            for name, params in list(data["analyses"].items()):
                op = self.analyses[name]
                if not isinstance(op, Targets):
                    raise ValueError(
                        f"{name} uses fixed channels. Select its analyses without --targets"
                    )
                params["targets"] = [t for t in op.columns if t in targets]
                if not params["targets"]:
                    del data["analyses"][name]
        return type(self).model_validate(data)

    def resolve_weather(self, enabled: bool) -> tuple[Self, list[str]]:
        """Keep annual and interruption results when weather queries are disabled."""
        resolved = self.analyses.copy()
        skipped = []
        for name, op in self.analyses.items():
            if isinstance(op, TemperatureWindows) and op.queries and not enabled:
                skipped.extend(f"{name}.{q.name}" for q in op.queries)
                resolved[name] = op.model_copy(
                    update={"queries": [], "cold_queries": [], "weather_demand": False}
                )
        return self.model_copy(update={"analyses": resolved}), skipped
