"""Screen saved indoor-heat measurements across disjoint hourly location results."""

import json
import re
from pathlib import Path
from typing import Literal, Self

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from ..assets import _digest
from ..releases import _path
from ._artifacts import write_manifest
from .screening import reconstruction, screening
from .specification import _Loader

type Measure = Literal["degree_hours", "hours_above", "longest_run_hours"]

_CELL = ["period", "state_kind"]
_MODEL = ["short_name", "variant"]


def _outage(name: str) -> bool:
    return name == "active_outage" or bool(re.fullmatch(r"first_[1-9][0-9]*h", name))


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Rule(_Options):
    violations: list[FiniteFloat] = Field(default_factory=list)
    grid: tuple[int, int, int] | None = None
    curves: list[FiniteFloat] = Field(default_factory=list)

    @property
    def levels(self) -> list[float]:
        if self.grid is None:
            return self.violations
        start, end, step = self.grid
        return list(range(start, end + 1, step))

    @model_validator(mode="after")
    def check(self) -> Self:
        if bool(self.violations) == bool(self.grid):
            raise ValueError("Specify either violations or an inclusive integer grid")
        if self.grid and (self.grid[2] <= 0 or self.grid[1] < self.grid[0]):
            raise ValueError("Invalid violation grid")
        levels = self.levels
        if levels != sorted(set(levels)) or levels[0] < 0 or not set(self.curves).issubset(levels):
            raise ValueError(
                "Expected increasing nonnegative violations containing each requested curve"
            )
        return self


class Query(_Options):
    """One weather, annual or cooling interruption window from the hourly results."""

    population: Literal["all", "absent", "equipped", "disabled_all_year"] | None = None
    thresholds_c: list[FiniteFloat] = Field(min_length=1)
    rules: dict[Measure, Rule] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        if len(set(self.thresholds_c)) != len(self.thresholds_c):
            raise ValueError("Duplicate temperature threshold")
        for key, rule in self.rules.items():
            if key != "degree_hours" and any(x != int(x) for x in rule.levels):
                raise ValueError("Use integer hour thresholds")
            if key == "longest_run_hours" and rule.levels[0] < 1:
                raise ValueError("A run requires at least one hour")
        return self


class Model(_Options):
    model: str = Field(min_length=1)
    variant: str = Field(min_length=1)


class ExposureSuite(_Options):
    """Identify saved exposures and choose separate violation rules for each window."""

    kind: Literal["exposure"] = "exposure"
    version: Literal[1] = 1
    source: str = "temperature"
    configurations: list[Model] = Field(min_length=1)
    recall_targets: list[FiniteFloat] = Field(min_length=1)
    best_at_recall: bool = False
    analyses: dict[str, Query] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        _path(self.source)
        if "/" in self.source or not self.source.replace("-", "_").isidentifier():
            raise ValueError("Use the name of a temperature_windows analysis")
        for name, query in self.analyses.items():
            if name == "cooling_outage":
                raise ValueError("Use active_outage for interruptions with prior cooling")
            if _outage(name) and query.population is not None:
                raise ValueError("Interruption windows already require equipped systems")
            if not _outage(name) and query.population is None:
                raise ValueError(f"Choose a cooling population explicitly for {name}")
        targets = self.recall_targets
        if targets != sorted(set(targets)) or not 0 < targets[0] <= targets[-1] <= 1:
            raise ValueError("Choose distinct increasing recall targets in (0,1]")
        if len({(cfg.model, cfg.variant) for cfg in self.configurations}) != len(
            self.configurations
        ):
            raise ValueError("Duplicate configuration")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a validated suite from a local file, rejecting duplicate YAML keys."""
        try:
            return cls.model_validate(
                yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
            )
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid exposure YAML: {error}") from error


def _location(path: Path, members: pd.DataFrame, suite: ExposureSuite) -> pd.DataFrame:
    """Check each requested combination of model, window and threshold before filtering."""
    measures = {"max_c", *(field for q in suite.analyses.values() for field in q.rules)}
    columns = [
        *_MODEL,
        "case_id",
        "query",
        "threshold_c",
        "status",
        "cooling_availability",
        "n_hours",
        *(f"{side}_{name}" for side in ("reference", "prediction") for name in sorted(measures)),
    ]
    outages = [name for name in suite.analyses if _outage(name)]
    if outages:
        columns.extend(["eligibility", "scheduled_hours"])
    filters = [
        [
            ("direction", "==", "above"),
            ("query", "==", window),
            ("threshold_c", "in", spec.thresholds_c),
        ]
        for window, spec in suite.analyses.items()
    ]
    data = pd.read_parquet(path, columns=columns, filters=filters)
    requested = {(cfg.model, cfg.variant) for cfg in suite.configurations}
    data = data.loc[pd.MultiIndex.from_arrays([data.short_name, data.variant]).isin(requested)]
    keys = [*_MODEL, "query", "threshold_c"]
    sizes = data.groupby(keys, observed=True).size()
    for window, spec in suite.analyses.items():
        for level in spec.thresholds_c:
            for model, variant in requested:
                if sizes.get((model, variant, window, level), 0) != len(members):
                    raise ValueError(
                        f"Missing or repeated rows for {model}/{variant}/{window}/{level} at {path}"
                    )
    if not data.case_id.isin(members.index).all() or data.duplicated([*keys, "case_id"]).any():
        raise ValueError(f"Invalid temperature case keys at {path}")

    # Installed equipment and scheduled interruptions are independent of model and window.
    fields = ["case_id", "cooling_availability"]
    if outages:
        fields.append("scheduled_hours")
    equipment = data[fields].drop_duplicates()
    if len(equipment) != len(members) or equipment.isna().to_numpy().any():
        raise ValueError(f"Inconsistent cooling equipment or schedules at {path}")
    if not equipment.cooling_availability.isin(["equipped", "absent", "disabled_all_year"]).all():
        raise ValueError(f"Unknown cooling availability at {path}")
    selected = pd.Series(False, index=data.index)
    for name, query in suite.analyses.items():
        include = data["query"].eq(name)
        if _outage(name):
            include &= data.cooling_availability.eq("equipped") & data.scheduled_hours.gt(0)
        elif query.population != "all":
            include &= data.cooling_availability.eq(query.population)
        selected |= include
    rows = data.loc[selected].join(members[["building_id", *_CELL]], on="case_id", validate="m:1")
    if not outages:
        rows["eligibility"] = rows.status
    if rows[["status", "eligibility"]].isna().to_numpy().any():
        raise ValueError(f"Missing exposure status at {path}")
    return rows


def _pools(
    data: pd.DataFrame, suite: ExposureSuite, panel: pd.DataFrame, minimum_outage_hours: int
) -> pd.DataFrame:
    """Count one case per window, across both bases and every configuration."""
    counts = []
    for window, query in suite.analyses.items():
        block = data.loc[data["query"].eq(window)]
        cases = block.drop_duplicates("case_id")
        if len(block) != len(cases) * len(query.thresholds_c) * len(suite.configurations):
            raise ValueError(f"Inconsistent population in {window}")
        if len(block.drop_duplicates(["case_id", "status", "eligibility", "n_hours"])) != len(
            cases
        ):
            raise ValueError(f"Inconsistent eligibility in {window}")
        eligible = cases.loc[cases.status.eq("complete")]
        if window == "active_outage" and (
            not eligible.n_hours.eq(eligible.scheduled_hours).all()
            or not eligible.n_hours.ge(minimum_outage_hours).all()
            or not eligible.eligibility.eq("eligible").all()
        ):
            raise ValueError("Invalid complete active interruption")
        if _outage(window) and window != "active_outage":
            n_hours = int(window.removeprefix("first_").removesuffix("h"))
            if (
                not eligible.n_hours.eq(n_hours).all()
                or not eligible.scheduled_hours.ge(n_hours).all()
                or not eligible.eligibility.eq("eligible").all()
            ):
                raise ValueError(f"Invalid complete onset window in {window}")

        def count(group, period, state, query_name=window):
            return dict(
                query=query_name,
                period=period,
                state_kind=state,
                n_cases=len(group),
                n_dwellings=group.building_id.nunique(),
                n_locations=panel.loc[group.case_id, "construction_amy_id"].nunique(),
            )

        counts.append(count(eligible, "all", "all"))
        for period, state in panel[_CELL].drop_duplicates().itertuples(index=False, name=None):
            group = eligible.loc[eligible.period.eq(period) & eligible.state_kind.eq(state)]
            counts.append(count(group, period, state))
    return pd.DataFrame(counts)


def _best_at_recall(curves: pd.DataFrame, targets: list[float]) -> pd.DataFrame:
    """Compare the best attainable precision and F1 for selected empirical PR curves."""
    if curves.empty:
        return pd.DataFrame()
    keys = ["query", *_CELL, "threshold_c", *_MODEL, "quantity", "violation"]
    result = []
    # The first eligible maximum has the fewest flags because decisions descend.
    for floor in targets:
        feasible = curves.loc[curves.recall.ge(floor)]
        if feasible.empty:
            continue
        for metric in ("precision", "f1"):
            best = feasible.groupby(keys, sort=False)[metric].idxmax()
            result.append(feasible.loc[best].assign(recall_target=floor, maximize=metric))
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame()


def _scores(suite: ExposureSuite, rows: pd.DataFrame):
    """Pool all locations before computing ranks within each physical state and period."""
    coverage, regression = [], []
    results: dict[str, list[pd.DataFrame]] = {k: [] for k in ("matched", "recall", "curves")}
    for window, spec in suite.analyses.items():
        block = rows.loc[rows["query"].eq(window)]
        for cell, part in block.groupby(["period", "state_kind", "threshold_c"]):
            assert isinstance(cell, tuple)
            period, state, t = cell
            labels = dict(
                sample="locations", query=window, period=period, state_kind=state, threshold_c=t
            )
            fields = [
                "status",
                "eligibility",
                "reference_max_c",
                *(f"reference_{k}" for k in spec.rules),
            ]
            common = None
            for cfg in suite.configurations:
                data = (
                    part.loc[part.short_name.eq(cfg.model) & part.variant.eq(cfg.variant)]
                    .set_index("case_id", verify_integrity=True)
                    .sort_index()
                )
                if data.empty:
                    raise ValueError("Missing configured model")
                if common is None:
                    common = data[fields]
                    for (status, why), group in data.groupby(["status", "eligibility"]):
                        coverage.append(
                            dict(
                                **labels,
                                status=status,
                                reason=why,
                                n_cases=len(group),
                                n_dwellings=group.building_id.nunique(),
                            )
                        )
                elif not common.equals(data[fields]):
                    raise ValueError("Different model populations or references")
                data = data.loc[data.status.eq("complete")]
                if data.empty:
                    continue
                measures: list[Measure | Literal["max_c"]] = ["max_c", *spec.rules]
                for quantity in measures:
                    if quantity == "max_c" and t != spec.thresholds_c[0]:
                        continue
                    y, p = data["reference_" + quantity], data["prediction_" + quantity]
                    keys: dict = dict(
                        **labels, short_name=cfg.model, variant=cfg.variant, quantity=quantity
                    )
                    if quantity == "max_c":
                        keys["threshold_c"] = None
                    regression.append(dict(**keys, **reconstruction(y, p)))
                    if quantity == "max_c":
                        continue
                    rule = spec.rules[quantity]
                    compare = "ge" if quantity == "longest_run_hours" else "gt"
                    tables = screening(
                        y,
                        p,
                        violations=rule.levels,
                        comparator=compare,
                        recall_targets=suite.recall_targets,
                        curve_violations=rule.curves,
                    )
                    for name, table in zip(("matched", "recall", "curves"), tables, strict=True):
                        if len(table):
                            results[name].append(table.assign(**keys, comparator=compare))
    yield "coverage", pd.DataFrame(coverage)
    yield "reconstruction", pd.DataFrame(regression)
    for key, frames in results.items():
        yield key, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def reduce_exposure(inputs: list[Path], output: Path, suite: ExposureSuite) -> dict:
    """Pool one or more hourly site folders and write Parquet tables to a fresh directory.

    Inputs must use the same hourly suite, references and models. Only the selected
    window rows are pooled. This reads no original hourly traces or weather files.
    """
    from .hourly.reduce import _inputs
    from .hourly.specification import HourlySuite
    from .hourly.temperature_windows import TemperatureWindows

    if output.exists():
        raise FileExistsError(output)
    report, panel, _ = _inputs(inputs)
    available = {(c["short_name"], c["variant"]) for c in report["configurations"]}
    if missing := {(c.model, c.variant) for c in suite.configurations} - available:
        raise ValueError(f"Configurations missing from hourly inputs: {sorted(missing)}")
    specification = HourlySuite.from_yaml(inputs[0] / "specification.yaml")
    source = specification.analyses.get(suite.source)
    if not isinstance(source, TemperatureWindows):
        raise ValueError(f"Expected temperature_windows for {suite.source}")
    if (
        any("longest_run_hours" in q.rules for q in suite.analyses.values())
        and not source.longest_run
    ):
        raise ValueError("Duration rules require longest_run: true during hourly scoring")
    if any(_outage(key) for key in suite.analyses) and not source.onset_hours:
        raise ValueError("Interruption screening requires hourly onset windows")
    hot = {q.name for q in source.queries} - set(source.cold_queries)
    for name, query in suite.analyses.items():
        if not _outage(name) and name != "annual" and name not in hot:
            raise ValueError(f"Missing hot-weather window {name} in hourly scoring")
        if not set(query.thresholds_c).issubset(source.thresholds_c):
            raise ValueError(f"Missing temperature threshold for {name} in hourly scoring")
    filename = f"{suite.source}.parquet"
    sites = panel.groupby("construction_amy_id")
    frames = []
    for root, site in zip(inputs, report["location_manifests"], strict=True):
        manifest = json.loads((root / "manifest.json").read_bytes())
        if filename not in manifest["outputs"]:
            raise ValueError(f"Missing {filename} in outputs for {site}")
        frames.append(_location(root / filename, pd.DataFrame(sites.get_group(site)), suite))
    data = pd.concat(frames, ignore_index=True)
    del frames
    pools = _pools(data, suite, panel, source.minimum_outage_hours)
    tables = dict(_scores(suite, data))
    tables["pools"] = pools
    if suite.best_at_recall:
        tables["best_at_recall"] = _best_at_recall(tables["curves"], suite.recall_targets)
    output.mkdir(parents=True)
    report.update(
        cases=len(panel),
        dwellings=panel.building_id.nunique(),
        suite=suite.model_dump(),
        outputs={},
    )
    for name, table in tables.items():
        path = output / f"{name}.parquet"
        table.to_parquet(path, index=False, compression="zstd")
        report["outputs"][path.name] = dict(rows=len(table), sha256=_digest(path))
    return write_manifest(output, report)
