"""Local, immutable annual runs grouped by predictor and reset cadence."""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..assets import _digest
from ..evaluation import HourlyTargets
from ..inference.annual_results import AnnualRun
from ..releases import RELEASES, _choices, _path


@dataclass(frozen=True)
class Configuration:
    """A predictor under one rollout policy, e.g. GRU-EH-24-L with reset-25h."""

    model: str
    short_name: str
    variant: str


def _check_run(run: AnnualRun) -> None:
    m = run.manifest
    reset = m["reset_every_hours"]
    expected = "continuous" if reset is None else f"reset-{reset}h"
    if (reset is not None and (type(reset) is not int or reset <= 0)) or m["variant"] != expected:
        raise ValueError(f"Inconsistent reset cadence in {run.root}")
    if (
        m["clock"] != "2018-local-standard"
        or m["first_hour_end"] != 1
        or m["history"] != "repeat-january-1"
        or m["targets"] != dict(zip(HourlyTargets.names, HourlyTargets.units, strict=True))
    ):
        raise ValueError(f"Incompatible clock, history or targets in {run.root}")
    if (
        not m["models"]
        or run.cases.empty
        or run.cases.index.hasnans
        or m["selected_cases"] != len(run.cases)
        or m["available_references"] != run.cases.status.eq("ready").sum()
    ):
        raise ValueError(f"Inconsistent case or model inventory in {run.root}")


def _check_cases(runs: tuple[AnnualRun, ...]) -> pd.DataFrame:
    # Variants usually repeat identical case files. A smaller selection can renumber
    # its prediction row groups, but each shared case must retain its reference identity.
    distinct = {r.manifest["files"]["cases.parquet"]["sha256"]: r.cases for r in runs}
    cases = pd.concat(distinct.values()).drop(columns="prediction_group", errors="ignore")
    duplicate = cases.index.duplicated()
    unique = cases.loc[~duplicate]
    if duplicate.any():
        more = cases.loc[duplicate]
        if not unique.loc[more.index].equals(more):
            raise ValueError("Inconsistent case metadata across prediction runs")
    if unique.duplicated(["building_id", "period", "state_kind"]).any():
        raise ValueError("Multiple case IDs for the same dwelling condition")
    return unique[["building_id", "construction_amy_id", "period", "state_kind"]]


class PredictionCollection:
    """Read one run or a directory of runs with one or two levels of subdirectories.

    Opening verifies case files against trusted local manifests. Hourly and summary
    files can be downloaded selectively. AnnualRun verifies them on first use.
    All locations may contribute different subsets of cases and configurations.
    """

    @classmethod
    def open(cls, path: str | Path) -> "PredictionCollection":
        root = Path(path)
        manifests = [root / "manifest.json"]
        if not manifests[0].is_file():
            manifests = sorted([*root.glob("*/manifest.json"), *root.glob("*/*/manifest.json")])
        if not manifests:
            raise ValueError(f"No completed annual runs under {root}")
        try:
            return cls(root, tuple(AnnualRun(p.parent) for p in manifests))
        except KeyError as exc:
            raise ValueError(f"Missing field {exc} in annual runs under {root}") from exc

    def __init__(self, root: Path, runs: tuple[AnnualRun, ...]):
        self.root = root
        self.runs = runs
        self.manifest_hashes = {
            p.relative_to(root).as_posix(): _digest(p)
            for p in (r.root / "manifest.json" for r in runs)
        }
        grouped: dict[Configuration, list[AnnualRun]] = defaultdict(list)
        records: dict[str, dict] = {}
        aliases: dict[str, str] = {}
        first = runs[0].manifest
        for run in runs:
            _check_run(run)
            m = run.manifest
            if any(m[k] != first[k] for k in ("reference_sha256", "reference_view")):
                raise ValueError("Prediction runs use different reference releases or views")
            for model, info in m["models"].items():
                if records.setdefault(model, info) != info or any(
                    not re.fullmatch("[a-f0-9]{64}", info.get(key, ""))
                    for key in ("checkpoint_sha256", "transforms_sha256")
                ):
                    raise ValueError(f"Invalid or inconsistent predictor identity for {model}")
                for alias in (model, info["short_name"]):
                    if aliases.setdefault(alias, model) != model:
                        raise ValueError(f"Ambiguous predictor name {alias}")
                grouped[Configuration(model, info["short_name"], m["variant"])].append(run)

        self._cases = _check_cases(runs)
        self._groups = {key: tuple(group) for key, group in grouped.items()}
        self.configurations = tuple(self._groups)
        # Several models often share exactly the same group of location runs.
        for group in set(self._groups.values()):
            ids = group[0].cases.index.append([r.cases.index for r in group[1:]])
            if not ids.is_unique:
                raise ValueError("Overlapping cases for the same model and variant")

    @property
    def locations(self) -> tuple[str, ...]:
        """Construction-weather locations represented by the supplied runs."""
        return tuple(sorted(self._cases.construction_amy_id.unique()))

    def at_location(self, site: str) -> "PredictionCollection":
        """Keep runs containing this location. A single run may still cover several sites."""
        runs = tuple(r for r in self.runs if r.cases.construction_amy_id.eq(site).any())
        if not runs:
            raise ValueError(f"No predictions for location {site}")
        return self if len(runs) == len(self.runs) else PredictionCollection(self.root, runs)

    def runs_for(self, config: Configuration) -> tuple[AnnualRun, ...]:
        """Return disjoint runs for one configuration."""
        return self._groups[config]

    def select(
        self, models: list[str] | None = None, variants: list[str] | None = None
    ) -> tuple[Configuration, ...]:
        """Intersect model IDs or short names with variants, retaining separate cadences."""
        names = {name for c in self.configurations for name in (c.model, c.short_name)}
        selected = _choices(models or [], names)
        modes = _choices(variants or [], {c.variant for c in self.configurations})
        result = tuple(
            c
            for c in self.configurations
            if c.variant in modes and (c.short_name in selected or c.model in selected)
        )
        if not result:
            raise ValueError("No model configurations match the requested variants")
        return result

    def describe(self) -> str:
        """Inventory local file counts without reading prediction or summary data."""
        cases = self._cases
        pins = {r.manifest.get("checkpoint_manifest_sha256") for r in self.runs}
        pin = next(iter(pins)) if len(pins) == 1 else None
        releases = {sha: name for name, (_, sha) in RELEASES.items()}
        checkpoints = releases.get(pin, pin) if pin else "individual predictor hashes"
        lines = [
            f"Models {len({c.model for c in self.configurations}):,}   "
            f"Configurations {len(self.configurations):,}   "
            f"Locations {cases.construction_amy_id.nunique():,}   "
            f"Dwellings {cases.building_id.nunique():,}   Cases {len(cases):,}",
            f"Conditions {len(cases[['period', 'state_kind']].drop_duplicates())}   "
            f"Reference view {self.runs[0].manifest['reference_view']}   "
            f"Checkpoints {checkpoints}",
            "Files present / recorded (verified on read)",
            f"{'Model':16} {'Variant':14} {'Cases':>9} {'Summaries':>12} {'Hourly':>12}",
        ]
        for config, runs in self._groups.items():
            counts = []
            for product in ("summaries", "hourly"):
                files = [
                    run.root / _path(name)
                    for run in runs
                    for name in run.manifest["files"]
                    if name.startswith(f"{config.model}/{product}/")
                ]
                counts.append(f"{sum(p.is_file() for p in files)}/{len(files)}" if files else "-")
            lines.append(
                f"{config.short_name:16} {config.variant:14} "
                f"{sum(len(r.cases) for r in runs):9,} {counts[0]:>12} {counts[1]:>12}"
            )
        return "\n".join(lines)
