"""Offline common building splits and available-case validation planning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from ..dataset import SourcePaths, read
from ..ml.prediction import seven_targets
from ..resstock.sources import FileBindings, ResStockSources, digest
from .selection import SelectionPolicy, stable_seed


class MixedSplitConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int = 20261103
    validation_fraction: float = Field(default=0.2, gt=0, lt=1)
    aggregation_groups: int = Field(default=30, ge=0)
    diversity_groups: int = Field(default=30, ge=0)
    aggregation_minimum: int = Field(default=1024, ge=1)
    preferred_large_maximum: int = Field(default=2500, ge=1)
    small_minimum: int = Field(default=50, ge=1)
    small_maximum: int = Field(default=300, ge=1)


@dataclass(frozen=True)
class MixedSplit:
    buildings: pd.DataFrame
    holdouts: pd.DataFrame
    aggregation: pd.DataFrame
    candidates: pd.DataFrame
    config: MixedSplitConfig

    def save(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=False)
        files = FileBindings()
        for name, table in (
            ("building-splits", self.buildings),
            ("weather-holdouts", self.holdouts),
            ("aggregation-cohorts", self.aggregation),
            ("amy-candidates", self.candidates),
        ):
            path = root / f"{name}.parquet"
            table.to_parquet(path, index=False)
            files.verify(path)
        report = {
            "contract": "mixed-building-split-v1",
            "status": "complete",
            "config": self.config.model_dump(),
            "files": files.hashes,
            "counts": {str(k): int(v) for k, v in self.buildings.role.value_counts().items()},
            "validation_budget": round(
                int(self.buildings.eligible.sum()) * self.config.validation_fraction
            ),
            "holdout_groups": {
                str(k): int(v) for k, v in self.holdouts.purpose.value_counts().items()
            },
            "held_buildings": int(self.buildings.held_amy.sum()),
            "by_climate_and_role": cast(
                pd.DataFrame,
                self.buildings.groupby(["climate_zone", "role"], as_index=False).agg(
                    buildings=("building_id", "size")
                ),
            ).to_dict("records"),
            "weather_claim": (
                "Construction-AMY-group disjoint buildings; raw-source aliases excluded. "
                "No cross-encoding numerical-disjointness claim."
            ),
            "annual_aggregation_capacity": "unverified; compacted baseline qualification only",
        }
        (root / "split.json").write_text(json.dumps(report, indent=2) + "\n")

    @classmethod
    def open(cls, root: Path) -> MixedSplit:
        report = json.loads((root / "split.json").read_text())
        files = FileBindings()
        expected = {PureWindowsPath(path).name: value for path, value in report["files"].items()}
        tables = [
            read(files.verify(root / f"{name}.parquet", expected[f"{name}.parquet"]))
            for name in (
                "building-splits",
                "weather-holdouts",
                "aggregation-cohorts",
                "amy-candidates",
            )
        ]
        return cls(
            tables[0],
            tables[1],
            tables[2],
            tables[3],
            MixedSplitConfig.model_validate(report["config"]),
        )


def baseline_coverage(paths: SourcePaths, buildings: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Qualify current baseline target presence from published compacted windows.

    No annual capacity claim: each target needs at least one finite trailing hour
    in its available 48-hour windows. Missing files fail instead of shrinking stock.
    """
    if output.exists():
        raise FileExistsError("Choose a fresh baseline coverage output")
    output.mkdir(parents=True)
    targets = seven_targets()
    names = [x.name for x in targets.outputs]
    columns = [x.source_column for x in targets.outputs]
    frames, refs = [], FileBindings()
    for i, ((state, puma), group) in enumerate(
        buildings.loc[buildings.eligible].groupby(["state", "puma"], sort=True)
    ):
        path = paths.data / f"windows/state={state}/upgrade=0/puma={puma}.parquet"
        frame = read(refs.verify(path), ["bldg_id", "window_id", "timestep", *columns])
        frame = frame.loc[frame.bldg_id.isin(group.building_id)].sort_values(
            ["bldg_id", "window_id", "timestep"]
        )
        if not frame.groupby(["bldg_id", "window_id"]).size().eq(192).all():
            raise ValueError("Malformed baseline qualification windows")
        values = frame[columns].to_numpy(dtype=np.float32).reshape(-1, 192, len(names))
        finite = np.isfinite(values)
        valid = np.logical_and.reduce(
            [finite[:, start : 192 - 3 + start] for start in range(4)]
        ).any(1)
        window = pd.DataFrame(valid, columns=pd.Index(names))
        window["building_id"] = frame.bldg_id.to_numpy()[::192]
        counts = window.groupby("building_id")[names].any().reset_index()
        counts = group[["building_id"]].merge(counts, on="building_id", how="left").fillna(False)
        counts["qualified"] = counts[names].all(axis=1)
        frames.append(counts)
        if i % 200 == 0:
            print(f"Baseline coverage: {i + 1} PUMAs", flush=True)
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(output / "coverage.parquet", index=False)
    refs.verify(output / "coverage.parquet")
    (output / "coverage.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "files": refs.hashes,
                "qualified": int(result.qualified.sum()),
                "population": len(result),
                "scope": "Compacted baseline availability; annual target capacity unverified",
            },
            indent=2,
        )
        + "\n"
    )
    return result


def make_mixed_split(
    buildings: pd.DataFrame, coverage: pd.DataFrame, config: MixedSplitConfig
) -> MixedSplit:
    rows = buildings.merge(
        coverage[["building_id", "qualified"]], on="building_id", how="left", validate="one_to_one"
    )
    rows["qualified"] = rows.qualified.fillna(False).astype(bool)
    eligible = rows.loc[rows.eligible]
    budget = round(len(eligible) * config.validation_fraction)
    climate_population = eligible.climate_zone.value_counts()
    candidates = []
    for amy, group in eligible.groupby("construction_amy_id", sort=True):
        counts = group.climate_zone.value_counts()
        candidates.append(
            {
                "construction_amy_id": amy,
                "buildings": len(group),
                "qualified": int(group.qualified.sum()),
                "climate_zone": counts.index[0],
                "climate_counts": json.dumps(
                    {str(k): int(v) for k, v in counts.items()}, sort_keys=True
                ),
            }
        )
    candidates = pd.DataFrame(candidates)
    held: list[dict] = []
    climate_held = dict.fromkeys(climate_population.index, 0)
    for purpose, count in (
        ("aggregation", config.aggregation_groups),
        ("weather_diversity", config.diversity_groups),
    ):
        pool = (
            candidates.loc[candidates.qualified.ge(config.aggregation_minimum)]
            if purpose == "aggregation"
            else candidates.loc[
                candidates.buildings.between(config.small_minimum, config.small_maximum)
            ]
        )
        pool = pool.assign(
            preferred=pool.buildings.gt(config.preferred_large_maximum)
            if purpose == "aggregation"
            else False
        )
        pool = pool.sort_values(["preferred", "buildings", "construction_amy_id"])
        selected = 0
        while selected < count:
            progressed = False
            for climate in sorted(climate_population.index):
                choices = pool.loc[pool.climate_zone.eq(climate)]
                for record in choices.to_dict("records"):
                    pool = pool.loc[pool.construction_amy_id.ne(record["construction_amy_id"])]
                    if any(x["construction_amy_id"] == record["construction_amy_id"] for x in held):
                        continue
                    counts = json.loads(record["climate_counts"])
                    if sum(x["buildings"] for x in held) + record["buildings"] > budget or any(
                        climate_held[c] + n > int(climate_population[c]) // 2
                        for c, n in counts.items()
                    ):
                        continue
                    record.update(
                        purpose=purpose,
                        selection_reason=(
                            "climate cycling; smallest feasible group; half-climate fitting floor"
                        ),
                    )
                    held.append(record)
                    for c, n in counts.items():
                        climate_held[c] += n
                    selected += 1
                    progressed = True
                    break
                if selected == count:
                    break
            if not progressed:
                break
    holdouts = pd.DataFrame(
        held, columns=pd.Index([*candidates.columns, "preferred", "purpose", "selection_reason"])
    )
    rows["held_amy"] = rows.eligible & rows.construction_amy_id.isin(holdouts.construction_amy_id)
    rows["role"] = np.where(rows.eligible, "train", "excluded")
    rows.loc[rows.held_amy, "role"] = "validation"
    remaining = budget - int(rows.held_amy.sum())
    # Water-fill climate quotas subject to leaving at least half of each climate
    # for fitting. Whole-AMY reservations are charged first, never added on top.
    assigned = rows.loc[rows.role.eq("validation")].climate_zone.value_counts().to_dict()
    additions = dict.fromkeys(climate_population.index, 0)
    while remaining:
        possible = [
            c
            for c, n in climate_population.items()
            if assigned.get(c, 0) + additions[c] < int(n) // 2
        ]
        if not possible:
            raise ValueError("Validation budget exceeds half-climate capacity")
        level = min(assigned.get(c, 0) + additions[c] for c in possible)
        for climate in sorted(c for c in possible if assigned.get(c, 0) + additions[c] == level):
            additions[climate] += 1
            remaining -= 1
            if not remaining:
                break
    for climate, count in additions.items():
        group = rows.loc[rows.role.eq("train") & rows.climate_zone.eq(climate)]
        # Proportional source-availability strata; independent seeded ranks keep
        # the split unrelated to subsequent panel case choices.
        rng = np.random.default_rng(stable_seed(config.seed, "building_split", str(climate)))
        order = group.assign(rank=rng.random(len(group))).sort_values(["source_future", "rank"])
        available_counts = order.source_future.value_counts().to_dict()
        future_n = round(count * available_counts.get(True, 0) / len(order)) if len(order) else 0
        selected = pd.concat(
            [
                order.loc[order.source_future].head(future_n),
                order.loc[~order.source_future].head(count - future_n),
            ]
        )
        if len(selected) != count:
            raise ValueError("Source-stratified split capacity mismatch")
        rows.loc[selected.index, "role"] = "validation"
    aggregate_amys = holdouts.loc[holdouts.purpose.eq("aggregation"), "construction_amy_id"]
    aggregation = rows.loc[
        rows.eligible & rows.qualified & rows.construction_amy_id.isin(aggregate_amys),
        ["building_id", "building_key", "state", "puma", "climate_zone", "construction_amy_id"],
    ].copy()
    aggregation["purpose"] = "validation_development"
    aggregation["annual_capacity_verified"] = False
    aggregation["baseline_locator"] = (
        "windows/state=" + aggregation.state + "/upgrade=0/puma=" + aggregation.puma + ".parquet"
    )
    if int(rows.role.eq("validation").sum()) != budget:
        raise AssertionError("Incorrect global validation budget")
    return MixedSplit(rows, holdouts, aggregation.reset_index(drop=True), candidates, config)


def plan_panel(
    sources: ResStockSources,
    split: MixedSplit,
    policy: SelectionPolicy,
    *,
    seed: int,
    pumas: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one recorded supported observation per validation building.

    Availability is examined before allocation; deficits remain explicit. Case
    selection sees no labels. Every held AMY receives current-weather coverage.
    """
    buildings = split.buildings.loc[split.buildings.role.eq("validation")].copy()
    if pumas is not None:
        buildings = buildings.loc[buildings.puma.isin(pumas)]
    leaves = policy.leaves()
    parts = []
    # Cache only candidate identities needed by the fixed building allocation.
    for leaf in leaves:
        groups = (
            [(None, buildings)]
            if leaf.source == "current"
            else buildings.groupby("puma", sort=True)
        )
        for puma, group in groups:
            available = sources.candidates(
                str(puma) if puma is not None else None,
                leaf,
                building_ids=group.building_id.to_numpy(),
            )
            available = available.loc[available.building_id.isin(group.building_id)]
            if len(available):
                parts.append(available)
        print(f"Panel candidates: {leaf.leaf_id}", flush=True)
    candidates = pd.concat(parts, ignore_index=True)
    selected, deficits = [], []
    for climate, members in buildings.groupby("climate_zone", sort=True):
        choices = candidates.loc[candidates.climate_zone.eq(climate)]
        assigned: set[int] = set()
        # Reserve a current case from each held AMY before balancing remaining cases.
        for amy in sorted(members.loc[members.held_amy, "construction_amy_id"].unique()):
            current = choices.loc[
                choices.source.eq("current") & choices.construction_amy_id.eq(amy)
            ]
            if current.empty:
                raise ValueError(f"Held AMY lacks a current validation case: {amy}")
            rng = np.random.default_rng(stable_seed(seed, "panel_amy", str(climate), str(amy)))
            row = current.iloc[[int(rng.integers(len(current)))]]
            selected.append(row)
            assigned.update(row.building_id)
        # Fill scarce leaves first. This avoids spending future-capable buildings
        # on plentiful current baseline cases before satisfying future requests.
        ordered = sorted(
            leaves,
            key=lambda leaf: (
                len(choices.loc[choices.leaf_id.eq(leaf.leaf_id)]) / leaf.probability,
                leaf.leaf_id,
            ),
        )
        for leaf in ordered:
            desired = round(len(members) * leaf.probability)
            available = choices.loc[
                choices.leaf_id.eq(leaf.leaf_id) & ~choices.building_id.isin(assigned)
            ].copy()
            rng = np.random.default_rng(
                stable_seed(seed, "panel_cases", str(climate), leaf.leaf_id)
            )
            available["rank"] = rng.random(len(available))
            # Cycle PUMAs/sites using within-site ranks; no city dominates first picks.
            available = available.sort_values("rank")
            available["site_order"] = available.groupby("puma").cumcount()
            picked = available.sort_values(["site_order", "rank"]).head(desired)
            selected.append(picked.drop(columns=["rank", "site_order"]))
            assigned.update(picked.building_id)
            deficits.append(
                {
                    "climate_zone": climate,
                    "leaf_id": leaf.leaf_id,
                    "requested": desired,
                    "chosen": len(picked),
                }
            )
        remaining = choices.loc[~choices.building_id.isin(assigned)].copy()
        rng = np.random.default_rng(stable_seed(seed, "panel_remainder", str(climate)))
        remaining["rank"] = rng.random(len(remaining))
        # These are pre-admission available-case allocations, not failed-case replacements.
        picked = remaining.sort_values("rank").drop_duplicates("building_id")
        selected.append(picked.drop(columns="rank"))
    result = (
        pd.concat(selected, ignore_index=True)
        .sort_values(["source", "upgrade", "puma", "building_id"])
        .reset_index(drop=True)
    )
    if result.building_id.duplicated().any() or set(result.building_id) != set(
        buildings.building_id
    ):
        raise ValueError("Panel must plan exactly one available case per validation building")
    result["observation_row"] = np.arange(len(result), dtype=np.int64)
    result["held_amy"] = result.building_id.isin(buildings.loc[buildings.held_amy, "building_id"])
    return cast(pd.DataFrame, result), pd.DataFrame(deficits)


def freeze_panel_plan(root: Path, split_root: Path) -> None:
    """Bind completed planned tables separately from execution progress receipts."""
    status = json.loads((root / "status.json").read_text())
    if status["status"] != "complete" or (root / "plan.json").exists():
        raise ValueError("Require a completed, not yet frozen panel plan")
    split = MixedSplit.open(split_root)
    observations = read(root / "evaluation-observations.parquet")
    validation = set(split.buildings.loc[split.buildings.role.eq("validation"), "building_id"])
    if observations.building_id.duplicated().any() or not set(observations.building_id).issubset(
        validation
    ):
        raise ValueError("Panel plan violates common validation building roles")
    report = {
        "contract": "mixed-panel-plan-v1",
        "status": "complete",
        "split_sha256": digest(split_root / "split.json"),
        "policy": SelectionPolicy().model_dump(mode="json"),
        "files": {
            name: digest(root / name)
            for name in (
                "evaluation-observations.parquet",
                "case-allocation.parquet",
                "status.json",
            )
        },
        "observations": len(observations),
        "source_bindings": status["source_bindings"],
    }
    (root / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
