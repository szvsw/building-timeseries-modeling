"""Blocking resident presentation; source loading and model training remain separate."""

from __future__ import annotations

import gc
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from ..dataset import CompactedDataset, ObservationCatalog
from ..features import ExampleIndices, TrainingBatch
from ..ml.prediction import TargetSpec
from ..resstock import ACTIVITY_NAMES, CompiledStatic, ResidentFeatures
from ..resstock.preparation import PreparedObservations
from ..resstock.publication import exclude_ev_pv
from ..resstock.weather import weather_at_quarters
from ..splits import SplitPlan
from .selection import GROUPS


def assign_pumas(
    pumas: pd.DataFrame, seed: int, residency: int, groups: dict[str, tuple[int, ...]]
) -> pd.DataFrame:
    """Exactly half baseline, balanced groups, then balanced IDs within each group."""
    result = (
        cast(pd.DataFrame, pumas[["state", "puma"]])
        .sort_values(["state", "puma"])
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(np.random.SeedSequence([seed, residency]))
    order = rng.permutation(len(result))
    upgrades = np.zeros(len(result), dtype=np.int16)
    upgraded = order[len(order) // 2 :]
    group_ids = rng.permutation(np.arange(len(upgraded)) % len(groups))
    for group, choices in enumerate(groups.values()):
        positions = upgraded[group_ids == group]
        choices = rng.permutation(choices)
        upgrades[positions] = rng.permutation(np.resize(choices, len(positions)))
    result["upgrade"] = upgrades
    return result


def epoch_indices(
    pools: dict[int, Tensor],
    count: int,
    seed: int,
    groups: dict[str, tuple[int, ...]],
    baseline_fraction: float,
) -> tuple[Tensor, dict[int, int]]:
    """Actual sample quotas: baseline 1/2, each group 1/12, uniform IDs in group.

    Sampling with replacement makes pool size/applicability independent of weights.
    An epoch retains a fixed country-sized number of examples across refreshes.
    """
    rng = np.random.default_rng(seed)

    def divide(total: int, keys: list[int]) -> dict[int, int]:
        if not keys:
            raise ValueError("No eligible resident windows in a required upgrade group")
        result = dict.fromkeys(keys, total // len(keys))
        for key in rng.permutation(keys)[: total % len(keys)]:
            result[int(key)] += 1
        return result

    counts = {0: round(count * baseline_fraction)}
    if 0 not in pools:
        raise ValueError("No eligible resident baseline windows")
    for group, amount in divide(count - counts[0], list(range(len(groups)))).items():
        choices = [upgrade for upgrade in list(groups.values())[group] if upgrade in pools]
        counts.update(divide(amount, choices))
    chunks = [
        pools[upgrade][torch.randint(len(pools[upgrade]), (n,), device=pools[upgrade].device)]
        for upgrade, n in counts.items()
        if n
    ]
    order = torch.cat(chunks)
    return order[torch.randperm(len(order), device=order.device)], counts


class ResidencyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    refresh_every_epochs: int = Field(default=10, gt=0)
    window_steps: int = Field(default=96, ge=17, le=192)
    history_steps: int = Field(default=17, ge=4)
    windows_per_observation: int = Field(default=4, ge=1, le=4)


class SamplingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int = 20261101
    batch_size: int = Field(default=2048, gt=0)
    examples_per_epoch: int | None = Field(default=None, gt=0)
    baseline_fraction: float = Field(default=0.5, gt=0, lt=1)


class PumaUpgradeAssignment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    groups: dict[str, tuple[int, ...]] = GROUPS


class EvaluationConfig(BaseModel):
    """Fixed resident validation crops; zero upgrade copies preserves rotated states.

    Positive copies retain baseline plus that many distinct upgrade families per
    PUMA. Applicability/label admission still applies; unavailable states are not
    replaced. Endpoints are scored every ``anchor_stride`` within each crop.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    window_steps: int = Field(default=17, ge=4, le=192)
    anchor_stride: int = Field(default=4, gt=0)
    upgrade_copies: int = Field(default=0, ge=0, le=6)


def evaluation_states(
    rows: pd.DataFrame, seed: int, copies: int, groups: dict[str, tuple[int, ...]]
) -> pd.DataFrame:
    """Baseline and fixed distinct-family upgrades, with separate compiled contexts."""
    if copies > len(groups):
        raise ValueError("Upgrade copies must fit distinct families")
    pumas = (
        cast(pd.DataFrame, rows[["state", "puma"]]).drop_duplicates().sort_values(["state", "puma"])
    )
    rng = np.random.default_rng(np.random.SeedSequence([seed, 415]))
    order = rng.permutation(len(pumas))
    frames = [rows.assign(upgrade=0)]
    for copy in range(copies):
        assigned = pumas.copy()
        upgrades = np.zeros(len(pumas), dtype=np.int16)
        for family, choices in enumerate(groups.values()):
            positions = order[(np.arange(len(order)) + copy) % len(groups) == family]
            upgrades[positions] = np.resize(rng.permutation(choices), len(positions))
        assigned["upgrade"] = upgrades
        frames.append(rows.drop(columns="upgrade").merge(assigned, on=["state", "puma"]))
    return pd.concat(frames, ignore_index=True)


@dataclass
class WindowBank:
    raw: Tensor  # activities followed by source-unit labels
    anchors: Tensor
    state_rows: Tensor  # compiled context cache rows; each bound to one observation
    observation_rows: Tensor  # stable within the dataset namespace
    weather_values: Tensor  # prealigned operating weather [window,step,6]
    count: int = 0
    features: ResidentFeatures | None = None

    @classmethod
    def allocate(cls, count: int, steps: int, columns: int, device: str) -> WindowBank:
        return cls(
            torch.empty((count, steps, columns), device=device),
            torch.empty(count, dtype=torch.int32, device=device),
            torch.empty(count, dtype=torch.int32, device=device),
            torch.empty(count, dtype=torch.int64, device=device),
            torch.empty((count, steps, 6), device=device),
        )

    def append(
        self,
        values: np.ndarray,
        anchors: np.ndarray,
        rows: np.ndarray,
        observation_rows: np.ndarray,
        weather_values: Tensor,
    ) -> None:
        end = self.count + len(rows)
        if end > len(self.raw):
            raise ValueError("Resident allocation exceeded")
        for destination, source in (
            (self.raw, values),
            (self.anchors, anchors),
            (self.state_rows, rows),
            (self.observation_rows, observation_rows),
        ):
            destination[self.count : end].copy_(torch.from_numpy(np.ascontiguousarray(source)))
        self.weather_values[self.count : end].copy_(weather_values)
        self.count = end


class RotatingPresentation:
    def __init__(
        self,
        dataset: CompactedDataset,
        split: SplitPlan,
        targets: TargetSpec,
        *,
        residency: ResidencyConfig | None = None,
        sampling: SamplingConfig | None = None,
        assignment: PumaUpgradeAssignment | None = None,
        evaluation: EvaluationConfig | None = None,
        device: str = "cuda",
        output: Path | None = None,
    ):
        residency = residency or ResidencyConfig()
        sampling = sampling or SamplingConfig()
        assignment = assignment or PumaUpgradeAssignment()
        evaluation = evaluation or EvaluationConfig(window_steps=residency.history_steps)
        if not targets.mean_steps <= residency.history_steps <= residency.window_steps:
            raise ValueError("History must cover targets and fit resident windows")
        self.dataset, self.split, self.targets = dataset, split, targets
        self.config, self.sampling, self.assignment = residency, sampling, assignment
        self.evaluation = evaluation
        if evaluation.window_steps < residency.history_steps:
            raise ValueError("Evaluation windows must cover model history")
        self.device, self.output = device, output
        rows = split.apply(dataset.rows)
        self.rows = rows.loc[rows.eligible].reset_index(drop=True)
        if evaluation.upgrade_copies:
            self.rows = pd.concat(
                [
                    self.rows.loc[self.rows.role.eq("train")],
                    evaluation_states(
                        self.rows.loc[self.rows.role.ne("train")],
                        sampling.seed,
                        evaluation.upgrade_copies,
                        assignment.groups,
                    ),
                ],
                ignore_index=True,
            )
        # Buffer indices are local to this presenter; observations use original state_row.
        self.rows["dataset_row"] = self.rows.state_row
        self.rows["state_row"] = np.arange(len(self.rows))
        if output and evaluation.upgrade_copies:
            self.rows.loc[
                self.rows.role.ne("train"),
                ["building_id", "role", "state", "puma", "upgrade", "state_row"],
            ].to_parquet(output / "evaluation-states.parquet", index=False)
        self.weather_rows = dataset.weather_rows[
            torch.tensor(self.rows.dataset_row.to_numpy(), device=device)
        ]
        self.static: CompiledStatic | None = None
        self.raw_columns = [f"out.schedules.{name}" for name in (*ACTIVITY_NAMES, "occupants")] + [
            x.source_column for x in targets.outputs
        ]
        fit_count = int(self.rows.role.eq("train").sum()) * 4
        val_count = int(self.rows.role.ne("train").sum()) * 4
        required = (
            (fit_count * self.config.window_steps + val_count * evaluation.window_steps)
            * (len(self.raw_columns) + 6)
            * 4
        )
        if self.device == "cuda" and required + 3 * 2**30 > torch.cuda.mem_get_info()[0]:
            raise ValueError("Insufficient GPU memory for the requested residency")
        self.fit = WindowBank.allocate(
            fit_count, self.config.window_steps, len(self.raw_columns), self.device
        )
        self.validation = WindowBank.allocate(
            val_count, evaluation.window_steps, len(self.raw_columns), self.device
        )
        self.examples_per_epoch = sampling.examples_per_epoch or fit_count
        self.pools: dict[int, Tensor] = {}
        self.panels: dict[str, Tensor] = {}
        self.panel_weights: dict[str, float] = {}
        self.evaluation_endpoints = torch.arange(
            residency.history_steps - 1,
            evaluation.window_steps,
            evaluation.anchor_stride,
            device=device,
        )
        self.catalog_frames: list[pd.DataFrame] = []
        self.residency_index: int | None = None
        self.exposed_weather: set[str] = set()

    def batch(
        self, bank: WindowBank, indices: Tensor, endpoints: Tensor | None = None
    ) -> TrainingBatch:
        assert bank.features is not None
        if endpoints is None:
            endpoints = torch.full_like(indices, bank.raw.shape[1] - 1)
        features = bank.features.batch(indices, endpoints, history_steps=self.config.history_steps)
        positions = endpoints[:, None] - torch.arange(
            self.targets.mean_steps - 1, -1, -1, device=self.device
        )
        labels, valid = self.targets.aggregate(
            bank.raw[indices[:, None], positions, -len(self.targets.outputs) :]
        )
        quarters = bank.anchors[indices].long() - (bank.raw.shape[1] - 1) + endpoints
        return TrainingBatch(
            features, labels, valid, ExampleIndices(bank.observation_rows[indices], quarters)
        )

    def _sample_order(self, count: int, seed: int) -> tuple[Tensor, dict[int, int]]:
        # Isolate presentation RNG from dropout/model initialization.
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if self.device == "cuda" else []
        ):
            torch.manual_seed(seed)
            return epoch_indices(
                self.pools, count, seed, self.assignment.groups, self.sampling.baseline_fraction
            )

    def _sample_batches(self, order: Tensor, seed: int) -> Iterator[TrainingBatch]:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        for indices in order.split(self.sampling.batch_size):
            ends = torch.randint(
                self.config.history_steps - 1,
                self.fit.raw.shape[1],
                indices.shape,
                device=self.device,
                generator=generator,
            )
            yield self.batch(self.fit, indices, ends)

    def batches(self, epoch: int) -> Iterator[TrainingBatch]:
        residency = (epoch - 1) // self.config.refresh_every_epochs
        if self.residency_index != residency:
            self.load(residency)
        seed = self.sampling.seed + epoch
        order, self.last_sample_counts = self._sample_order(self.examples_per_epoch, seed)
        yield from self._sample_batches(order, seed)
        represented = self.fit.state_rows[order].unique().cpu().numpy()
        self.exposed_weather.update(self.rows.iloc[represented].weather_content_id)
        if self.output:
            from .records import write_json

            write_json(
                self.output / "weather-exposure.json",
                {
                    "completed_epoch": epoch,
                    "presented_fit_content_ids": sorted(self.exposed_weather),
                    "reserved_content_ids": sorted(self.split.reserved_weather),
                    "overlap": sorted(self.exposed_weather & self.split.reserved_weather),
                },
            )

    def evaluation_batches(self, panel: str, batch_size: int) -> Iterator[TrainingBatch]:
        for indices in self.panels[panel].split(batch_size):
            windows = indices // len(self.evaluation_endpoints)
            endpoints = self.evaluation_endpoints[indices % len(self.evaluation_endpoints)]
            yield self.batch(self.validation, windows, endpoints)

    def normalization_batches(self) -> Iterator[TrainingBatch]:
        """Fit once from the first national residency's fitting windows.

        Preserve the training baseline/upgrade balance, with four presentations
        per eligible fitting building. Reuse this residency when training starts;
        later refreshes never refit normalization.
        """
        if self.residency_index is None:
            self.load(0)
        if self.residency_index != 0:
            raise ValueError("Fit normalization from the first residency")
        fitting = self.rows.loc[self.rows.role.eq("train")]
        examples = len(fitting) * 4
        seed = self.sampling.seed
        order, counts = self._sample_order(examples, seed)
        if self.output:
            from .records import write_json

            write_json(
                self.output / "normalization.json",
                {
                    "residency": 1,
                    "pumas": len(fitting[["state", "puma"]].drop_duplicates()),
                    "eligible_buildings": len(fitting),
                    "examples": examples,
                    "seed": seed,
                    "sample_counts_by_upgrade": counts,
                    "scope": "First national residency; fitting windows only",
                },
            )
            represented = self.fit.observation_rows[order].unique().cpu().numpy()
            catalog = self.catalog()
            ObservationCatalog(
                catalog.namespace, catalog.rows.loc[catalog.rows.observation_row.isin(represented)]
            ).save(self.output / "normalization-observations.parquet")
        selected_observations, selected_timesteps = [], []
        for batch in self._sample_batches(order, seed):
            if self.output:
                selected_observations.append(batch.indices.observation_rows.cpu())
                selected_timesteps.append(batch.indices.timesteps.cpu())
            yield batch
        if self.output:
            torch.save(
                {
                    "observation_rows": torch.cat(selected_observations),
                    "timesteps": torch.cat(selected_timesteps),
                },
                self.output / "normalization-panel.pt",
            )

    def catalog(self) -> ObservationCatalog:
        columns = [
            "building_id",
            "upgrade_id",
            "weather_id",
            "weather_content_id",
            "weather_site_id",
            "observation_row",
        ]
        rows = cast(
            pd.DataFrame, pd.concat(self.catalog_frames, ignore_index=True)[columns]
        ).drop_duplicates()
        return ObservationCatalog(self.dataset.namespace, rows)

    def _prepare_evaluation_panels(self) -> None:
        """Deduplicate physical anchors; weight roles, baseline, families, and IDs."""
        bank = self.validation
        ends = self.evaluation_endpoints.cpu().numpy()
        contexts = self.rows.iloc[bank.state_rows[: bank.count].cpu().numpy()]
        samples = pd.DataFrame(
            {
                "observation_row": np.repeat(
                    bank.observation_rows[: bank.count].cpu().numpy(), len(ends)
                ),
                "timestep": (
                    bank.anchors[: bank.count].cpu().numpy()[:, None]
                    - (bank.raw.shape[1] - 1)
                    + ends
                ).reshape(-1),
                "role": np.repeat(contexts.role.to_numpy(), len(ends)),
                "upgrade": np.repeat(contexts.upgrade.to_numpy(), len(ends)),
            }
        ).drop_duplicates(["observation_row", "timestep"])
        # Legacy rotation records the assigned upgrade in the catalog, rather
        # than self.rows. Single-state legacy evaluation does not stratify it.
        self.panels, self.panel_weights = {}, {}
        roles = sorted(samples.role.unique())
        for role in roles:
            selected = samples.loc[samples.role.eq(role)]
            if not self.evaluation.upgrade_copies:
                self.panels[role] = torch.tensor(selected.index.to_numpy(), device=self.device)
                self.panel_weights[role] = 1.0
                continue
            upgrades = set(selected.upgrade.unique())
            if 0 not in upgrades:
                raise ValueError(f"No baseline evaluation states for {role}")
            for family, choices in {"baseline": (0,), **self.assignment.groups}.items():
                present = sorted(upgrades & set(choices))
                if not present:
                    raise ValueError(f"No applicable evaluation states for {role}/{family}")
                family_weight = 0.5 if family == "baseline" else 0.5 / len(self.assignment.groups)
                for upgrade in present:
                    name = f"{role}/{family}/{upgrade}"
                    indices = selected.index[selected.upgrade.eq(upgrade)].to_numpy()
                    self.panels[name] = torch.tensor(indices, device=self.device)
                    self.panel_weights[name] = family_weight / len(present)
        if self.output:
            from .records import write_json

            torch.save(
                {
                    "observation_rows": bank.observation_rows[: bank.count].cpu(),
                    "timesteps": bank.anchors[: bank.count].cpu(),
                    "endpoints": self.evaluation_endpoints.cpu(),
                    "window_steps": bank.raw.shape[1],
                    "panels": {key: value.cpu() for key, value in self.panels.items()},
                },
                self.output / "evaluation-panels.pt",
            )
            write_json(
                self.output / "evaluation.json",
                {
                    "config": self.evaluation.model_dump(mode="json"),
                    "index_encoding": "window_index * len(endpoints) + endpoint_index",
                    "unique_scored_anchors": len(samples),
                    "resident_windows": bank.count,
                    "observations": int(samples.observation_row.nunique()),
                    "weighting": (
                        "Equal weather roles; baseline 1/2, upgrades 1/2; "
                        "equal families and applicable IDs"
                    ),
                    "panels": {
                        key: {"anchors": len(value), "within_role_weight": self.panel_weights[key]}
                        for key, value in self.panels.items()
                    },
                },
            )

    def load(self, residency: int) -> dict:
        before = None
        probe = torch.arange(min(128, self.validation.count), device=self.device)
        if residency and self.evaluation.upgrade_copies:
            # Cover every weather/family/ID stratum, including distinct upgrade
            # contexts, rather than probing only the first baseline windows.
            probe = torch.cat(
                [value[:2] // len(self.evaluation_endpoints) for value in self.panels.values()]
            ).unique()
        if residency and len(probe):
            before = self.batch(self.validation, probe)
        start = perf_counter()
        timings: defaultdict[str, float] = defaultdict(float)
        omissions: Counter = Counter()
        incomplete: Counter = Counter()
        pumas = cast(pd.DataFrame, self.rows[["state", "puma"]]).drop_duplicates()
        assignments = assign_pumas(pumas, self.sampling.seed, residency, self.assignment.groups)
        if self.output:
            assignments.to_parquet(
                self.output / f"assignments-{residency + 1:03d}.parquet", index=False
            )
        rows = self.rows.drop(columns="upgrade").merge(
            assignments, on=["state", "puma"], validate="many_to_one"
        )
        if self.evaluation.upgrade_copies:
            rows = pd.concat(
                [rows.loc[rows.role.eq("train")], self.rows.loc[self.rows.role.ne("train")]],
                ignore_index=True,
            )
        # Fixed evaluation contexts/crops are never overwritten by fitting refreshes.
        if residency:
            rows = rows.loc[rows.role.eq("train")]
        self.fit.count = 0
        ranges: dict[int, tuple[int, int]] = {}
        stat_columns = ["bldg_id"] + [
            f"{name}.{stat}" for name in ACTIVITY_NAMES for stat in ("mean", "status")
        ]
        rng = np.random.default_rng(np.random.SeedSequence([self.sampling.seed, residency, 91]))
        for upgrade, selected in rows.groupby("upgrade", sort=True):
            upgrade = int(str(upgrade))
            selected = selected.sort_values(["state", "puma", "bldg_id"])
            print(
                f"Residency {residency + 1}: preparing upgrade {upgrade}, {len(selected):,} states",
                flush=True,
            )
            begin = self.fit.count
            for offset in range(0, len(selected), 8192):
                chunk = selected.iloc[offset : offset + 8192].reset_index(drop=True)
                blocked = chunk.bldg_id.isin(self.dataset.excluded_buildings)
                omissions["excluded_building_id"] += int(blocked.sum())
                chunk = chunk.loc[~blocked].reset_index(drop=True)
                if chunk.empty:
                    continue
                tick = perf_counter()
                resolved = exclude_ev_pv(
                    self.dataset.metadata.resolve(upgrade, chunk.bldg_id.to_numpy())
                )
                timings["metadata_read_resolve_seconds"] += perf_counter() - tick
                omissions.update(resolved.omitted)
                chunk = chunk.iloc[resolved.positions].reset_index(drop=True)
                if chunk.empty:
                    continue
                tick = perf_counter()
                stats = self.dataset.read_statistics(upgrade, chunk, stat_columns)
                present = chunk.bldg_id.isin(stats.index).to_numpy()
                omissions["missing_compacted_state"] += int((~present).sum())
                canonical = (
                    resolved.rows.loc[present]
                    .reset_index(drop=True)
                    .join(stats, on="bldg_id", validate="one_to_one")
                )
                chunk = chunk.loc[present].reset_index(drop=True)
                if chunk.empty:
                    continue
                canonical[["dst_start_day", "dst_end_day"]] = chunk[
                    ["dst_start_day", "dst_end_day"]
                ]
                canonical["state"] = chunk.state.to_numpy()
                timings["statistics_read_seconds"] += perf_counter() - tick
                tick = perf_counter()
                context_rows = torch.arange(len(chunk))
                bindings = PreparedObservations(
                    context_rows,
                    context_rows,
                    self.weather_rows[torch.tensor(chunk.state_row.to_numpy(), device=self.device)]
                    .cpu()
                    .long(),
                )
                compiled = bindings.compile(
                    canonical, canonical, self.dataset.weather.climate, self.dataset.layout
                )
                timings["static_compile_seconds"] += perf_counter() - tick
                tick = perf_counter()
                if self.static is None:
                    self.static = CompiledStatic.allocate_like(
                        compiled, len(self.rows), self.device
                    )
                self.static = self.static.write(
                    torch.tensor(chunk.state_row.to_numpy(), device=self.device), compiled
                )
                recorded = chunk.copy()
                recorded["upgrade_id"] = upgrade
                recorded["observation_row"] = self.dataset.observation_ids(
                    recorded.building_id.to_numpy(), upgrade
                )
                self.catalog_frames.append(
                    recorded[
                        [
                            "building_id",
                            "upgrade_id",
                            "weather_id",
                            "weather_content_id",
                            "weather_site_id",
                            "observation_row",
                        ]
                    ]
                )

                timings["static_transfer_seconds"] += perf_counter() - tick
                del canonical, compiled, stats
                for (state, puma), members in chunk.groupby(["state", "puma"]):
                    tick = perf_counter()
                    source = self.dataset.read_windows(
                        upgrade, state, puma, members, self.raw_columns
                    )
                    if source is None:
                        continue
                    values, q, ordered = source.values, source.quarters, source.members
                    timings["windows_read_pack_seconds"] += perf_counter() - tick
                    for is_fit, bank in ((True, self.fit), (False, self.validation)):
                        take = ordered.role.eq("train").to_numpy() == is_fit
                        if not take.any():
                            continue
                        length = bank.raw.shape[1]
                        starts = (
                            rng.integers(0, 192 - length + 1, size=int(take.sum()))
                            if is_fit
                            else np.full(int(take.sum()), 192 - length)
                        )
                        positions = starts[:, None] + np.arange(length)
                        cropped = values[take][np.arange(int(take.sum()))[:, None], positions]
                        quarters = q[take][np.arange(int(take.sum()))[:, None], positions]
                        member_rows = ordered.state_row.to_numpy()[take]
                        day = quarters // 96 + 1
                        boundary = (quarters[:, 0] < 3) | (quarters[:, -1] >= 35040)
                        dst = ordered.dst_enabled.to_numpy()[take] & (
                            (day == 70) | (day == 308)
                        ).any(1)
                        unavailable = ~np.isfinite(
                            cropped[
                                :, self.config.history_steps - 1 :, -len(self.targets.outputs) :
                            ]
                        ).any(axis=(1, 2))
                        keep = ~(boundary | dst | unavailable)
                        omissions.update(
                            clock_boundary_windows=int(boundary.sum()),
                            dst_windows=int(dst.sum()),
                            no_target_windows=int(unavailable.sum()),
                        )
                        tick = perf_counter()
                        weather_values = weather_at_quarters(
                            self.dataset.weather.values,
                            self.weather_rows[torch.tensor(member_rows, device=self.device)],
                            torch.tensor(quarters, device=self.device),
                        )
                        candidates = np.flatnonzero(keep)
                        if len(candidates):
                            assert self.static is not None
                            packed = torch.tensor(cropped[keep, :, :12], device=self.device)
                            candidate_bank = ResidentFeatures(
                                self.static,
                                packed,
                                torch.ones((len(packed), 12), dtype=torch.bool, device=self.device),
                                torch.tensor(quarters[keep, -1], device=self.device),
                                torch.tensor(member_rows[keep], device=self.device),
                                weather_values[torch.as_tensor(keep, device=self.device)],
                                self.weather_rows,
                                self.dataset.weather.climate.daily_temperature_c,
                                False,
                            )
                            admission = candidate_bank.screen()
                            complete = np.zeros(len(packed), dtype=bool)
                            complete[admission.accepted_indices.numpy()] = True
                            reasons = admission.invalid_channels
                            del candidate_bank, packed
                            keep[candidates] &= complete
                            omissions["incomplete_physical_windows"] += int((~complete).sum())
                            incomplete.update(reasons)
                        timings["completeness_screen_seconds"] += perf_counter() - tick
                        tick = perf_counter()
                        observation_rows = self.dataset.observation_ids(
                            ordered.building_id.to_numpy()[take], upgrade
                        )
                        bank.append(
                            cropped[keep],
                            quarters[keep, -1],
                            member_rows[keep],
                            observation_rows[keep],
                            weather_values[torch.as_tensor(keep, device=self.device)],
                        )
                        timings["windows_transfer_seconds"] += perf_counter() - tick
            if self.fit.count > begin:
                ranges[upgrade] = (begin, self.fit.count)
            print(
                f"Residency {residency + 1}: upgrade {upgrade:2d}, "
                f"{self.fit.count:,} fitting windows loaded",
                flush=True,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        assert self.static is not None
        for bank in (self.fit, self.validation):
            # These views share buffers with the experiment's reusable allocation.
            # Complete-window physical screening and finite weather were checked above.
            # Refresh is blocking: no consumer can access them while buffers change.
            bank.features = ResidentFeatures(
                self.static,
                bank.raw[: bank.count, :, :12],
                torch.ones((bank.count, 12), dtype=torch.bool, device=self.device),
                bank.anchors[: bank.count],
                bank.state_rows[: bank.count],
                bank.weather_values[: bank.count],
                self.weather_rows,
                self.dataset.weather.climate.daily_temperature_c,
                False,
                _screened=True,
            )
        pools = {u: torch.arange(a, b, device=self.device) for u, (a, b) in ranges.items()}
        report = {
            "residency": residency + 1,
            "load_seconds": perf_counter() - start,
            "timing_seconds": dict(timings),
            "omissions": dict(omissions),
            "incomplete_windows_by_feature": dict(incomplete),
            "puma_assignments": {
                str(k): int(v) for k, v in assignments.upgrade.value_counts().sort_index().items()
            },
            "fit_windows_by_upgrade": {str(k): b - a for k, (a, b) in ranges.items()},
            "fit_windows": self.fit.count,
            "validation_windows": self.validation.count,
            "metadata_host_gib": self.dataset.metadata.resident_host_bytes / 2**30,
            "gpu_allocated_gib": torch.cuda.memory_allocated() / 2**30
            if self.device == "cuda"
            else None,
        }
        gc.collect()
        if before is not None:
            after = self.batch(self.validation, probe)
            for a, b in zip(
                (
                    before.features.inputs.static,
                    before.features.inputs.categorical,
                    before.features.inputs.dynamic,
                    before.features.context.prescribed_w,
                    before.targets,
                    before.target_valid,
                    before.indices.observation_rows,
                    before.indices.timesteps,
                ),
                (
                    after.features.inputs.static,
                    after.features.inputs.categorical,
                    after.features.inputs.dynamic,
                    after.features.context.prescribed_w,
                    after.targets,
                    after.target_valid,
                    after.indices.observation_rows,
                    after.indices.timesteps,
                ),
                strict=True,
            ):
                torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
            report["fixed_validation_probe_windows"] = len(probe)
        self.pools = pools
        self.residency_index = residency
        if residency == 0:
            self._prepare_evaluation_panels()
        if self.output:
            from .records import append_json

            append_json(self.output / "residencies.jsonl", report)
            self.catalog().save(self.output / "observations.parquet")
        return report
