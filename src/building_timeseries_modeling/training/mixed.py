"""Mixed-source rotation and balanced on-device presentation, independent of panels."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ..features import TrainingBatch
from ..ml.prediction import TargetSpec
from ..resstock.sources import ResStockSources
from .bank import ResidentBank, window_selection_masks
from .planning import MixedSplit
from .records import append_json, write_json
from .residency import ResidencyConfig, SamplingConfig
from .selection import SelectionPolicy, WindowDraw, draw_windows, plan_assignments, stable_seed


class MixedPresentation:
    """One fitting residency; evaluation owns different buffers and a frozen plan."""

    def __init__(
        self,
        sources: ResStockSources,
        split: MixedSplit,
        targets: TargetSpec,
        *,
        output: Path,
        device: str = "cuda",
        policy: SelectionPolicy | None = None,
        residency: ResidencyConfig | None = None,
        sampling: SamplingConfig | None = None,
        pumas: tuple[str, ...] | None = None,
        normalization_examples: int | None = None,
    ):
        self.sources, self.split, self.targets = sources, split, targets
        self.output, self.device, self.policy = output, device, policy or SelectionPolicy()
        self.config = residency or ResidencyConfig(refresh_every_epochs=100)
        self.sampling = sampling or SamplingConfig()
        self.normalization_examples = normalization_examples
        self.buildings = split.buildings.loc[split.buildings.role.eq("train")]
        self._fitting = np.zeros(int(sources.rows.building_id.max()) + 1, dtype=bool)
        self._fitting[self.buildings.building_id.to_numpy(dtype=np.int64)] = True
        universe = set(self.buildings.puma)
        if pumas is not None and not set(pumas).issubset(universe):
            raise ValueError("Requested fitting PUMA outside frozen split")
        self.pumas = sorted(universe if pumas is None else set(pumas))
        self.held_amys = set(split.holdouts.construction_amy_id)
        self.reserved_raw = set(
            sources.inventory.weather_aliases.loc[
                sources.inventory.weather_aliases.construction_amy_id.isin(self.held_amys),
                "construction_weather_id",
            ]
        )
        self.bank: ResidentBank | None = None
        self.residency_index: int | None = None
        self.pools: dict[str, torch.Tensor] = {}
        self.options: torch.Tensor | None = None
        self.option_counts: torch.Tensor | None = None
        self.panels: dict[str, torch.Tensor] = {}
        self.panel_weights: dict[str, float] = {}
        output.mkdir(parents=True, exist_ok=True)

    def load(self, residency: int) -> None:
        load_started = perf_counter()
        # Release the old fitting buffers before replacement allocation. The
        # independent panel owns no views into these buffers.
        self.bank, self.options, self.option_counts = None, None, None
        self.pools = {}
        if self.device.startswith("cuda"):
            # Different residency sizes cannot always reuse the old large blocks.
            # Return unused reservations at this infrequent replacement boundary.
            torch.cuda.empty_cache()
        assignments = plan_assignments(
            self.pumas, self.policy, seed=self.sampling.seed, residency=residency
        )
        assignments.save(self.output / f"assignments-{residency:03d}.parquet")
        leaves = {leaf.leaf_id: leaf for leaf in self.policy.leaves()}
        frames, coverage = [], []
        for row in assignments.rows.sort_values(["leaf_id", "puma"]).to_dict("records"):
            cases = self.sources.candidates(row["puma"], leaves[row["leaf_id"]])
            selected = cases.loc[self._fitting[cases.building_id.to_numpy(dtype=np.int64)]].copy()
            forbidden = selected.operating_weather_id.isin(self.reserved_raw | self.held_amys)
            coverage.append(
                {
                    "puma": row["puma"],
                    "leaf_id": row["leaf_id"],
                    "supported_cases": len(cases),
                    "fitting_cases": len(selected),
                    "reserved_operating_source": int(forbidden.sum()),
                }
            )
            selected = selected.loc[~forbidden]
            if len(selected):
                frames.append(selected)
        observations = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["upgrade", "puma", "building_id"])
            .reset_index(drop=True)
        )
        if observations.construction_amy_id.isin(self.held_amys).any():
            raise ValueError("Held AMY entered fitting preparation")
        observations["observation_row"] = np.arange(len(observations), dtype=np.int64)
        observations["role"] = "train"
        crop_seed = stable_seed(self.sampling.seed, "residency_crops", residency)
        if self.config.windows_per_observation < 4:
            observations["selected_window_mask"] = window_selection_masks(
                observations.observation_uid, self.config.windows_per_observation, crop_seed
            )
        observations.to_parquet(self.output / f"observations-{residency:03d}.parquet", index=False)
        pd.DataFrame(coverage).to_parquet(
            self.output / f"admission-plan-{residency:03d}.parquet", index=False
        )
        planning_seconds = perf_counter() - load_started
        self.bank = ResidentBank.load(
            self.sources,
            observations,
            self.targets,
            steps=self.config.window_steps,
            history_steps=self.config.history_steps,
            seed=crop_seed,
            fixed=False,
            device=self.device,
            windows_per_observation=self.config.windows_per_observation,
        )
        per_window = observations.leaf_id.to_numpy()[self.bank.observation_rows.cpu().numpy()]
        self.pools = {
            leaf: torch.tensor(np.flatnonzero(per_window == leaf), device=self.device)
            for leaf in leaves
        }
        self.options, self.option_counts = self.bank.anchor_options()
        if (self.option_counts == 0).any():
            raise ValueError("Admitted window lacks a usable target anchor")
        # Preflight checks every positive-probability leaf, even with zero draws.
        draw_windows(
            self.pools, self.policy, count=0, seed=self.sampling.seed, residency=residency, epoch=0
        )
        self.residency_index = residency
        self.bank.report.update(
            planning_seconds=planning_seconds,
            total_load_seconds=perf_counter() - load_started,
        )
        append_json(
            self.output / "residencies.jsonl",
            {
                "residency": residency,
                **self.bank.report,
                "pool_windows": {key: len(value) for key, value in self.pools.items()},
            },
        )
        write_json(self.output / "source-bindings.json", self.sources.bindings.hashes)

    def _draw(self, epoch: int, stream: str) -> tuple[WindowDraw, torch.Tensor]:
        assert self.bank is not None and self.residency_index is not None
        assert self.options is not None and self.option_counts is not None
        natural = 4 * self.bank.report["admitted_observations"]
        count = (
            (self.normalization_examples or natural)
            if stream == "normalization"
            else (self.sampling.examples_per_epoch or natural)
        )
        draw = draw_windows(
            self.pools,
            self.policy,
            count=count,
            seed=self.sampling.seed,
            residency=self.residency_index,
            epoch=epoch,
            stream="normalization" if stream == "normalization" else "training",
        )
        generator = torch.Generator(device=self.device).manual_seed(
            stable_seed(self.sampling.seed, stream, self.residency_index, epoch, "anchors")
        )
        choices = (
            torch.rand(count, device=self.device, generator=generator)
            * self.option_counts[draw.indices]
        ).long()
        ends = self.options[draw.indices, choices].long()
        return draw, ends

    def normalization_batches(self) -> Iterator[TrainingBatch]:
        if self.residency_index is None:
            self.load(0)
        if self.residency_index != 0:
            raise ValueError("Normalization belongs to the first fitting residency")
        assert self.bank is not None
        draw, ends = self._draw(0, "normalization")
        observations = self.bank.observation_rows[draw.indices].cpu().numpy()
        quarters = (
            (self.bank.features.anchors[draw.indices] - self.config.window_steps + 1 + ends)
            .cpu()
            .numpy()
        )
        pd.DataFrame({"observation_row": observations, "timestep": quarters}).to_parquet(
            self.output / "normalization-anchors.parquet", index=False
        )
        draw.exposure(self.bank.observation_rows).to_parquet(
            self.output / "normalization-exposure.parquet", index=False
        )
        for start in range(0, len(ends), self.sampling.batch_size):
            yield self.bank.batch(
                draw.indices[start : start + self.sampling.batch_size],
                ends[start : start + self.sampling.batch_size],
            )

    def batches(self, epoch: int) -> Iterator[TrainingBatch]:
        residency = (epoch - 1) // self.config.refresh_every_epochs
        if self.residency_index != residency:
            self.load(residency)
        assert self.bank is not None
        draw, ends = self._draw(epoch, "training")
        for start in range(0, len(ends), self.sampling.batch_size):
            yield self.bank.batch(
                draw.indices[start : start + self.sampling.batch_size],
                ends[start : start + self.sampling.batch_size],
            )
        draw.exposure(self.bank.observation_rows).to_parquet(
            self.output / f"exposure-leaves-{epoch:04d}.parquet", index=False
        )
        counts = (
            torch.bincount(
                self.bank.observation_rows[draw.indices].long(),
                minlength=len(self.bank.observations),
            )
            .cpu()
            .numpy()
        )
        represented = self.bank.observations.loc[counts > 0].copy()
        represented["presentations"] = counts[counts > 0]
        dimensions = [
            "source",
            "period",
            "state_kind",
            "track",
            "family",
            "upgrade",
            "climate_zone",
        ]
        represented.groupby(dimensions, dropna=False).agg(
            presentations=("presentations", "sum"),
            unique_observations=("observation_uid", "nunique"),
        ).reset_index().to_parquet(self.output / f"exposure-cases-{epoch:04d}.parquet", index=False)
        write_json(
            self.output / f"weather-exposure-{epoch:04d}.json",
            {
                "operating_weather_ids": sorted(represented.operating_weather_id.unique()),
                "construction_amys": sorted(represented.construction_amy_id.unique()),
                "held_construction_overlap": sorted(
                    set(represented.construction_amy_id) & self.held_amys
                ),
                "reserved_source_overlap": sorted(
                    set(represented.operating_weather_id) & self.reserved_raw
                ),
            },
        )

    def evaluation_batches(self, panel: str, batch_size: int) -> Iterator[TrainingBatch]:
        raise ValueError("Mixed evaluation uses an independent EvaluationPanel")
