"""Blocking assembly of resident tensors shared by fitting and independent panels."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations, islice
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ..features import ExampleIndices, TrainingBatch
from ..ml.prediction import TargetSpec
from ..resstock.resident import ResidentFeatures
from ..resstock.sources import ResStockSources, WindowChunk
from .selection import stable_seed


def window_selection_masks(observation_uids: Iterable[str], count: int, seed: int) -> np.ndarray:
    """Choose published IDs 0..3 before availability checks; bit i retains ID i.

    A private identity hash makes choices independent of row/chunk ordering.
    The caller's residency seed rotates choices; missing chosen windows are
    never replaced by another season. Four retains the original complete set.
    """
    if not 1 <= count <= 4:
        raise ValueError("Select between one and four windows per observation")
    choices = [sum(1 << i for i in ids) for ids in combinations(range(4), count)]
    return np.fromiter(
        (
            choices[stable_seed(seed, "retained_windows", uid) % len(choices)]
            for uid in observation_uids
        ),
        dtype=np.uint8,
    )


def _retain_windows(chunk: WindowChunk, masks: Tensor) -> WindowChunk:
    """Filter only requested source IDs, before physical admission or GPU transfer."""
    if bool(((chunk.window_ids < 0) | (chunk.window_ids > 3)).any()):
        raise ValueError("Expected published seasonal window IDs 0..3")
    keep = ((masks[chunk.observation_rows.long()].long() >> chunk.window_ids.long()) & 1).bool()
    return replace(
        chunk,
        raw=chunk.raw[keep],
        weather=chunk.weather[keep],
        available=chunk.available[keep],
        quarters=chunk.quarters[keep],
        observation_rows=chunk.observation_rows[keep],
        window_ids=chunk.window_ids[keep],
    )


def _window_chunks(
    sources: ResStockSources,
    observations: pd.DataFrame,
    targets: TargetSpec,
    *,
    steps: int,
    seed: int,
    fixed: bool,
) -> Iterator[WindowChunk]:
    """Read two files ahead and combine small selections for efficient GPU admission."""
    groups = iter(observations.groupby(["source", "leaf_id", "puma"], sort=True))
    buffered: list[WindowChunk] = []
    count = 0

    def combine() -> WindowChunk:
        omissions = Counter()
        for item in buffered:
            omissions.update(item.omissions)

        def concatenate(name: str) -> Tensor:
            return torch.cat([getattr(item, name) for item in buffered])

        return WindowChunk(
            concatenate("raw"),
            concatenate("weather"),
            concatenate("available"),
            concatenate("quarters"),
            concatenate("observation_rows"),
            concatenate("window_ids"),
            dict(omissions),
        )

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="window-reader") as workers:

        def submit(group: pd.DataFrame):
            return workers.submit(
                sources.windows, group, targets, steps=steps, seed=seed, fixed=fixed
            )

        pending = deque(submit(group) for _, group in islice(groups, 2))
        while pending:
            chunk = pending.popleft().result()
            next_group = next(groups, None)
            if next_group is not None:
                pending.append(submit(next_group[1]))
            buffered.append(chunk)
            count += len(chunk.raw)
            if count >= 2048:
                yield combine()
                buffered, count = [], 0
        if buffered:
            yield combine()


@dataclass
class ResidentBank:
    features: ResidentFeatures
    raw: Tensor
    observation_rows: Tensor
    window_ids: Tensor
    observations: pd.DataFrame
    targets: TargetSpec
    history_steps: int
    report: dict

    @property
    def count(self) -> int:
        return len(self.raw)

    @property
    def device(self) -> torch.device:
        return self.raw.device

    @classmethod
    def load(
        cls,
        sources: ResStockSources,
        observations: pd.DataFrame,
        targets: TargetSpec,
        *,
        steps: int,
        history_steps: int = 17,
        seed: int,
        fixed: bool,
        device: str,
        windows_per_observation: int = 4,
    ) -> ResidentBank:
        if not 1 <= windows_per_observation <= 4:
            raise ValueError("Select between one and four windows per observation")
        if not targets.mean_steps <= history_steps <= steps:
            raise ValueError("History/target intervals must fit the retained windows")
        if not np.array_equal(observations.observation_row, np.arange(len(observations))):
            raise ValueError("Observation rows must be a dense local index")
        if (
            observations.observation_uid.duplicated().any()
            or observations.building_id.duplicated().any()
        ):
            raise ValueError("A residency/panel plans one distinct observation per building")
        started = perf_counter()
        contexts = sources.compile(observations, device)
        compile_seconds = perf_counter() - started
        capacity = len(observations) * windows_per_observation
        selected_masks = None
        if windows_per_observation < 4:
            chosen = window_selection_masks(
                observations.observation_uid, windows_per_observation, seed
            )
            if "selected_window_mask" in observations:
                np.testing.assert_array_equal(observations.selected_window_mask, chosen)
            selected_masks = torch.from_numpy(chosen)
        # Raw schedules and source-unit labels stay packed; physical outputs are
        # expanded for each batch, never materialized across the full residency.
        required = capacity * steps * (12 + len(targets.outputs) + 6) * 4
        reusable = (
            torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if device.startswith("cuda")
            else 0
        )
        if (
            device.startswith("cuda")
            and required + 2 * 2**30 > torch.cuda.mem_get_info()[0] + reusable
        ):
            raise ValueError(
                f"Insufficient resident memory: {required / 2**30:.2f} GiB raw allocation"
            )
        raw = torch.empty((capacity, steps, 12 + len(targets.outputs)), device=device)
        weather = torch.empty((capacity, steps, 6), device=device)
        available = torch.empty((capacity, 12), dtype=torch.bool, device=device)
        anchors = torch.empty(capacity, dtype=torch.int32, device=device)
        obs_rows = torch.empty(capacity, dtype=torch.int32, device=device)
        window_ids = torch.empty(capacity, dtype=torch.int16, device=device)
        control_rows = torch.tensor(observations.construction_row.to_numpy(), device=device)
        daily = sources.climate.daily_temperature_c.to(device)
        count, omissions, channels = 0, Counter(), Counter()
        upstream_omissions: Counter = Counter()
        selected_source_windows = unselected_source_windows = 0
        io_seconds = screen_seconds = 0.0
        chunks = iter(
            _window_chunks(sources, observations, targets, steps=steps, seed=seed, fixed=fixed)
        )
        part = 0
        while True:
            tick = perf_counter()
            try:
                chunk = next(chunks)
            except StopIteration:
                break
            part += 1
            if selected_masks is None:
                omissions.update(chunk.omissions)
            else:
                upstream_omissions.update(chunk.omissions)
                before = len(chunk.raw)
                chunk = _retain_windows(chunk, selected_masks)
                selected_source_windows += len(chunk.raw)
                unselected_source_windows += before - len(chunk.raw)
            io_seconds += perf_counter() - tick
            if not len(chunk.raw):
                continue
            tick = perf_counter()
            packed = chunk.raw.to(device)
            forcing = chunk.weather.to(device)
            flags = chunk.available.to(device)
            indices = chunk.observation_rows.to(device)
            candidate = ResidentFeatures(
                contexts,
                packed[..., :12],
                flags,
                chunk.quarters[:, -1].to(device),
                indices,
                forcing,
                control_rows,
                daily,
                False,
            )
            report = candidate.screen()
            channels.update(report.invalid_channels)
            omissions["incomplete_physical_window"] += len(report.rejected_indices)
            keep = report.accepted_indices.to(device)
            if len(keep):
                valid = (
                    torch.isfinite(packed[keep, :, 12:]).unfold(1, targets.mean_steps, 1).all(-1)
                )
                usable = valid[:, history_steps - targets.mean_steps :].any(dim=(1, 2))
                omissions["no_valid_target_anchor"] += int((~usable).sum())
                keep = keep[usable]
            end = count + len(keep)
            if end > capacity:
                raise ValueError("More windows than the planned per-observation allocation")
            raw[count:end] = packed[keep]
            weather[count:end] = forcing[keep]
            available[count:end] = flags[keep]
            anchors[count:end] = chunk.quarters[:, -1].to(device)[keep].int()
            obs_rows[count:end] = indices[keep].int()
            window_ids[count:end] = chunk.window_ids.to(device)[keep].short()
            count = end
            del candidate, packed, forcing
            screen_seconds += perf_counter() - tick
            if part == 1 or part % 25 == 0:
                print(f"Resident assembly: {part} blocks, {count:,} windows", flush=True)
        if selected_masks is not None:
            omissions["unavailable_selected_source_window"] = capacity - selected_source_windows
        if not count:
            raise ValueError(f"No admitted resident windows: {dict(omissions)}")
        features = ResidentFeatures(
            contexts,
            raw[:count, :, :12],
            available[:count],
            anchors[:count],
            obs_rows[:count],
            weather[:count],
            control_rows,
            daily,
            False,
            True,
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        record = {
            "planned_observations": len(observations),
            "admitted_observations": int(obs_rows[:count].unique().numel()),
            "windows": count,
            "capacity_windows": capacity,
            "steps": steps,
            "compile_seconds": compile_seconds,
            "io_seconds": io_seconds,
            "io_timing": "Main-thread wait for ordered two-file CPU read-ahead",
            "admission_blocks": part,
            "screen_and_transfer_seconds": screen_seconds,
            "load_seconds": perf_counter() - started,
            "omissions": dict(omissions),
            "invalid_channels": dict(channels),
            "raw_allocation_bytes": required,
            "compiled_bytes": contexts.resident_bytes,
            "cuda_allocated_bytes": torch.cuda.memory_allocated()
            if device.startswith("cuda")
            else None,
            "cuda_peak_bytes": torch.cuda.max_memory_allocated()
            if device.startswith("cuda")
            else None,
        }
        if selected_masks is not None:
            record["window_selection"] = {
                "windows_per_observation": windows_per_observation,
                "seed": seed,
                "policy": "Identity-seeded published IDs before admission; no replacement",
                "selected_source_windows": selected_source_windows,
                "unselected_available_source_windows": unselected_source_windows,
                "upstream_omissions_all_four_windows": dict(upstream_omissions),
            }
        return cls(
            features,
            raw[:count],
            obs_rows[:count],
            window_ids[:count],
            observations,
            targets,
            history_steps,
            record,
        )

    def batch(self, windows: Tensor, endpoints: Tensor) -> TrainingBatch:
        features = self.features.batch(windows, endpoints, history_steps=self.history_steps)
        positions = endpoints[:, None] - torch.arange(
            self.targets.mean_steps - 1, -1, -1, device=self.device
        )
        targets, valid = self.targets.aggregate(self.raw[windows[:, None], positions, 12:])
        quarters = self.features.anchors[windows].long() - (self.raw.shape[1] - 1) + endpoints
        return TrainingBatch(
            features,
            targets,
            valid,
            ExampleIndices(self.observation_rows[windows].long(), quarters),
        )

    def anchor_options(self, *, chunk_windows: int = 8192) -> tuple[Tensor, Tensor]:
        """Compact valid endpoints, bounding scratch memory independently of bank size.

        An endpoint needs at least one target with a complete finite trailing
        mean. Other targets remain masked individually by ``batch``. Chunking
        preserves the sorted endpoints, counts, and sentinel of the full-bank
        calculation, without its full-bank float/Boolean/sort temporaries.
        """
        if chunk_windows < 1:
            raise ValueError("chunk_windows must be positive")
        steps = self.raw.shape[1]
        endpoints = torch.arange(self.history_steps - 1, steps, device=self.device)
        options = torch.empty((self.count, len(endpoints)), dtype=torch.int16, device=self.device)
        counts = torch.empty(self.count, dtype=torch.int16, device=self.device)
        for start in range(0, self.count, chunk_windows):
            stop = min(start + chunk_windows, self.count)
            valid = (
                torch.isfinite(self.raw[start:stop, :, 12:])
                .unfold(1, self.targets.mean_steps, 1)
                .all(-1)
                .any(-1)
            )
            valid = valid[:, self.history_steps - self.targets.mean_steps :]
            options[start:stop] = torch.where(valid, endpoints, steps).sort(1).values.short()
            counts[start:stop] = valid.sum(1).short()
        return options, counts
