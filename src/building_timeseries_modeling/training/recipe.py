"""The station-disjoint training recipe, operating on a prepared local release."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from collections import deque
from contextlib import suppress
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import torch

from ..dataset import SourcePaths
from ..ml.prediction import Predictor, seven_targets
from ..resstock.sources import ResStockSources, digest
from .autoregressive import SequencePresentation, fit_sequences
from .loop import OptimizerConfig, TrainingConfig
from .matrix import MATRICES, Cell, build_cell
from .mixed import MixedPresentation
from .planning import MixedSplit
from .records import status, write_json
from .residency import ResidencyConfig, SamplingConfig
from .schedule import TrainingSchedule
from .seasonal import assess_model
from .selection import SelectionPolicy, plan_assignments

__all__ = ["MATRICES", "Cell", "TrainingSchedule", "smoke_locations", "source_paths", "train"]

SEED = TrainingSchedule().seed
_SMOKE_POLICY = SelectionPolicy(
    current_baseline_fraction=1,
    future_baseline_fraction=1,
    future_mid_fraction=1,
    future_track_zero_fraction=1,
)


def source_paths(root: Path) -> SourcePaths:
    """Locate compacted current inputs and supporting weather and building metadata."""
    metadata = root / "metadata"
    return SourcePaths(
        data=root / "current",
        metadata_cache=metadata / "source-cache-v1",
        options=metadata / "options_lookup.tsv",
        geography=metadata / "baseline-metadata.parquet",
        weather_crosswalk=metadata / "amy-weather-groups.parquet",
        weather=root / "weather",
    )


def _smoke_locations(split: MixedSplit) -> tuple[str, str]:
    buildings = split.buildings
    counts = (
        buildings.loc[buildings.source_future & buildings.role.eq("train")].groupby("puma").size()
    )
    plan = plan_assignments(counts.index, _SMOKE_POLICY, seed=SEED, residency=0).rows
    plan["buildings"] = plan.puma.map(counts)
    chosen = (
        plan.loc[plan.buildings >= 16]
        .sort_values(["buildings", "puma"])
        .drop_duplicates("source")
        .set_index("source")
    )
    if len(chosen) != 2:
        raise ValueError("Smoke needs fitting PUMAs for both current and future baseline cases")
    return str(chosen.at["current", "puma"]), str(chosen.at["future", "puma"])


def smoke_locations(data_root: Path) -> tuple[str, str]:
    """Select two small fitting PUMAs (current, future) using only the split."""
    return _smoke_locations(MixedSplit.open(data_root / "controls/split"))


def _runtime(device: str) -> dict:
    package = Path(__file__).resolve().parents[1]
    source = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=Path.as_posix):
        source.update(path.relative_to(package).as_posix().encode() + b"\0")
        source.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    root = package.parents[1]
    commit = None
    if (root / ".git").exists():
        with suppress(OSError, subprocess.CalledProcessError):
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
    return {
        "library_commit": commit,
        "library_source_sha256": source.hexdigest(),
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "building-timeseries-modeling",
                "torch",
                "numpy",
                "pyarrow",
                "pandas",
                "pydantic",
            )
        },
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }


def _presentation(
    root: Path,
    output: Path,
    device: str,
    *,
    smoke: bool,
    split: MixedSplit,
    schedule: TrainingSchedule,
) -> SequencePresentation:
    policy = _SMOKE_POLICY if smoke else SelectionPolicy()
    pumas = _smoke_locations(split) if smoke else None
    sources = ResStockSources.open(
        source_paths(root),
        root / "future",
        root / "controls/inventory",
        pumas=frozenset(pumas) if pumas else None,
        upgrades=(0,) if smoke else None,
    )
    if pumas is not None:
        leaves = {leaf.leaf_id: leaf for leaf in policy.leaves()}
        training_ids = split.buildings.loc[split.buildings.role.eq("train"), "building_id"]
        ids = []
        assigned = plan_assignments(pumas, policy, seed=schedule.seed, residency=0).rows
        for puma, leaf_id in assigned[["puma", "leaf_id"]].itertuples(index=False, name=None):
            cases = sources.candidates(puma, leaves[leaf_id])
            cases = cases.loc[cases.building_id.isin(training_ids)].sort_values("building_id")
            if cases.empty:
                raise ValueError(f"No fitting cases for smoke PUMA {puma}")
            ids.extend(cases.building_id.head(16).tolist())
        split = replace(split, buildings=split.buildings.loc[split.buildings.building_id.isin(ids)])
    batch_size = 4 if smoke else 2048
    base = MixedPresentation(
        sources,
        split,
        seven_targets(),
        output=output,
        device=device,
        policy=policy,
        residency=ResidencyConfig(
            refresh_every_epochs=schedule.refresh_every_epochs,
            window_steps=192,
            history_steps=97,
            windows_per_observation=2,
        ),
        sampling=SamplingConfig(
            seed=schedule.seed, batch_size=batch_size, examples_per_epoch=192 if smoke else None
        ),
        pumas=pumas,
    )
    return SequencePresentation(
        base,
        batch_size=batch_size,
        sequence_draws_per_observation=None if smoke else 4,
        cpu_sampling=True,
    )


def _fit(
    cell: Cell,
    root: Path,
    output: Path,
    device: str,
    *,
    smoke: bool,
    schedule: TrainingSchedule,
    transforms: dict,
    manifest_sha256: str | None,
) -> dict:
    started = perf_counter()
    split_root = root / "controls/split"
    split_file = split_root / "split.json"
    fitting_split_hash = digest(split_file)
    if transforms["split_sha256"] != fitting_split_hash:
        raise ValueError("Normalization and fitting population have different split hashes")
    split_metadata = json.loads(split_file.read_text())
    if (
        split_metadata.get("contract") != "mixed-building-split-v2"
        or split_metadata.get("status") != "complete"
    ):
        raise ValueError("Training requires the revised, complete station-disjoint split")
    paper_split_path = root / "panels/split/split.json"
    paper_split = json.loads(paper_split_path.read_text())
    if paper_split["provenance"]["parent_split_sha256"] != fitting_split_hash:
        raise ValueError("Development roster and fitting population have different parent splits")
    torch.set_num_threads(4)
    pa.set_cpu_count(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(schedule.seed)
    predictor, spec = build_cell(cell, transforms)
    development_panel = root / "panels/development"
    metadata = json.loads((development_panel / "panel.json").read_text())
    if (
        metadata["role"] != "development"
        or metadata["status"] != "complete"
        or metadata["layout"] != spec.layout.model_dump(mode="json")
        or metadata["split_sha256"] != digest(paper_split_path)
        or metadata["buildings"] != paper_split["counts"]["development"]
    ):
        raise ValueError("Development panel differs from the paper split or predictor layout")
    presentation = _presentation(
        root, output, device, smoke=smoke, split=MixedSplit.open(split_root), schedule=schedule
    )
    base = presentation.base
    if base.sources.layout != spec.layout:
        raise ValueError("Released fitting inputs differ from the frozen normalization schema")
    training = TrainingConfig(
        epochs=schedule.run_epochs,
        schedule_epochs=schedule.epochs,
        evaluate_every=5,
        checkpoint_every=25,
        validation_batch_size=4 if smoke else 128,
        optimizer=OptimizerConfig(minimum_learning_rate=1e-6),
    )
    recipe = {
        "cell": cell.record(),
        "smoke": smoke,
        "seed": schedule.seed,
        "schedule": schedule.model_dump(),
        "runtime": _runtime(device),
        "prediction": spec.model_dump(mode="json"),
        "training": training.model_dump(mode="json"),
        "sampling": base.sampling.model_dump(mode="json"),
        "sampling_device": "cpu",
        "residency": base.config.model_dump(mode="json"),
        "sequence": presentation.config.model_dump(mode="json"),
        "sequence_draws_per_observation": presentation.sequence_draws_per_observation,
        "source_policy": base.policy.model_dump(mode="json"),
        "pumas": base.pumas if smoke else None,
        "manifest_sha256": manifest_sha256,
        "fitting_transforms_sha256": digest(root / "controls/transforms.pt"),
        "split_sha256": fitting_split_hash,
        "paper_split_sha256": metadata["split_sha256"],
        "checkpoint_policy": "terminal_epoch",
        "validation_panel_sha256": digest(development_panel / "panel.json"),
        "validation_panel": "panels/development",
    }
    write_json(output / "recipe.json", recipe)
    predictor.to(device)

    def development(model: Predictor, size: int) -> dict:
        return assess_model(
            model,
            development_panel,
            batch_size=size,
            device=device,
            max_windows=32 if smoke else None,
        )

    result = fit_sequences(
        predictor,
        spec,
        presentation,
        training,
        output,
        assessment=development,
        selection="terminal",
    )
    with (output / "history.jsonl").open() as stream:
        terminal = json.loads(deque(stream, maxlen=1).pop())
    return {
        "cell": cell.name,
        "short_name": cell.short_name,
        "smoke": smoke,
        "completed_epoch": result.selected_epoch,
        "schedule": schedule.model_dump(),
        "rotations": schedule.rotations,
        "optimizer_steps": terminal["cumulative_optimizer_steps"],
        "sequences": terminal["cumulative_sequences"],
        "terminal_predictor": "predictor.pt",
        "terminal_sha256": digest(output / "predictor.pt"),
        "checkpoint_sha256": digest(output / f"checkpoint-{result.selected_epoch:04d}.pt"),
        "recipe_sha256": digest(output / "recipe.json"),
        "seconds": perf_counter() - started,
        "device": device,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
    }


def train(
    cell: Cell,
    data_root: Path,
    output: Path | None = None,
    device: str = "cuda",
    *,
    smoke: bool = False,
    dry_run: bool = False,
    schedule: TrainingSchedule | None = None,
    manifest_sha256: str | None = None,
) -> dict:
    """Fit one fresh model from local files with the paper schedule or a custom one.

    A dry run checks only model construction and returns its architecture record.
    Smoke fits two four-sequence batches and monitors at most 32 development
    windows. Both modes require the default schedule. A regular fit defaults
    to 12 rotations over 300 epochs. For a bounded run on national inputs, set
    `schedule.stop_after` and retain the intended schedule length in `epochs`.
    Use the same schedule for data acquisition and fitting. These fits require a
    fresh output path and return the completion record, with the final weights
    saved as predictor.pt. Neither mode uses seasonal test data. Pass the verified
    release digest for provenance when the caller has resolved a pinned manifest.

    Training sets process-wide PyTorch and Arrow thread counts, the PyTorch seed
    and float32 matrix multiplication precision. Run one fit per process.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected device 'cpu' or 'cuda'")
    if smoke and dry_run:
        raise ValueError("Choose either smoke or dry_run")
    if schedule is None:
        schedule = TrainingSchedule()
    if (smoke or dry_run) and schedule != TrainingSchedule():
        raise ValueError("Smoke and dry runs require the default schedule")
    if smoke:
        schedule = TrainingSchedule(stop_after=1)
    if not dry_run and output is None:
        raise ValueError("A fresh output path is required for training")
    if manifest_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", manifest_sha256):
        raise ValueError("Expected a SHA-256 release digest")
    transforms = torch.load(
        data_root / "controls/transforms.pt", weights_only=True, map_location="cpu"
    )
    if not re.fullmatch("[0-9a-f]{64}", str(transforms.get("split_sha256"))):
        raise ValueError("Training requires the revised, split-bound normalization")
    if dry_run:
        with torch.random.fork_rng(devices=[]):
            build_cell(cell, transforms)
        return cell.record()
    assert output is not None
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable, choose --device cpu or install CUDA-enabled PyTorch")
    output.mkdir(parents=True, exist_ok=False)
    status(output, "preparing", cell=cell.name, smoke=smoke)
    try:
        details = _fit(
            cell,
            data_root,
            output,
            device,
            smoke=smoke,
            schedule=schedule,
            transforms=transforms,
            manifest_sha256=manifest_sha256,
        )
        status(output, "complete", **details)
    except BaseException as error:
        status(output, "failed", cell=cell.name, smoke=smoke, error=repr(error))
        raise
    return json.loads((output / "status.json").read_text())
