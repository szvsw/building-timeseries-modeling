"""Train one fresh Energy and AI cell from a mounted or downloaded release."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import torch
from matrix import CAMPAIGN_EPOCHS, MATRICES, PILOT_EPOCHS, Cell, build_cell

from building_timeseries_modeling.dataset import SourcePaths
from building_timeseries_modeling.ml.prediction import Predictor, seven_targets
from building_timeseries_modeling.resstock.sources import ResStockSources, digest
from building_timeseries_modeling.training.autoregressive import SequencePresentation, fit_sequences
from building_timeseries_modeling.training.loop import OptimizerConfig, TrainingConfig
from building_timeseries_modeling.training.mixed import MixedPresentation
from building_timeseries_modeling.training.planning import MixedSplit
from building_timeseries_modeling.training.records import status, write_json
from building_timeseries_modeling.training.residency import ResidencyConfig, SamplingConfig
from building_timeseries_modeling.training.selection import SelectionPolicy, plan_assignments

SEED = 20261103


def source_paths(root: Path) -> SourcePaths:
    metadata = root / "metadata"
    return SourcePaths(
        data=root / "current",
        metadata_cache=metadata / "source-cache-v1",
        options=metadata / "options_lookup.tsv",
        geography=metadata / "baseline-metadata.parquet",
        weather_crosswalk=metadata / "amy-weather-groups.parquet",
        weather=root / "weather",
    )


def smoke_locations(split: MixedSplit, policy: SelectionPolicy) -> tuple[str, ...]:
    """One populous fitting PUMA per baseline source, selected without reading outcomes."""
    buildings = split.buildings
    counts = (
        buildings.loc[buildings.source_future & buildings.role.eq("train")].groupby("puma").size()
    )
    plan = plan_assignments(counts.index, policy, seed=SEED, residency=0).rows
    plan["buildings"] = plan.puma.map(counts)
    chosen = plan.sort_values(["buildings", "puma"], ascending=[False, True]).drop_duplicates(
        "leaf_id"
    )
    if len(chosen) != 2:
        raise ValueError("Smoke needs fitting PUMAs for both current and future baseline cases")
    return tuple(chosen.puma)


def training_config(*, smoke: bool, pilot: bool) -> TrainingConfig:
    epochs = PILOT_EPOCHS if pilot else CAMPAIGN_EPOCHS
    return TrainingConfig(
        epochs=1 if smoke else epochs,
        schedule_epochs=600 if smoke or pilot else CAMPAIGN_EPOCHS,
        evaluate_every=5,
        checkpoint_every=25,
        validation_batch_size=4 if smoke else 128,
        optimizer=OptimizerConfig(minimum_learning_rate=1e-6),
    )


def residency_config(*, smoke: bool, pilot: bool) -> ResidencyConfig:
    return ResidencyConfig(
        refresh_every_epochs=100 if smoke or pilot else 25,
        window_steps=192,
        history_steps=97,
        windows_per_observation=2,
    )


def fit_cell(
    cell: Cell,
    root: Path,
    output: Path,
    device: str,
    *,
    smoke: bool,
    pilot: bool = False,
    smoke_development_panel: Path | None = None,
) -> None:
    from assess import assess_model

    if pilot and (smoke or smoke_development_panel is not None):
        raise ValueError("The sizing pilot requires production residency and full development")
    if pilot and cell.gru:
        raise ValueError("The 100-epoch pilot requires a feedforward cell")
    started = perf_counter()
    torch.set_num_threads(4)
    pa.set_cpu_count(4)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    transforms_path = root / "controls/transforms.pt"
    transforms = torch.load(transforms_path, weights_only=True, map_location="cpu")
    predictor, spec = build_cell(cell, transforms)
    split_root = root / "controls/split"
    fitting_split_hash = digest(split_root / "split.json")
    paper_split_path = root / "panels/split/split.json"
    paper_split = json.loads(paper_split_path.read_text())
    if paper_split["provenance"]["parent_split_sha256"] != fitting_split_hash:
        raise ValueError("Paper panel roster and fitting population have different parent splits")
    development_panel = smoke_development_panel or root / "panels/development"
    metadata = json.loads((development_panel / "panel.json").read_text())
    if (
        metadata["role"] != "development"
        or metadata["layout"] != spec.layout.model_dump(mode="json")
        or metadata["split_sha256"] != digest(paper_split_path)
        or (pilot and metadata["buildings"] != paper_split["counts"]["development"])
    ):
        raise ValueError("Development panel differs from the paper split or predictor layout")
    split = MixedSplit.open(split_root)
    policy = SelectionPolicy()
    pumas = None
    if smoke:
        policy = SelectionPolicy(
            current_baseline_fraction=1,
            future_baseline_fraction=1,
            future_mid_fraction=1,
            future_track_zero_fraction=1,
        )
        pumas = smoke_locations(split, policy)
    sources = ResStockSources.open(
        source_paths(root),
        root / "future",
        root / "controls/inventory",
        pumas=frozenset(pumas) if pumas else None,
        upgrades=(0,) if smoke else None,
    )
    if sources.layout != spec.layout:
        raise ValueError("Released fitting inputs differ from the frozen normalization schema")
    if pumas is not None:
        leaves = {leaf.leaf_id: leaf for leaf in policy.leaves()}
        training_ids = set(split.buildings.loc[split.buildings.role.eq("train"), "building_id"])
        ids = []
        assigned = plan_assignments(pumas, policy, seed=SEED, residency=0).rows
        for puma, leaf_id in assigned[["puma", "leaf_id"]].itertuples(index=False, name=None):
            cases = sources.candidates(puma, leaves[leaf_id])
            cases = cases.loc[cases.building_id.isin(training_ids)].sort_values("building_id")
            if cases.empty:
                raise ValueError(f"No fitting cases for smoke PUMA {puma}")
            ids.extend(cases.building_id.head(16).tolist())
        split = replace(split, buildings=split.buildings.loc[split.buildings.building_id.isin(ids)])
    batch_size = 4 if smoke else 2048
    sampling = SamplingConfig(
        seed=SEED, batch_size=batch_size, examples_per_epoch=192 if smoke else None
    )
    # Every cell draws the same 24-hour target sequence on 97-step eligible support.
    # The model crops its own 5/33/97-step trailing input only after the draw.
    residency = residency_config(smoke=smoke, pilot=pilot)
    base = MixedPresentation(
        sources,
        split,
        seven_targets(),
        output=output,
        device=device,
        policy=policy,
        residency=residency,
        sampling=sampling,
        pumas=pumas,
    )
    presentation = SequencePresentation(
        base, batch_size=batch_size, sequence_draws_per_observation=None if smoke else 4
    )
    training = training_config(smoke=smoke, pilot=pilot)
    recipe = {
        "cell": cell.record(legacy=True),
        "smoke": smoke,
        "pilot": pilot,
        "seed": SEED,
        "prediction": spec.model_dump(mode="json"),
        "training": training.model_dump(mode="json"),
        "sampling": sampling.model_dump(mode="json"),
        "residency": residency.model_dump(mode="json"),
        "sequence": presentation.config.model_dump(mode="json"),
        "sequence_draws_per_observation": presentation.sequence_draws_per_observation,
        "source_policy": policy.model_dump(mode="json"),
        "pumas": pumas,
        "fitting_transforms_sha256": digest(transforms_path),
        "split_sha256": fitting_split_hash,
        "paper_split_sha256": metadata["split_sha256"],
        "checkpoint_policy": "terminal_epoch",
        "validation_panel_sha256": digest(development_panel / "panel.json"),
        "validation_panel": str(smoke_development_panel)
        if smoke_development_panel
        else "panels/development",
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
            pilot=pilot,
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
    status(
        output,
        "complete",
        cell=cell.name,
        smoke=smoke,
        pilot=pilot,
        completed_epoch=result.selected_epoch,
        terminal_predictor="predictor.pt",
        terminal_sha256=digest(output / "predictor.pt"),
        seconds=perf_counter() - started,
        device=device,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=int, choices=range(12), required=True)
    parser.add_argument("--size", choices=MATRICES, default="full")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--smoke-development-panel",
        type=Path,
        help="A bounded development fixture from the paper roster.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="Two fitting PUMAs, eight sequences, bounded development assessment.",
    )
    modes.add_argument(
        "--pilot",
        action="store_true",
        help=f"Run {PILOT_EPOCHS} production epochs of a feedforward cell with full development.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build this model from released transforms and print its contract.",
    )
    args = parser.parse_args()
    if args.smoke_development_panel is not None and not args.smoke:
        parser.error("--smoke-development-panel requires --smoke")
    cell = MATRICES[args.size][args.cell]
    if args.dry_run:
        transforms = torch.load(
            args.data_root / "controls/transforms.pt", weights_only=True, map_location="cpu"
        )
        build_cell(cell, transforms)
        print(json.dumps(cell.record(legacy=True)))
        return
    if args.output is None:
        parser.error("--output is required for training")
    args.output.mkdir(parents=True, exist_ok=False)
    status(args.output, "preparing", cell=cell.name, smoke=args.smoke, pilot=args.pilot)
    try:
        fit_cell(
            cell,
            args.data_root,
            args.output,
            args.device,
            smoke=args.smoke,
            pilot=args.pilot,
            smoke_development_panel=args.smoke_development_panel,
        )
    except BaseException as error:
        status(
            args.output,
            "failed",
            cell=cell.name,
            pilot=args.pilot,
            error=repr(error),
            peak_allocated_bytes=torch.cuda.max_memory_allocated()
            if args.device == "cuda"
            else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == "cuda" else None,
        )
        raise


if __name__ == "__main__":
    main()
