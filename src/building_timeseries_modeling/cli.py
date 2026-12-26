"""Command-line access to verified datasets, seasonal training and full-year replay."""

import argparse
import json
import sys
from http.client import HTTPException
from pathlib import Path

from .releases import RELEASES, open_release
from .training.schedule import TrainingSchedule


def _scoring_options(scoring: argparse.ArgumentParser, reduction: argparse.ArgumentParser) -> None:
    inputs = scoring.add_argument_group("Retained hourly predictions")
    inputs.add_argument("--references", help="Reference release name or pinned manifest")
    inputs.add_argument("--sha256", help="SHA-256 of an explicit reference manifest")
    inputs.add_argument("--cache", type=Path, help="Reference and recorded input cache")
    inputs.add_argument("--offline", action="store_true", help="Require all inputs in cache")
    inputs.add_argument("--location", help="Construction weather ID (default all supplied sites)")
    inputs.add_argument("--batch-size", type=int, help="Dwelling-years per read")
    inputs.add_argument("--weather", action="store_true", help="Enable cached weather windows")
    inputs.add_argument("--weather-cache", type=Path, help="Override recorded weather cache")
    inputs.add_argument(
        "--download-weather",
        action="store_true",
        help="Enable weather windows and download missing weather",
    )
    reduction.add_argument(
        "--inputs", type=Path, nargs="+", required=True, help="Site directories or their parent"
    )
    reduction.add_argument(
        "--suite", type=Path, help="Optional exposure suite for saved window measurements"
    )
    reduction.add_argument("--output", type=Path, required=True, help="Fresh directory")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="btm")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("evaluate", help="Replay or score recorded dwelling-years")
    actions = evaluation.add_subparsers(dest="action", required=True)
    inspect = actions.add_parser("inspect", help="List available predictions and reset policies")
    inspect.add_argument("--predictions", type=Path, required=True)
    listing = actions.add_parser("list", help="Explain analyses in a scoring suite")
    listing.add_argument("--suite", type=Path, help="YAML suite (default hourly overview)")
    listing.add_argument("--analysis", help="Explain one analysis in detail")
    scoring = actions.add_parser(
        "score", help="Score local summaries or retained predictions", allow_abbrev=False
    )
    scoring.add_argument("--predictions", type=Path, required=True, help="Run or collection")
    scoring.add_argument("--suite", type=Path, help="YAML suite (default hourly overview)")
    scoring.add_argument("--analyses", nargs="+", help="Names from evaluate list")
    scoring.add_argument("--models", nargs="+", help="Model IDs, short names or all")
    scoring.add_argument("--variants", nargs="+", help="E.g. continuous reset-25h reset-101h")
    scoring.add_argument("--periods", nargs="+", help="Destination periods for comparisons")
    scoring.add_argument("--states", nargs="+", help="Destination states for comparisons")
    scoring.add_argument("--targets", nargs="+", help="Target names or all")
    scoring.add_argument("--output", type=Path, help="Fresh directory for results")
    scoring.add_argument("--csv", action="store_true", help="Also export CSVs by analysis")
    scoring.add_argument(
        "--save-observations",
        action="store_true",
        help="Save one Parquet row per dwelling-year in distribution analyses",
    )
    scoring.add_argument("--dry-run", action="store_true", help="Check inputs and report sizes")
    reduction = actions.add_parser(
        "reduce", help="Pool location scores or screen saved exposures", allow_abbrev=False
    )
    _scoring_options(scoring, reduction)
    inference = actions.add_parser(
        "infer", help="Predict, summarize and optionally retain hourly outputs", allow_abbrev=False
    )
    inference.add_argument("--release", required=True, help="Reference release or pinned manifest")
    inference.add_argument("--sha256", help="SHA-256 for an explicit reference manifest")
    inference.add_argument(
        "--checkpoints",
        required=True,
        help="Registered model collection, local model directory, predictor or pinned manifest",
    )
    inference.add_argument("--checkpoint-sha256", help="SHA-256 of the checkpoint manifest")
    inference.add_argument("--location", required=True, help="Construction AMY ID or all")
    inference.add_argument(
        "--models", nargs="+", required=True, help="Model IDs, short names or all"
    )
    inference.add_argument("--periods", nargs="+", choices=("current", "mid", "late", "all"))
    inference.add_argument("--states", nargs="+", choices=("baseline", "upgraded", "all"))
    inference.add_argument("--buildings", nargs="+", type=int, help="Restrict to dwelling IDs")
    inference.add_argument("--cases", nargs="+", help="Restrict to case IDs")
    inference.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    inference.add_argument(
        "--save-hourly", nargs="+", help="Selected model names or all (default none)"
    )
    inference.add_argument(
        "--no-summaries",
        action="store_true",
        help="Skip numerical references, requires --save-hourly all",
    )
    inference.add_argument("--batch-size", type=int, default=2, help="Dwellings per batch (2)")
    inference.add_argument(
        "--chunk-hours", type=int, default=168, help="Hours per forward chunk (168)"
    )
    inference.add_argument("--reset-every-hours", type=int, help="Restart GRUs at this interval")
    inference.add_argument("--workers", type=int, default=4, help="Input reader threads (4)")
    inference.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    inference.add_argument("--cache", type=Path, help="Override the cache directory")
    inference.add_argument("--offline", action="store_true", help="Require all inputs to be cached")
    training = commands.add_parser("train", help="Inspect and run the seasonal training recipe")
    fits = training.add_subparsers(dest="action", required=True)
    fits.add_parser("list", help="List the 24 model IDs, short names and parameter counts offline")
    fit = fits.add_parser("fit", help="Train one model in a fresh directory", allow_abbrev=False)
    fit.add_argument("--model", required=True, help="Model ID or short name from btm train list")
    inputs = fit.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--release", help="Revised release name, manifest path or URI")
    inputs.add_argument("--data-root", type=Path, help="Already prepared, trusted local inputs")
    fit.add_argument("--sha256", help="Trusted manifest digest for --release")
    fit.add_argument("--cache", type=Path, help="Cache directory for --release")
    fit.add_argument("--offline", action="store_true", help="Only use verified cached inputs")
    fit.add_argument("--workers", type=int, help="Concurrent downloads (8)")
    fit.add_argument("--output", type=Path, help="New output directory, required for fits")
    fit.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = fit.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="Build the model using only transforms"
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Two optimizer steps and bounded diagnostics"
    )
    mode.add_argument(
        "--full", action="store_true", help="Run the default 300-epoch training schedule"
    )
    mode.add_argument(
        "--config", type=Path, help="Select inputs and fit using a TOML training schedule"
    )
    data = commands.add_parser("data", help="Inspect and fetch research datasets")
    actions = data.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="List known releases without contacting their sources")
    for action, help_text in (
        ("inspect", "Read the manifest and estimate the size of a selection"),
        ("fetch", "Download and verify an explicit selection"),
    ):
        cmd = actions.add_parser(action, help=help_text, description=help_text, allow_abbrev=False)
        cmd.add_argument("release", help="Known release name, manifest path or manifest URI")
        cmd.add_argument("--sha256", help="Trusted manifest digest, required for a path or URI")
        cmd.add_argument("--cache", type=Path, help="Override the cache directory")
        cmd.add_argument("--offline", action="store_true", help="Use only verified cached files")
        select = cmd.add_mutually_exclusive_group(required=action == "fetch")
        select.add_argument("--all", action="store_true", help="Select the complete release")
        select.add_argument("--path", action="append", help="Relative file path (repeatable)")
        select.add_argument("--metadata-only", action="store_true", help="Skip hourly targets")
        select.add_argument("--smoke", action="store_true", help="Select a bounded training run")
        select.add_argument(
            "--training", action="store_true", help="Select the default training inputs"
        )
        select.add_argument(
            "--config", type=Path, help="Select inputs for a TOML training schedule"
        )
        select.add_argument("--location", help="Historical weather location ID or 'all'")
        cmd.add_argument("--periods", nargs="+", choices=("current", "mid", "late", "all"))
        cmd.add_argument("--states", nargs="+", choices=("baseline", "upgraded", "all"))
        if action == "fetch":
            cmd.add_argument("--workers", type=int, default=8, help="Concurrent downloads (8)")
    return parser


def _train(args: argparse.Namespace) -> None:
    from .training.recipe import MATRICES, train

    cells = [cell for group in MATRICES.values() for cell in group]
    if args.action == "list":
        for cell in cells:
            print(f"{cell.name:<34} {cell.short_name:<12} {cell.parameters:>9,} parameters")
        return
    models = {key: cell for cell in cells for key in (cell.name, cell.short_name)}
    if args.model not in models:
        raise ValueError("Unknown model ID or short name. See btm train list")
    if not args.dry_run:
        if args.output is None or args.output.exists():
            raise ValueError("Use --output with a fresh directory")
        if args.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable. Choose --device cpu or install CUDA PyTorch")
    schedule = TrainingSchedule.load(args.config) if args.config else None
    digest = None
    root = args.data_root
    if root is None:
        release = open_release(
            args.release, sha256=args.sha256, cache=args.cache, offline=args.offline
        )
        selection = release.training(schedule=schedule, smoke=args.smoke, dry_run=args.dry_run)
        digest = release.sha256
        print(
            f"Verifying {len(selection.files):,} files ({selection.size:,} bytes)", file=sys.stderr
        )
        root = selection.fetch(workers=args.workers if args.workers is not None else 8)
    elif args.sha256 or args.cache or args.offline or args.workers is not None:
        raise ValueError("Download options require --release. A local --data-root is used directly")
    result = train(
        models[args.model],
        data_root=root,
        output=args.output,
        device=args.device,
        smoke=args.smoke,
        dry_run=args.dry_run,
        manifest_sha256=digest,
        schedule=schedule,
    )
    print(json.dumps(result, indent=2))


def _infer(args: argparse.Namespace) -> None:
    import torch

    from .evaluation import References
    from .inference.annual import infer

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    refs = References.open(args.release, sha256=args.sha256, cache=args.cache, offline=args.offline)
    run = infer(
        refs,
        location=args.location,
        models=args.models,
        checkpoints=args.checkpoints,
        checkpoint_sha256=args.checkpoint_sha256,
        output=args.output,
        periods=args.periods or (),
        states=args.states or (),
        buildings=args.buildings or (),
        case_ids=args.cases or (),
        save_hourly=args.save_hourly or (),
        summaries=not args.no_summaries,
        device=args.device,
        batch_size=args.batch_size,
        chunk_hours=args.chunk_hours,
        reset_every_hours=args.reset_every_hours,
        workers=args.workers,
    )
    print(
        f"{len(run.cases)} cases x {len(run.manifest['models'])} models, "
        f"{run.manifest['available_references']} available references"
    )
    print(run.root / "manifest.json")


def _evaluate(args: argparse.Namespace) -> None:
    if args.action == "infer":
        return _infer(args)
    from .scoring import PredictionCollection, ScoringSuite, score
    from .scoring.scoring import plan

    if args.action == "inspect":
        print(PredictionCollection.open(args.predictions).describe())
        return
    from .scoring.commands import handle

    if handle(args):
        return
    suite = ScoringSuite.from_yaml(args.suite) if args.suite else ScoringSuite.overview()
    if args.action == "list":
        if args.analysis:
            if args.analysis not in suite.analyses:
                raise ValueError(f"Unknown analysis {args.analysis}")
            item = suite.analyses[args.analysis]
            print(item.describe(args.analysis))
        else:
            print(f"{'Analysis':28} {'Series':12} {'Quantity':13} {'Grouping':26} Requires")
            for key, item in suite.analyses.items():
                print(f"{key:28} {item.series:12} {item.quantity:13} {item.grouping:26} summaries")
        return
    if not args.dry_run and (args.output is None or args.output.exists()):
        raise ValueError("Use --output with a fresh directory")
    suite = suite.select(
        args.analyses, periods=args.periods, states=args.states, targets=args.targets
    )
    predictions = PredictionCollection.open(args.predictions)
    if args.dry_run:
        print(plan(predictions, predictions.select(args.models, args.variants), suite))
        return
    results = score(
        predictions,
        suite=suite,
        models=args.models,
        variants=args.variants,
        save_observations=args.save_observations,
        progress=lambda text: print(text, file=sys.stderr, flush=True),
    )
    try:
        results.write(args.output, csv=args.csv)
    finally:
        if results.observations is not None:
            results.observations.close()
    print(f"{len(results.scores):,} score rows, {len(results.coverage):,} coverage rows")
    if results.composites is not None:
        print(f"{len(results.composites):,} composite rows")
    if results.quantiles is not None:
        print(f"{len(results.quantiles):,} quantile rows")
    if results.histograms is not None:
        print(f"{len(results.histograms):,} histogram rows")
    print(args.output / "manifest.json")


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.command == "evaluate":
        try:
            _evaluate(args)
        except (ValueError, OSError, RuntimeError, ImportError, HTTPException) as error:
            parser.exit(1, f"btm evaluate {args.action}: {error}\n")
        return
    if args.command == "train":
        try:
            _train(args)
        except (ValueError, OSError, RuntimeError, ImportError, HTTPException) as error:
            parser.exit(1, f"btm train {args.action}: {error}\n")
        return
    if args.action == "list":
        for name, (uri, digest) in RELEASES.items():
            print(f"{name}  {uri}  SHA-256 {digest}")
        return

    if (args.periods or args.states) and args.location is None:
        parser.error("--periods and --states require --location")
    if args.action == "fetch" and args.workers < 1:
        parser.error("--workers must be positive")
    try:
        schedule = TrainingSchedule.load(args.config) if args.config else None
        release = open_release(
            args.release, sha256=args.sha256, cache=args.cache, offline=args.offline
        )
        if schedule is not None or args.training or args.smoke:
            selection = release.training(schedule=schedule, smoke=args.smoke)
        else:
            unfiltered = args.path is None and args.location is None and not args.metadata_only
            selection = release.select(
                paths=args.path or (),
                location=args.location,
                periods=args.periods or (),
                states=args.states or (),
                metadata_only=args.metadata_only,
                all_files=args.all or (args.action == "inspect" and unfiltered),
            )
        print(f"Manifest SHA-256 {release.sha256}")
        count = len(selection.files)
        noun = "file" if count == 1 else "files"
        print(f"Selected {count} {noun} ({selection.size} bytes)", flush=True)
        if args.action == "fetch":
            print(selection.fetch(workers=args.workers))
    except (ValueError, OSError, RuntimeError, ImportError, HTTPException) as error:
        parser.exit(1, f"btm data {args.action}: {error}\n")
