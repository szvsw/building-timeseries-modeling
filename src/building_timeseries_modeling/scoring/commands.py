"""CLI integration for local hourly scoring, sampling and cross-location pooling."""

import argparse
import sys
from pathlib import Path

import yaml

from ..evaluation import References
from ..inference.annual_results import _hourly
from ..releases import _path
from . import aggregation, hourly
from .collection import PredictionCollection
from .exposure import ExposureSuite, reduce_exposure
from .specification import _Loader


def _read(path: Path) -> dict:
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return raw


def _reduce(args: argparse.Namespace) -> None:
    inputs = []
    for root in args.inputs:
        if (root / "manifest.json").is_file():
            inputs.append(root)
        else:
            children = sorted(p for p in root.iterdir() if p.is_dir())
            if not children or any(not (p / "manifest.json").is_file() for p in children):
                raise ValueError(f"Expected complete site directories under {root}")
            inputs.extend(children)
    if args.suite:
        reduce_exposure(inputs, args.output, ExposureSuite.from_yaml(args.suite))
    else:
        kinds = {_read(p / "specification.yaml").get("kind", "hourly") for p in inputs}
        if kinds == {"aggregation"}:
            aggregation.reduce_aggregation(inputs, args.output)
        elif kinds == {"hourly"}:
            hourly.reduce_hourly(inputs, args.output)
        else:
            raise ValueError("Combine sites of one kind, hourly or aggregation")
    print(args.output / "manifest.json")


def _describe(location: hourly.Location) -> str:
    """Check selected prediction partition sizes without loading the time series."""
    sizes = []
    cells = location.cases[["construction_amy_id", "period", "state_kind"]].drop_duplicates()
    for config in location.configs:
        (run,) = location.predictions.runs_for(config)
        for site, period, state in cells.itertuples(index=False, name=None):
            name = _hourly(config.model, site, period, state)
            entry = run.manifest["files"].get(name)
            if entry is None or (run.root / name).stat().st_size != entry["bytes"]:
                raise ValueError(f"Missing or incomplete hourly partition {name}")
            sizes.append(entry["bytes"])
    weather = location.cases.operating_weather_id.nunique()
    return (
        f"{len(location.cases):,} eligible cases, {len(location.configs)} configurations, "
        f"{len(sizes):,} hourly files ({sum(sizes):,} bytes), {weather:,} operating weather IDs"
    )


def _sites(
    args: argparse.Namespace, suite: hourly.HourlySuite | aggregation.AggregationSuite
) -> None:
    if args.save_observations:
        raise ValueError("--save-observations applies to summary suites")
    if not args.references:
        raise ValueError("Supply --references for scoring retained predictions")
    if not args.dry_run and (args.output is None or args.output.exists()):
        raise ValueError("Use --output with a fresh directory")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("Use a positive batch size")
    if args.download_weather and args.offline:
        raise ValueError("--download-weather conflicts with --offline")
    if isinstance(suite, hourly.HourlySuite):
        suite = suite.select(
            args.analyses, periods=args.periods, states=args.states, targets=args.targets
        )
        _, skipped = suite.resolve_weather(args.weather or args.download_weather)
        if skipped:
            print(
                f"Skipping {', '.join(skipped)}. Use --weather for cached windows.", file=sys.stderr
            )
    elif any(
        (
            args.analyses,
            args.models,
            args.variants,
            args.periods,
            args.states,
            args.targets,
            args.weather,
            args.weather_cache,
            args.download_weather,
            args.csv,
        )
    ):
        raise ValueError("Specify aggregation selections in the suite. Aggregation writes Parquet.")
    predictions = PredictionCollection.open(args.predictions)
    refs = References.open(
        args.references, sha256=args.sha256, cache=args.cache, offline=args.offline
    )
    sites = set(predictions.locations)
    if isinstance(suite, aggregation.AggregationSuite) and suite.locations == "aggregation":
        sites &= set(aggregation.aggregation_sites(refs))
    if args.location and args.location != "all":
        sites &= {args.location}
    if not sites:
        raise ValueError("No eligible prediction locations for this selection")
    for site in sorted(sites):
        if "/" in _path(site):
            raise ValueError("Expected a single location identifier")
        if args.dry_run:
            if isinstance(suite, hourly.HourlySuite):
                loc = hourly.select_location(
                    predictions, refs, site, suite, models=args.models, variants=args.variants
                )
            else:
                loc = aggregation.select_location(predictions, refs, site, suite)
            print(site, _describe(loc))
            continue
        dest = args.output / site if len(sites) > 1 else args.output
        if isinstance(suite, hourly.HourlySuite):
            hourly.score_site(
                predictions,
                refs,
                site,
                suite,
                dest,
                models=args.models,
                variants=args.variants,
                batch_size=args.batch_size or 16,
                weather=args.weather,
                weather_cache=args.weather_cache,
                download_weather=args.download_weather,
                csv=args.csv,
            )
        else:
            aggregation.score_site(
                predictions, refs, site, suite, dest, batch_size=args.batch_size or 32
            )
        print(dest / "manifest.json", flush=True)


def handle(args: argparse.Namespace) -> bool:
    """Handle chronological suites, leaving the standard summary workflow unchanged."""
    if args.action == "reduce":
        try:
            _reduce(args)
        except KeyError as exc:
            raise ValueError(f"Missing required field in site results: {exc}") from exc
        return True
    raw = _read(args.suite) if args.suite else {}
    kind = raw.get("kind")
    if kind is None:
        if args.action == "score" and any(
            (
                args.references,
                args.sha256,
                args.cache,
                args.offline,
                args.location,
                args.batch_size is not None,
                args.weather,
                args.weather_cache,
                args.download_weather,
            )
        ):
            raise ValueError(
                "Retained prediction options require kind: hourly or kind: aggregation in the suite"
            )
        return False
    if kind == "hourly":
        suite = hourly.HourlySuite.model_validate(raw)
    elif kind == "aggregation":
        suite = aggregation.AggregationSuite.model_validate(raw)
    elif kind == "exposure":
        suite = ExposureSuite.model_validate(raw)
    else:
        raise ValueError("Expected hourly, aggregation or exposure as suite kind")
    if args.action == "list":
        spec = suite.model_dump(mode="json")
        if args.analysis:
            if args.analysis not in spec["analyses"]:
                raise ValueError(f"Unknown analysis {args.analysis}")
            spec["analyses"] = {args.analysis: spec["analyses"][args.analysis]}
        print(yaml.safe_dump(spec, sort_keys=False).rstrip())
    elif isinstance(suite, ExposureSuite):
        raise ValueError("Use evaluate reduce --suite with exposure measurements")
    else:
        _sites(args, suite)
    return True
