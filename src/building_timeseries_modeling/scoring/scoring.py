"""Reduce saved annual summaries without loading weather, weights or hourly predictions."""

import json
import math
import shutil
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from ..assets import _digest
from ..evaluation import HourlyTargets
from ..releases import _path
from .collection import Configuration, PredictionCollection
from .distributions import OBSERVATION_SCHEMA, Distributions
from .metrics import evaluate
from .panel import Panel
from .specification import DIMENSIONS, METRICS, Analysis, ScoringSuite


@dataclass
class Results:
    scores: pd.DataFrame
    coverage: pd.DataFrame
    suite: ScoringSuite
    provenance: dict
    quantiles: pd.DataFrame | None = None
    histograms: pd.DataFrame | None = None
    observations: tempfile.SpooledTemporaryFile[bytes] | None = None
    composites: pd.DataFrame | None = None

    def write(self, output: str | Path, *, csv: bool = False) -> None:
        """Write a fresh result directory. Install the completion manifest last."""
        root = Path(output)
        root.mkdir(parents=True, exist_ok=False)
        spec = root / "specification.yaml"
        spec.write_text(
            yaml.safe_dump(self.suite.model_dump(exclude_none=True), sort_keys=False),
            encoding="utf-8",
        )
        for name in ("scores", "coverage", "composites", "quantiles", "histograms"):
            table = getattr(self, name)
            if table is None:
                continue
            table.to_parquet(root / f"{name}.parquet", index=False, compression="zstd")
            if csv:
                folder = root / "csv"
                folder.mkdir(exist_ok=True)
                table.to_csv(root / f"{name}.csv", index=False)
                for key, part in table.groupby("analysis"):
                    part.to_csv(folder / f"{key}.{name}.csv", index=False)
        if self.observations is not None:
            self.observations.seek(0)
            with (root / "observations.parquet").open("wb") as out:
                shutil.copyfileobj(self.observations, out)
        outputs = {
            p.relative_to(root).as_posix(): _digest(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        manifest = dict(
            schema="scoring-results-v1",
            suite=self.suite.name,
            library_version=version("building-timeseries-modeling"),
            specification_sha256=outputs[spec.name],
            outputs=outputs,
            **self.provenance,
        )
        tmp = root / "manifest.tmp"
        tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(root / "manifest.json")


def _group_keys(table: pd.DataFrame) -> list[str]:
    return [
        "analysis",
        "model",
        "short_name",
        "variant",
        "series",
        "quantity",
        "population",
        "period_balance",
        "grouping",
        *(d for d in DIMENSIONS if d in table),
    ]


def _table(rows: list[dict], *, scores: bool) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    identity = [*_group_keys(table), "target", "unit"]
    if scores:
        identity.append("weighting")
    if table.duplicated(identity).any():
        raise ValueError("Duplicate score or coverage group")
    if scores:
        for metric in METRICS:
            if metric not in table:
                table[metric] = None
            table[metric] = table[metric].astype("float64")
    extra = [k for k in table.columns if k not in identity and k not in METRICS]
    return table.loc[:, [*identity, *extra, *(METRICS if scores else ())]]


def _summaries(collection: PredictionCollection, configs: tuple[Configuration, ...]):
    for c in configs:
        for run in collection.runs_for(c):
            m = run.manifest
            if not m["summaries"]:
                raise ValueError(f"Run lacks saved summaries: {run.root}")
            for name, info in m["files"].items():
                if name.startswith(f"{c.model}/summaries/"):
                    path = run.root / _path(name)
                    if not path.is_file() or path.stat().st_size != info["bytes"]:
                        raise ValueError(f"Missing or incomplete summary file: {path}")
                    yield info["bytes"]


def _scales(
    predictions: PredictionCollection, configs: tuple[Configuration, ...]
) -> dict[str, float]:
    """Check that all selected models and locations share the same target scales."""
    common: dict[str, float] = {}
    for config in configs:
        for run in predictions.runs_for(config):
            values = run.manifest["models"][config.model].get("target_scales")
            if (
                not isinstance(values, list)
                or len(values) != len(HourlyTargets.names)
                or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values)
            ):
                raise ValueError(
                    f"Invalid or missing fitting scales for {config.model} at {run.root}"
                )
            scales: dict[str, float] = dict(zip(HourlyTargets.names, values, strict=True))
            if common and common != scales:
                raise ValueError("Standardized MSE requires common fitting scales")
            common = scales
    return common


def _composites(
    scores: pd.DataFrame, suite: ScoringSuite, scales: dict[str, float]
) -> pd.DataFrame:
    """Preserve each target's pooling and divide by the same seven training variances."""
    names = [name for name, analysis in suite.analyses.items() if analysis.standardized_mse]
    rows = scores.loc[scores.analysis.isin(names)]
    terms = (rows.rmse / rows.target.map(scales)) ** 2
    keys = [*_group_keys(rows), "weighting"]
    result = (
        rows.assign(term=terms)
        .groupby(keys, sort=False, dropna=False, observed=True)
        .term.agg(n_targets="count", smse="mean")
        .reset_index()
    )
    result.loc[result.n_targets != len(scales), "smse"] = float("nan")
    return result


def plan(
    collection: PredictionCollection, configs: tuple[Configuration, ...], suite: ScoringSuite
) -> str:
    """Inspect local availability without reading summary values or writing files."""
    sizes = list(_summaries(collection, configs))
    if any(a.standardized_mse for a in suite.analyses.values()):
        _scales(collection, configs)
    lines = [f"{c.short_name}  {c.variant}" for c in configs]
    for key, a in suite.analyses.items():
        extra = "  + dwelling distributions" if a.distribution else ""
        if a.standardized_mse:
            extra += "  + seven-target standardized MSE"
        lines.append(f"{key}  {a.population}  {a.grouping}  {a.period_balance}{extra}")
    lines.append(f"{len(sizes):,} summary files, {sum(sizes):,} bytes. No hourly files required.")
    return "\n".join(lines)


def score(
    predictions: PredictionCollection,
    *,
    suite: ScoringSuite | None = None,
    analyses: list[str] | list[Analysis] | None = None,
    models: list[str] | None = None,
    variants: list[str] | None = None,
    periods: list[str] | None = None,
    states: list[str] | None = None,
    targets: list[str] | None = None,
    save_observations: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Results:
    """Compute one verified configuration at a time. No cross-model aggregation."""
    if analyses and isinstance(analyses[0], Analysis):
        named = {a.name: a for a in analyses if isinstance(a, Analysis) and a.name}
        if suite is not None or len(named) != len(analyses):
            raise ValueError("Pass distinct named analyses or a suite with selected names")
        suite = ScoringSuite(analyses=named)
        analyses = None
    names = [str(a) for a in analyses] if analyses else None
    resolved = (suite or ScoringSuite.overview()).select(
        names, periods=periods, states=states, targets=targets
    )
    configs = predictions.select(models, variants)
    plan(predictions, configs, resolved)
    if not save_observations:
        return _compute(predictions, configs, resolved, progress, Distributions())
    if not any(a.distribution for a in resolved.analyses.values()):
        raise ValueError("Select a distribution analysis to save individual observations")
    with ExitStack() as stack:
        raw = stack.enter_context(tempfile.SpooledTemporaryFile(max_size=4 * 1024**2, mode="w+b"))
        with pq.ParquetWriter(raw, OBSERVATION_SCHEMA, compression="zstd") as writer:
            result = _compute(
                predictions, configs, resolved, progress, Distributions(writer=writer)
            )
        raw.seek(0)
        result.observations = raw
        stack.pop_all()  # Transfer ownership of the open stream to the caller.
        return result


def _compute(
    predictions: PredictionCollection,
    configs: tuple[Configuration, ...],
    resolved: ScoringSuite,
    progress: Callable[[str], None] | None,
    distributions: Distributions,
) -> Results:
    scores, coverage = [], []
    previous = None
    panel = None
    sources = {}
    for i, config in enumerate(configs, start=1):
        runs = predictions.runs_for(config)
        if panel is None or previous != runs:
            panel = Panel.build(runs)
            previous = runs
            for run in runs:
                path = (run.root / "manifest.json").relative_to(predictions.root).as_posix()
                sources[path] = predictions.manifest_hashes[path]
        values = panel.load(runs, config)
        for key, a in resolved.analyses.items():
            identity = dict(
                analysis=key,
                **asdict(config),
                population=a.population,
                grouping=a.grouping,
                series=a.series,
                quantity=a.quantity,
                period_balance=a.period_balance,
            )
            for support, counts, group in evaluate(panel, values, a):
                coverage.append(identity | support)
                labels = identity | counts
                scores.extend(labels | row for row in group.pooled(a))
                distributions.add(a, labels, panel, group)
        del values
        if progress is not None:
            progress(f"Scored {i}/{len(configs)}  {config.short_name}  {config.variant}")
    if not scores:
        raise ValueError("No selected conditions or pairs in the prediction inventory")
    first = predictions.runs[0].manifest
    table = _table(scores, scores=True)
    composites = None
    metadata = {}
    if any(a.standardized_mse for a in resolved.analyses.values()):
        scales = _scales(predictions, configs)
        composites = _composites(table, resolved, scales)
        metadata["target_scales"] = scales
    return Results(
        table,
        _table(coverage, scores=False),
        resolved,
        dict(
            reference_sha256=first["reference_sha256"],
            reference_view=first["reference_view"],
            configurations=[
                dict(
                    **asdict(c),
                    checkpoint_sha256=predictions.runs_for(c)[0].manifest["models"][c.model][
                        "checkpoint_sha256"
                    ],
                )
                for c in configs
            ],
            prediction_manifests=sources,
            **metadata,
        ),
        composites=composites,
        quantiles=distributions.quantiles.frame(),
        histograms=distributions.histograms.frame(),
    )
