"""Load, sample and score coincident net electricity demand at one location."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from ...assets import _digest
from ...evaluation import HourlyTargets, References
from .._artifacts import write_manifest
from ..collection import Configuration, PredictionCollection
from ..hourly.inputs import Location
from .metrics import measure, nested_sums
from .specification import AggregationSuite


def aggregation_sites(references: References) -> list[str]:
    """Return the construction weather IDs designated for aggregation."""
    states = references.states
    return sorted(states.loc[states.purpose.eq("aggregation"), "construction_amy_id"].unique())


def select_location(
    predictions: PredictionCollection,
    references: References,
    site: str,
    suite: AggregationSuite,
) -> Location:
    """Select matching current profiles before reading the hourly partitions.

    The default frame is the full eligible roster at a designated aggregation site.
    The explicit "available" mode permits a local subset on a common weather clock.
    """
    exact = []
    for request in suite.configurations:
        (config,) = predictions.select([request.model], [request.variant])
        if config in exact:
            raise ValueError(f"Duplicate predictor {config}")
        exact.append(config)
    # Match requested pairs exactly. Independent filters would form unwanted combinations.
    location = Location.select(
        predictions,
        references,
        site=site,
        configurations=tuple(exact),
        periods=["current"],
        states=suite.states,
        population=suite.population,
    )
    cases = location.cases
    if suite.locations == "aggregation":
        if site not in aggregation_sites(references):
            raise ValueError(f"Undesignated aggregation site {site}")
        expected = references.cases.loc[references.select(location=site, period="current")]
        selected = expected.state_kind.isin(suite.states) & ~expected.severe_home
        if not np.array_equal(expected.index[selected].sort_values(), cases.index.sort_values()):
            raise ValueError(f"Incomplete primary roster at {site}")
    else:
        expected = references.cases.loc[cases.index]
    states = references.states.set_index("state_key", verify_integrity=True).loc[expected.state_key]
    if (
        (suite.locations == "aggregation" and not states.purpose.eq("aggregation").all())
        or location.coverage.n_unavailable.any()
        or not expected.status.eq("ready").all()
        or not expected.construction_amy_id.eq(site).all()
        or any(
            col.isna().any() or col.nunique() != 1
            for col in (
                expected.operating_weather_id,
                expected.utc_offset_hours,
                states.amy_csv_sha256,
            )
        )
    ):
        raise ValueError("Expected complete current records sharing a weather file and clock")
    if len(suite.states) > 1 or suite.locations == "aggregation":
        paired = expected.pivot(index="building_id", columns="state_kind", values="current_pair_id")
        if (
            set(paired.columns) != {"baseline", "upgraded"}
            or paired.isna().any().any()
            or not paired.baseline.equals(paired.upgraded)
            or not paired.baseline.is_unique
            or location.coverage.n_cases.nunique() != 1
        ):
            raise ValueError("Mismatched current-weather pairs")
    if cases.building_id.nunique() < suite.sampling.group_sizes[-1]:
        raise ValueError(f"Group size exceeds eligible population at {site}")
    return location


@dataclass
class Profiles:
    """One location on a common clock. Columns are local hour ends, rows sorted IDs."""

    ids: np.ndarray
    values: dict[str, dict[Configuration | None, np.ndarray]]

    def series(self, name: str, config: Configuration | None) -> np.ndarray:
        if name == "retrofit_change":
            return np.subtract(
                self.values["upgraded"][config], self.values["baseline"][config], dtype=np.float64
            )
        return self.values[name][config]

    def reconstruct(
        self, ordered_ids: list[int], size: int, name: str, config: Configuration
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return simulated and predicted aggregate kW for a saved membership prefix."""
        ids = np.asarray(ordered_ids[:size])
        if size < 1 or ids.ndim != 1 or len(ids) != size or len(np.unique(ids)) != size:
            raise ValueError("Expected one distinct ID per member")
        rows = np.searchsorted(self.ids, ids)
        if (rows >= len(self.ids)).any() or not np.array_equal(self.ids[rows], ids):
            raise ValueError("Unknown dwelling")
        y = self.series(name, None)[rows]
        p = self.series(name, config)[rows]
        return y.sum(axis=0, dtype=np.float64), p.sum(axis=0, dtype=np.float64)


def read_profiles(location: Location, batch_size: int = 32) -> Profiles:
    """Gather one location in stable ID order, retaining only complete net-electricity years."""
    # A site may span climate zones. Scatter the reader's blocks back to a single stable order.
    ids = np.sort(location.cases.building_id.unique().astype(np.int64))
    i = HourlyTargets.names.index("net_electricity")
    values: dict[str, dict[Configuration | None, np.ndarray]] = {}
    for state, rows in location.cases.groupby("state_kind", observed=True):
        if not np.array_equal(rows.building_id.to_numpy(), ids):
            raise ValueError("Unmatched dwelling membership")
        values[str(state)] = {
            config: np.full((len(ids), 8760), np.nan, dtype=np.float32)
            for config in (None, *location.configs)
        }
    for batch in location.batches(batch_size):
        if not batch.valid[:, :, i].all():
            raise ValueError("Cannot change group membership within the year")
        dest = values[batch.cases.state_kind.iloc[0]]
        rows = np.searchsorted(ids, batch.cases.building_id.to_numpy())
        if batch.configuration == location.configs[0]:
            dest[None][rows] = batch.reference[:, :, i]
        dest[batch.configuration][rows] = batch.prediction[:, :, i]
    if not all(np.isfinite(x).all() for cell in values.values() for x in cell.values()):
        raise ValueError("Incomplete location profiles")
    return Profiles(ids, values)


def draw_orders(ids: np.ndarray, location: str, seed: int, draws: int, maximum: int) -> np.ndarray:
    """Row indices into sorted, eligible IDs. Each draw has one order for every group size."""
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or (ids[1:] <= ids[:-1]).any():
        raise ValueError("Expected strictly increasing integer dwelling IDs")
    if draws < 1 or not 1 <= maximum <= len(ids):
        raise ValueError("Need a positive draw count and a group size within the population")
    orders = np.empty((draws, maximum), dtype=np.int64)
    for draw in range(draws):
        key = f"{seed}:{location}:{draw}".encode()
        entropy = int.from_bytes(hashlib.sha256(key).digest()[:16], "big")
        orders[draw] = np.random.default_rng(entropy).permutation(len(ids))[:maximum]
    return orders


def _score(
    profiles: Profiles, location: Location, suite: AggregationSuite
) -> dict[str, pd.DataFrame]:
    site = location.cases.construction_amy_id.iloc[0]
    sample = suite.sampling
    sizes = sample.group_sizes
    draws = np.arange(sample.draws_per_location, dtype=np.int32)
    orders = draw_orders(profiles.ids, site, sample.seed, len(draws), sizes[-1])
    n = len(profiles.ids)
    tables = dict(
        membership=pd.DataFrame(
            dict(location=site, draw=draws, ordered_building_ids=list(profiles.ids[orders]))
        ),
        coverage=pd.DataFrame(
            dict(
                location=site,
                series=suite.series,
                n_assigned=int(location.coverage.n_cases.iloc[0]),
                n_quarantined=int(location.coverage.n_quarantined.iloc[0]),
                n_eligible=n,
                n_draws=len(draws),
                max_sampling_fraction=sizes[-1] / n,
            )
        ),
    )
    groups, daily = [], []
    for series in suite.series:
        truth = dict(nested_sums(profiles.series(series, None), orders, sizes))
        for config in location.configs:
            pred = profiles.series(series, config)
            for size, summed in nested_sums(pred, orders, sizes):
                group, days = measure(truth[size], summed, size, suite.analyses)
                labels = dict(
                    location=site,
                    model=config.model,
                    short_name=config.short_name,
                    variant=config.variant,
                    series=series,
                    group_size=size,
                )
                groups.append(group.assign(**labels, draw=draws))
                if days is not None:
                    daily.append(days.assign(**labels, draw=np.repeat(draws, 365)))
    tables["groups"] = pd.concat(groups, ignore_index=True)
    if daily:
        tables["daily_peaks"] = pd.concat(daily, ignore_index=True)
    return tables


def score_site(
    predictions: PredictionCollection,
    references: References,
    site: str,
    suite: AggregationSuite,
    output: Path,
    *,
    batch_size: int = 32,
) -> dict:
    """Write one site's membership, coverage and group scores to a fresh directory.

    Read at most batch_size dwelling-years per input block. Keep current net
    electricity profiles in memory for this site only. Return the final manifest.
    """
    if output.exists():
        raise FileExistsError(output)
    start = perf_counter()
    loc = select_location(predictions, references, site, suite)
    profiles = read_profiles(loc, batch_size)
    loaded = perf_counter()
    tables = _score(profiles, loc, suite)
    scored = perf_counter()
    output.mkdir(parents=True)
    spec = output / "specification.yaml"
    spec.write_bytes(yaml.safe_dump(suite.model_dump(), sort_keys=False).encode())
    files = {}
    for key, table in tables.items():
        path = output / f"{key}.parquet"
        table.to_parquet(path, compression="zstd", index=False)
        files[path.name] = dict(rows=len(table), bytes=path.stat().st_size, sha256=_digest(path))
    configurations = []
    for config in loc.configs:
        identity = loc.predictions.runs_for(config)[0].manifest["models"][config.model]
        configurations.append(
            dict(
                model=config.model,
                short_name=config.short_name,
                variant=config.variant,
                sha256=identity["checkpoint_sha256"],
                transforms_sha256=identity["transforms_sha256"],
            )
        )
    record = dict(
        schema=1,
        location=site,
        suite=suite.model_dump(),
        specification_sha256=_digest(spec),
        files=files,
        reference_sha256=references.release.sha256,
        reference_view="audited",
        prediction_manifests=loc.predictions.manifest_hashes,
        configurations=configurations,
        seconds=dict(load=loaded - start, score=scored - loaded, write=perf_counter() - scored),
    )
    return write_manifest(output, record)
