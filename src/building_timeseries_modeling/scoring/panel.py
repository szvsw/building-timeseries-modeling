"""Join one configuration's summary blocks to its full, unfiltered case inventory."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..evaluation import HourlyTargets
from ..inference.annual_results import AnnualRun
from ..inference.statistics import CONTRASTS
from .collection import Configuration
from .specification import DIMENSIONS, PERIODS, STATES

FIELDS = (
    "n_valid",
    "reference_sum",
    "prediction_sum",
    "reference_m2",
    "absolute_error_sum",
    "squared_error_sum",
    "reference_max",
    "prediction_max",
    "reference_min",
    "prediction_min",
    "uses_inferred_zero",
)
_KEYS = ("model", "variant", "target", "unit", "kind", "case_id", "from_case_id")
_WIDTH = len(HourlyTargets.names)
_KINDS = ("annual", "retrofit", "climate", "combined")


@dataclass
class Panel:
    # Conditions occupy the first len(cases) rows. A pair points back to both
    # endpoint rows, including when either reference was unavailable.
    cases: pd.DataFrame
    start: np.ndarray
    end: np.ndarray
    series: np.ndarray
    ready: np.ndarray
    lookup: np.ndarray

    @classmethod
    def build(cls, runs: tuple[AnnualRun, ...]) -> "Panel":
        fields = ["building_id", "status", "severe_home", *DIMENSIONS]
        cases = pd.concat(
            [r.cases.loc[:, r.cases.columns.intersection(fields)] for r in runs],
            verify_integrity=True,
        )
        required = ["building_id", "period", "state_kind", "status", "climate_zone"]
        if not set(required) <= set(cases) or pd.isna(cases.loc[:, required]).to_numpy().any():
            raise ValueError("Incomplete case metadata")
        if not cases.period.isin(PERIODS).all() or not cases.state_kind.isin(STATES).all():
            raise ValueError("Unknown period or physical state")
        building, _ = pd.factorize(cases.building_id)
        cases["_building"] = building
        ready = cases.status.eq("ready").to_numpy(dtype=bool)
        cases["_full"] = np.bincount(building[ready], minlength=building.max() + 1)[building] == 6
        # Match endpoints before applying any period/state filters. Never use
        # the prediction row-group order to infer a dwelling's physical state.
        periods = cases.period.to_numpy()
        states = cases.state_kind.to_numpy()
        positions = {}
        for period in PERIODS:
            for state in STATES:
                selected = np.flatnonzero((periods == period) & (states == state))
                pos = np.full(building.max() + 1, -1)
                pos[building[selected]] = selected
                positions[period, state] = pos
        origin = [np.full(len(cases), -1)]
        destination = [np.arange(len(cases))]
        kinds = [np.zeros(len(cases), dtype=np.int8)]
        for contrast in CONTRASTS:
            a, b = positions[contrast.start], positions[contrast.end]
            pair = (a >= 0) & (b >= 0)
            origin.append(a[pair])
            destination.append(b[pair])
            kinds.append(np.full(pair.sum(), _KINDS.index(contrast.kind), dtype=np.int8))
        start, end, codes = map(np.concatenate, (origin, destination, kinds))
        lookup = np.full((len(_KINDS), len(cases)), -1)
        lookup[codes, end] = np.arange(len(end))
        available = ready[end] & ((start < 0) | ready[start])
        return cls(cases, start, end, codes, available, lookup)

    def indices(self, series: str) -> np.ndarray:
        kind = "annual" if series == "condition" else series
        return np.flatnonzero(self.series == _KINDS.index(kind))

    def load(self, runs: tuple[AnnualRun, ...], config: Configuration) -> dict[str, np.ndarray]:
        """One numeric matrix per field, indexed by series and target. No hourly I/O."""
        shape = (len(self.end), _WIDTH)
        values = {
            k: np.zeros(
                shape,
                dtype=bool
                if k == "uses_inferred_zero"
                else np.int16
                if k == "n_valid"
                else np.float64,
            )
            for k in FIELDS
        }
        seen = np.zeros(len(self.end), dtype=bool)
        for run in runs:
            locations = run.cases.loc[run.cases.status.eq("ready"), "construction_amy_id"]
            for loc in locations.unique():
                rows = run.summaries(config.model, location=loc, columns=[*_KEYS, *FIELDS])
                ids = self._verify(rows, config, loc)
                if seen[ids].any() or np.unique(ids).size != len(ids):
                    raise ValueError("Duplicate summary series")
                seen[ids] = True
                for k in FIELDS:
                    values[k][ids] = rows[k].to_numpy().reshape(-1, _WIDTH)
        if not np.array_equal(seen, self.ready):
            raise ValueError("Missing or unexpected summaries. Keep paired cases in one run.")
        return values

    def _verify(self, rows: pd.DataFrame, config: Configuration, location: str) -> np.ndarray:
        # The v1 writer emits the seven ordered targets together for each
        # series. Check the block identity before using the first row as key.
        if (
            len(rows) % _WIDTH
            or not rows.model.eq(config.model).all()
            or not rows.variant.eq(config.variant).all()
        ):
            raise ValueError("Inconsistent summary configuration")
        for column, expected in (("target", HourlyTargets.names), ("unit", HourlyTargets.units)):
            if not (rows[column].to_numpy().reshape(-1, _WIDTH) == expected).all():
                raise ValueError(f"Invalid summary {column} order")
        for column in ("case_id", "from_case_id", "kind"):
            codes = pd.factorize(rows[column])[0].reshape(-1, _WIDTH)
            if not (codes == codes[:, :1]).all():
                raise ValueError(f"Inconsistent {column} across targets")
        first = rows.iloc[::_WIDTH]
        kinds = pd.Categorical(first.kind, categories=_KINDS).codes
        end = self.cases.index.get_indexer(first.case_id)
        ids = self.lookup[kinds, end]
        start = self.cases.index.get_indexer(first.from_case_id)
        if (
            (kinds < 0).any()
            or (end < 0).any()
            or (ids < 0).any()
            or not np.array_equal(start, self.start[ids])
            or not np.array_equal(first.from_case_id.isna(), kinds == 0)
            or not self.cases.construction_amy_id.iloc[end].eq(location).all()
        ):
            raise ValueError("Invalid summary endpoint, location or pairing")
        if rows.n_valid.isna().any() or not rows.n_valid.between(0, 8760).all():
            raise ValueError("Invalid matched-hour count")
        return ids
