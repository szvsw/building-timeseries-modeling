"""Acquire the recorded schedules, published building states and weather for full-year runs."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from ..dataset import CHANNELS
from ..evaluation import References
from ..resstock.publication import PublishedMetadata, exclude_ev_pv
from . import recorded_sources as source
from .weather import Weather, _county_clocks


@dataclass(frozen=True, eq=False)
class RecordedYear:
    """Treat shared inputs as read-only. All arrays are CPU float32 in local standard time.

    A single effective building row, [35040,12] recorded activities and two
    [8760,6] weather years. Construction AMY supplies controls throughout.
    Operating weather drives the simulation. Unavailable activities remain NaN.
    """

    case_id: str
    state: pd.DataFrame
    activities: np.ndarray
    construction: np.ndarray
    operating: np.ndarray


class RecordedInputs:
    """Load bounded case batches without fetching EnergyPlus reference partitions.

    On demand, project public metadata per upgrade, extract the schedules from
    each published AMY Parquet file and fetch individual projected ZIP members.
    Reuse verified files under cache/recorded across calls and processes. Use
    as a context manager and issue one load at a time, grouping by location.
    """

    def __init__(self, refs: References, cache: Path, *, offline: bool = False, workers: int = 4):
        if workers < 1:
            raise ValueError("Positive worker count required")
        self.root = Path(cache) / "recorded"
        self.offline = offline
        self.cases = refs.cases
        self.states = refs.states.set_index("state_key", drop=False, verify_integrity=True)
        self.weather = refs.weather.set_index("weather_id", drop=False, verify_integrity=True)
        self._pool = ThreadPoolExecutor(workers)
        self._weather = lru_cache(maxsize=32)(self._read_weather)
        self._metadata = lru_cache(maxsize=32)(self._projection)
        self._effective = lru_cache(maxsize=32)(self._resolve)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._weather.cache_clear()
        self._metadata.cache_clear()
        self._effective.cache_clear()

    def _projection(self, upgrade: int) -> Path:
        group = self.states.loc[self.states.upgrade.eq(upgrade)]
        if group.metadata_uri.nunique() != 1 or group.metadata_etag.nunique() != 1:
            raise ValueError(f"Missing or ambiguous metadata for upgrade {upgrade}")
        ids = np.sort(group.building_id.to_numpy(dtype=np.int64))
        uri, etag = group.metadata_uri.iloc[0], group.metadata_etag.iloc[0]
        return source.cached(
            self.root,
            "metadata",
            (uri, etag, sha256(ids.tobytes()).hexdigest()),
            lambda p: source.metadata(p, uri, etag, ids),
            offline=self.offline,
        )

    def _resolve(self, upgrade: int, location: str) -> pd.DataFrame:
        group = self.states.loc[
            self.states.upgrade.eq(upgrade) & self.states.construction_amy_id.eq(location)
        ]
        paths = {0: self._metadata(0), upgrade: self._metadata(upgrade)}
        selected = PublishedMetadata(paths).resolve(
            upgrade, group.building_id.to_numpy(dtype=np.int64)
        )
        rows = exclude_ev_pv(selected).rows
        if len(rows) != len(group):
            raise ValueError("Published states unavailable or ineligible")
        clocks = _county_clocks().loc[group.county.tolist()]
        if not np.array_equal(
            clocks.utc_offset_hours.to_numpy(), group.utc_offset_hours.to_numpy()
        ):
            raise ValueError("Published county differs from replay clock")
        dst = clocks.dst_enabled.to_numpy(dtype=bool)
        static = (
            group[
                [
                    "building_id",
                    "state_key",
                    "physical_state_hash",
                    "construction_amy_id",
                    "county",
                    "utc_offset_hours",
                ]
            ]
            .reset_index(drop=True)
            .assign(
                dst_enabled=dst,
                dst_start_day=dst * 70,
                dst_end_day=dst * 308,
            )
        )
        return pd.concat([static, rows], axis=1).set_index(
            "state_key", drop=False, verify_integrity=True
        )

    def _read_weather(self, key: str) -> np.ndarray:
        row = self.weather.loc[key]
        path = source.cached(
            self.root,
            "weather",
            (row.weather_id, row.recipe, row.raw_sha256, row.operating_weather_id),
            lambda p: source.weather_file(p, row),
            offline=self.offline,
        )
        if row.recipe == "published_amy_csv":
            table = pd.read_csv(path)
            hours = pd.date_range("2018-01-01 01:00", periods=8760, freq="h")
            if not pd.DatetimeIndex(table.date_time).as_unit("ns").equals(hours):
                raise ValueError("Incorrect AMY clock")
            values = table[list(CHANNELS)].to_numpy(dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError("Incomplete AMY")
            return values
        return Weather.from_epw(path).hourly[0].numpy()

    def _activities(self, key: str) -> tuple[np.ndarray, pd.DataFrame]:
        row = self.states.loc[key]
        path = source.cached(
            self.root,
            "activities",
            (key, row.physical_state_hash, row.source_sha256, float(row.utc_offset_hours)),
            lambda p: source.schedules(p, row),
            offline=self.offline,
        )
        with np.load(path, allow_pickle=False) as saved:
            stats = {
                f"{name}.{field}": [value]
                for field, k in (("mean", "means"), ("status", "status"))
                for name, value in zip(source.DRIVERS, saved[k], strict=True)
            }
            return saved["data"], pd.DataFrame(stats)

    def load(self, case_ids: Sequence[str]) -> list[RecordedYear]:
        """Return requested years in input order. No target or scoring eligibility filters."""
        if len(case_ids) == 0:
            return []
        cases = self.cases.loc[list(case_ids)]
        states = self.states.loc[cases.state_key.tolist()]
        for field in ("building_id", "upgrade", "physical_state_hash", "construction_amy_id"):
            if not np.array_equal(cases[field].to_numpy(), states[field].to_numpy()):
                raise ValueError(f"Case and recorded state disagree on {field}")
        operating = self.weather.loc[cases.weather_id.tolist()]
        construction = self.weather.loc[cases.construction_amy_id.tolist()]
        current = cases.period.eq("current")
        if (
            not np.array_equal(
                operating.operating_weather_id.to_numpy(), cases.operating_weather_id.to_numpy()
            )
            or not np.array_equal(
                construction.raw_sha256.to_numpy(), states.amy_csv_sha256.to_numpy()
            )
            or not np.array_equal(
                cases.period.eq("current").to_numpy(),
                operating.recipe.eq("published_amy_csv").to_numpy(),
            )
            or not cases.weather_id[current].eq(cases.construction_amy_id[current]).all()
        ):
            raise ValueError("Case and assigned weather disagree")
        projections = [self._pool.submit(self._metadata, int(up)) for up in {0, *states.upgrade}]
        weather = {
            k: self._pool.submit(self._weather, k)
            for k in dict.fromkeys([*cases.construction_amy_id, *cases.weather_id])
        }
        activities = {k: self._pool.submit(self._activities, k) for k in cases.state_key.unique()}
        for projection in projections:
            projection.result()
        inputs = {}
        for key, task in activities.items():
            row = self.states.loc[key]
            static = (
                self._effective(int(row.upgrade), row.construction_amy_id)
                .loc[[key]]
                .reset_index(drop=True)
            )
            data, stats = task.result()
            inputs[key] = (pd.concat([static, stats], axis=1), data)
        return [
            RecordedYear(
                key,
                inputs[row.state_key][0],
                inputs[row.state_key][1],
                weather[row.construction_amy_id].result(),
                weather[row.weather_id].result(),
            )
            for key, row in cases.iterrows()
        ]
