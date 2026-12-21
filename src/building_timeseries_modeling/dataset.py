"""Compacted ResStock source access and explicit observation identities.

The existing AMY publication adapter is implemented here. ObservationCatalog also
accepts future cases, but future compaction/physical-state ingestion is separate.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from pydantic import BaseModel, ConfigDict

from .resstock.encoding import StaticLayout
from .resstock.preparation import PreparedWeather
from .resstock.publication import PublishedMetadata, exclude_ev_pv

CHANNELS = (
    "Dry Bulb Temperature [°C]",
    "Relative Humidity [%]",
    "Wind Speed [m/s]",
    "Global Horizontal Radiation [W/m2]",
    "Direct Normal Radiation [W/m2]",
    "Diffuse Horizontal Radiation [W/m2]",
)


def county_clocks(options: Path) -> pd.DataFrame:
    """Use the release's county policy, including its declared Hawaii setting."""
    records = []
    with options.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source, delimiter="\t"):
            if not row or row[0] != "County":
                continue
            values = dict(cell.split("=", 1) for cell in row[3:] if "=" in cell)
            records.append(
                {
                    "in.county": Path(values["weather_station_epw_filepath"]).stem,
                    "utc_offset_hours": float(values["site_time_zone_utc_offset"]),
                    "dst_enabled": values["simulation_control_daylight_saving_enabled"] == "true",
                }
            )
    result = pd.DataFrame(records)
    if result.empty or result["in.county"].duplicated().any():
        raise ValueError("Expected a unique release clock policy per county")
    return result


def read(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    # ParquetFile avoids inferring conflicting Hive types from upgrade=0 folders.
    return pq.ParquetFile(path).read(columns=columns).to_pandas()


class SourcePaths(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    data: Path
    metadata_cache: Path
    weather: Path
    options: Path
    geography: Path
    weather_crosswalk: Path


@dataclass(frozen=True)
class ObservationCatalog:
    """Only recorded observations; duplicate four-part predictions are not new examples."""

    namespace: str
    rows: pd.DataFrame

    def __post_init__(self) -> None:
        keys = ["building_id", "upgrade_id", "weather_id"]
        required = [*keys, "observation_row", "weather_content_id", "weather_site_id"]
        if not set(required).issubset(self.rows) or self.rows[required].isna().to_numpy().any():
            raise ValueError("Incomplete observation identities")
        if self.rows.duplicated(keys).any() or self.rows.observation_row.duplicated().any():
            raise ValueError("Repeated state/weather realizations require a new dataset namespace")

    def save(self, path: Path) -> None:
        table = pa.Table.from_pandas(self.rows, preserve_index=False)
        metadata = dict(table.schema.metadata or {})
        metadata[b"dataset_namespace"] = self.namespace.encode()
        pq.write_table(table.replace_schema_metadata(metadata), path)

    @classmethod
    def load(cls, path: Path) -> ObservationCatalog:
        table = pq.ParquetFile(path).read()
        namespace = (table.schema.metadata or {}).get(b"dataset_namespace")
        if namespace is None:
            raise ValueError("Catalog has no dataset namespace")
        return cls(namespace.decode(), table.to_pandas())


@dataclass(frozen=True)
class SourceWindows:
    values: np.ndarray
    quarters: np.ndarray
    members: pd.DataFrame


@dataclass
class CompactedDataset:
    paths: SourcePaths
    rows: pd.DataFrame
    metadata: PublishedMetadata
    layout: StaticLayout
    weather: PreparedWeather
    weather_rows: torch.Tensor
    excluded_buildings: frozenset[int]
    namespace: str

    def read_statistics(
        self, upgrade: int, members: pd.DataFrame, columns: list[str]
    ) -> pd.DataFrame:
        frames = [
            read(
                self.paths.data
                / "statistics"
                / f"state={state}/upgrade={upgrade}/puma={puma}.parquet",
                columns,
            )
            for state, puma in cast(pd.DataFrame, members[["state", "puma"]])
            .drop_duplicates()
            .itertuples(index=False, name=None)
        ]
        return pd.concat(frames, ignore_index=True).drop_duplicates("bldg_id").set_index("bldg_id")

    def read_windows(
        self, upgrade: int, state: object, puma: object, members: pd.DataFrame, columns: list[str]
    ) -> SourceWindows | None:
        path = self.paths.data / "windows" / f"state={state}/upgrade={upgrade}/puma={puma}.parquet"
        frame = read(path, ["bldg_id", "window_id", "timestep", "final_timestep", *columns])
        frame = frame.loc[frame.bldg_id.isin(members.bldg_id)].sort_values(
            ["bldg_id", "window_id", "timestep"]
        )
        if frame.empty:
            return None
        # Overlap is allowed storage redundancy, never a new physical identity.
        # Reject conflicting realizations; exact duplicates carry identical data.
        overlapping = frame.duplicated(["bldg_id", "timestep"], keep=False)
        if overlapping.any():
            unique = frame.loc[overlapping].drop_duplicates(["bldg_id", "timestep", *columns])
            if unique.duplicated(["bldg_id", "timestep"]).any():
                raise ValueError(f"Conflicting values for overlapping anchors: {path}")
        ids = frame.bldg_id.to_numpy().reshape(-1, 192)
        q = frame.timestep.to_numpy(dtype=np.int32).reshape(-1, 192)
        final = frame.final_timestep.to_numpy(dtype=np.int32).reshape(-1, 192)
        if not ((ids == ids[:, :1]).all() and (q == final[:, :1] - np.arange(191, -1, -1)).all()):
            raise ValueError(f"Malformed windows: {path}")
        ordered = members.set_index("bldg_id").loc[ids[:, 0]]
        q += (4 * (ordered.utc_offset_hours.to_numpy() + 5)).astype(np.int32)[:, None]
        values = frame[columns].to_numpy(dtype=np.float32).reshape(-1, 192, len(columns))
        # Evaluation uses final anchors: identical windows need only one copy.
        keep = ~pd.DataFrame({"building": ids[:, 0], "end": q[:, -1]}).duplicated().to_numpy()
        if keep.all():
            return SourceWindows(values, q, ordered)
        return SourceWindows(values[keep], q[keep], ordered.iloc[keep])

    @staticmethod
    def observation_ids(building_ids: np.ndarray, upgrade: int) -> np.ndarray:
        """Stable IDs for this fixed-weather 33-upgrade publication adapter only."""
        if not 0 <= upgrade <= 32:
            raise ValueError("Unsupported publication upgrade")
        return building_ids.astype(np.int64) * 33 + upgrade

    @classmethod
    def open(
        cls, paths: SourcePaths, *, device: str = "cuda", max_pumas: int = 0, seed: int = 20261101
    ) -> CompactedDataset:
        config = json.loads((paths.data / "config.json").read_text())
        if config["window_steps"] != 192 or config["windows"] != 4:
            raise ValueError("This adapter expects four 192-step AMY2018 compacted windows")
        selected = read(paths.data / "metadata/upgrade=0.parquet")
        if max_pumas:
            pumas = (
                selected[["state", "puma"]].drop_duplicates().sample(n=max_pumas, random_state=seed)
            )
            selected = selected.merge(pumas, on=["state", "puma"])
        geography = read(paths.geography, ["bldg_id", "in.county"])
        links = read(paths.weather_crosswalk)
        rows = (
            selected.merge(geography, on="bldg_id", validate="one_to_one")
            .merge(
                links[["county", "amy_weather_group_id"]],
                left_on="in.county",
                right_on="county",
                validate="many_to_one",
            )
            .rename(columns={"amy_weather_group_id": "weather_id"})
            .merge(county_clocks(paths.options), on="in.county", validate="many_to_one")
            .sort_values("bldg_id")
            .reset_index(drop=True)
        )
        if (
            len(rows) != len(selected)
            or rows[["weather_id", "utc_offset_hours", "dst_enabled"]].isna().to_numpy().any()
        ):
            raise ValueError("Incomplete weather/clock mapping")
        rows["building_id"] = rows.bldg_id
        rows["weather_content_id"] = rows.weather_id  # publication uses content identities
        rows["weather_site_id"] = (
            rows.weather_id
        )  # AMY content group is the legacy geographic grouping
        rows["dst_start_day"] = np.where(rows.dst_enabled, 70, 0)
        rows["dst_end_day"] = np.where(rows.dst_enabled, 308, 0)
        rows["state_row"] = np.arange(len(rows))
        catalog = json.loads((paths.weather / "manifest.json").read_text())
        sources = {s["weather_content_id"]: s for s in catalog["sources"]}
        identities = sorted(rows.weather_id.unique())
        values = torch.empty((len(identities), 8760, len(CHANNELS)), device=device)
        for i, identity in enumerate(identities):
            frame = read(paths.weather / sources[identity]["parquet"], ["date_time", *CHANNELS])
            if (
                not pd.DatetimeIndex(frame.date_time)
                .as_unit("ns")
                .equals(pd.date_range("2018-01-01 01:00", periods=8760, freq="h"))
            ):
                raise ValueError(f"Unexpected weather clock: {identity}")
            values[i].copy_(torch.from_numpy(frame[list(CHANNELS)].to_numpy(dtype=np.float32)))
        metadata = PublishedMetadata.from_cache(paths.metadata_cache)
        excluded = set()
        for start in range(0, len(rows), 8192):
            ids = rows.bldg_id.to_numpy()[start : start + 8192]
            eligible = exclude_ev_pv(metadata.resolve(0, ids)).rows.bldg_id
            excluded.update(int(x) for x in set(ids) - set(eligible))
        return cls(
            paths,
            rows,
            metadata,
            StaticLayout.build(paths.options, source_columns=metadata.canonical_columns),
            PreparedWeather.from_hourly(values),
            torch.tensor(
                rows.weather_id.map({key: i for i, key in enumerate(identities)}).to_numpy(),
                device=device,
            ),
            frozenset(excluded),
            str(config.get("release", "2025.1-AMY2018"))
            + ":"
            + hashlib.sha256((paths.data / "config.json").read_bytes()).hexdigest()[:16],
        )
