"""Concrete current/future readers feeding one resident window representation.

Readers own provenance and clock interpretation. They never choose replacement
cases, split buildings, or sample a training distribution.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ..dataset import CHANNELS, SourcePaths, county_clocks, read
from ..ml.prediction import TargetSpec
from ..training.selection import GROUPS, SelectionLeaf, stable_seed
from .encoding import CompiledStatic, StaticLayout
from .expansion import ACTIVITY_NAMES
from .future_catalog import FutureCatalog
from .inventory import BuildingInventory
from .preparation import ConstructionClimate, PreparedObservations
from .publication import PublishedMetadata, exclude_ev_pv
from .weather import weather_at_quarters

WEATHER_COLUMNS = (
    "weather.drybulb_c",
    "weather.relative_humidity_pct",
    "weather.wind_speed_m_s",
    "weather.ghi_w_m2",
    "weather.dni_w_m2",
    "weather.dhi_w_m2",
)
FAMILIES = {u: family for family, choices in GROUPS.items() for u in choices} | {0: "baseline"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class FileBindings:
    """Bind consumed local files once; immutable receipts can supply expected hashes."""

    hashes: dict[str, str] = field(default_factory=dict)
    checked: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    def verify(self, path: Path, expected: str | None = None) -> Path:
        key = str(path.resolve())
        if expected is not None and key in self.hashes and self.hashes[key] != expected:
            raise ValueError(f"Conflicting file binding: {key}")
        stat = path.stat()
        signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self.checked.get(key) != signature:
            actual = digest(path)
            promised = expected or self.hashes.get(key)
            if promised is not None and actual != promised:
                raise ValueError(f"Changed bound source: {key}")
            self.hashes[key], self.checked[key] = actual, signature
        return path


@dataclass(frozen=True)
class WindowChunk:
    raw: Tensor  # [window,step,12 + targets], source units
    weather: Tensor  # [window,step,6]
    available: Tensor  # [window,12]
    quarters: Tensor  # [window,step], local standard
    observation_rows: Tensor
    window_ids: Tensor
    omissions: dict[str, int]


@dataclass
class ResStockSources:
    """Shared input resources; national metadata/climate stay outside the hot path."""

    paths: SourcePaths
    future: FutureCatalog
    inventory: BuildingInventory
    rows: pd.DataFrame
    metadata: PublishedMetadata
    layout: StaticLayout
    hourly: Tensor
    climate: ConstructionClimate
    bindings: FileBindings
    current_namespace: str
    allowed: dict[int, np.ndarray]
    _current_upgrade: int = -1
    _current_members: pd.DataFrame | None = None
    _current_groups: dict = field(default_factory=dict)
    source_omissions: list[dict] = field(default_factory=list)

    @classmethod
    def open(
        cls,
        paths: SourcePaths,
        future_root: Path,
        inventory_root: Path,
        *,
        bindings: dict[str, str] | None = None,
        pumas: frozenset[str] | None = None,
        upgrades: tuple[int, ...] | None = None,
    ) -> ResStockSources:
        """Open local source data, optionally limiting geography and upgrades for a bounded run."""
        files = FileBindings(dict(bindings or {}))
        receipt = json.loads(files.verify(inventory_root / "inventory.json").read_text())
        if receipt["status"] != "complete":
            raise ValueError("Incomplete building inventory")
        tables = {}
        for name in ("building-inventory", "approved-exclusions", "construction-weather-aliases"):
            path = inventory_root / f"{name}.parquet"
            files.verify(path, receipt["artifacts"][path.name]["sha256"])
            tables[name] = read(path)
        inventory = BuildingInventory(
            "2025.1-AMY2018",
            tables["building-inventory"],
            tables["approved-exclusions"],
            tables["construction-weather-aliases"],
        )
        future = FutureCatalog.open(future_root, check_file_sizes=False, pumas=pumas)
        if future.config_sha256 != receipt["sources"]["future_config"]["sha256"]:
            raise ValueError("Future publication differs from building inventory")
        buildings = inventory.rows
        if pumas is not None:
            buildings = buildings.loc[buildings.puma.isin(pumas)]
        rows = buildings.merge(
            county_clocks(files.verify(paths.options)).rename(columns={"in.county": "county"}),
            on="county",
            how="left",
            validate="many_to_one",
        )
        if rows.utc_offset_hours.isna().any():
            raise ValueError("Missing construction clock")
        rows["dst_start_day"] = np.where(rows.dst_enabled, 70, 0)
        rows["dst_end_day"] = np.where(rows.dst_enabled, 308, 0)
        identities = sorted(rows.construction_amy_id.unique())
        mapping = {identity: i for i, identity in enumerate(identities)}
        rows["construction_row"] = rows.construction_amy_id.map(mapping)
        manifest = json.loads(files.verify(paths.weather / "manifest.json").read_text())
        refs = {x["weather_content_id"]: x for x in manifest["sources"]}
        hourly = torch.empty((len(identities), 8760, 6))
        for identity, i in mapping.items():
            ref = refs[identity]
            frame = read(
                files.verify(paths.weather / ref["parquet"], ref["parquet_sha256"]),
                ["date_time", *CHANNELS],
            )
            if (
                not pd.DatetimeIndex(frame.date_time)
                .as_unit("ns")
                .equals(pd.date_range("2018-01-01 01:00", periods=8760, freq="h"))
            ):
                raise ValueError(f"Unexpected AMY clock: {identity}")
            hourly[i] = torch.from_numpy(frame[list(CHANNELS)].to_numpy(dtype=np.float32))
        if not torch.isfinite(hourly).all():
            raise ValueError("Nonfinite construction weather")
        metadata = PublishedMetadata.from_cache(paths.metadata_cache)
        allowed = {}
        for upgrade in sorted(FAMILIES if upgrades is None else upgrades):
            frame = read(
                files.verify(metadata.paths[upgrade]),
                ["bldg_id", "completed_status", "applicability"],
            )
            keep = frame.completed_status.eq("Success") & (
                frame.applicability.eq(True) if upgrade else True
            )
            lookup = np.zeros(
                max(int(rows.building_id.max()), int(frame.bldg_id.max())) + 1, dtype=bool
            )
            lookup[frame.loc[keep, "bldg_id"].to_numpy(dtype=np.int64)] = True
            allowed[upgrade] = lookup
        config = files.verify(paths.data / "config.json")
        return cls(
            paths,
            future,
            inventory,
            rows.set_index("building_id", drop=False),
            metadata,
            StaticLayout.build(paths.options, source_columns=metadata.canonical_columns),
            hourly,
            ConstructionClimate.from_hourly(hourly),
            files,
            "2025.1-AMY2018:current:" + digest(config),
            allowed,
        )

    def supported(self, rows: pd.DataFrame) -> np.ndarray:
        result = np.zeros(len(rows), dtype=bool)
        for upgrade, positions in rows.groupby("upgrade", sort=False).indices.items():
            upgrade = int(str(upgrade))
            if upgrade in self.allowed:
                ids = rows.iloc[positions].bldg_id.to_numpy(dtype=np.int64)
                result[positions] = self.allowed[upgrade][ids]
        return result

    def candidates(
        self, puma: str | None, leaf: SelectionLeaf, *, building_ids: np.ndarray | None = None
    ) -> pd.DataFrame:
        """Actual supported cases; source membership never implies a replacement draw."""
        if leaf.source == "future":
            if puma is None:
                raise ValueError("Future candidate reads require a PUMA")
            observations = self.future.read_observations(puma, leaf.leaf_id)
            # Save bindings independently of the future catalog's process-local cache.
            publication = self.future.publications[puma]
            for name in publication._verified:
                self.bindings.hashes[str(publication.path(name).resolve())] = publication.files[
                    name
                ].sha256
            observations = observations.loc[self.supported(observations)].copy()
            observations = observations.rename(
                columns={"utc_offset_hours": "source_utc_offset", "dst_enabled": "source_dst"}
            )
            if building_ids is not None:
                observations = observations.loc[observations.bldg_id.isin(building_ids)].copy()
        else:
            upgrade = int(leaf.upgrade or 0)
            path = self.paths.data / f"metadata/upgrade={upgrade}.parquet"
            if self._current_upgrade != upgrade:
                config = json.loads((self.paths.data / "config.json").read_text())
                self._current_members = read(
                    self.bindings.verify(path, config["metadata"][str(upgrade)]["sha256"])
                )
                self._current_upgrade = upgrade
                self._current_groups = self._current_members.groupby("puma").indices
            assert self._current_members is not None
            frame = self._current_members
            selected_frame = (
                frame if puma is None else frame.iloc[self._current_groups.get(puma, [])]
            )
            observations = pd.DataFrame(selected_frame[["bldg_id"]]).copy()
            if building_ids is not None:
                observations = observations.loc[observations.bldg_id.isin(building_ids)].copy()
            observations["upgrade"] = upgrade
            observations = observations.loc[self.supported(observations)].copy()
            missing_baseline = self.rows.index.get_indexer(observations.bldg_id) < 0
            for bid in observations.loc[missing_baseline, "bldg_id"]:
                self.source_omissions.append(
                    {
                        "source": "current",
                        "puma": puma,
                        "upgrade": upgrade,
                        "building_id": int(bid),
                        "reason": "absent_common_baseline_metadata_and_geography",
                    }
                )
            observations = observations.loc[~missing_baseline].copy()
            observations["observation_id"] = (
                observations.bldg_id.astype(str) + f":upgrade={upgrade}"
            )
            observations["observation_uid"] = (
                self.current_namespace + ":" + observations.observation_id
            )
            observations["source_namespace"] = self.current_namespace
        observations = observations.drop(
            columns=[
                name for name in self.rows.columns if name in observations and name != "bldg_id"
            ],
            errors="ignore",
        )
        observations = pd.concat(
            [
                observations.reset_index(drop=True),
                self.rows.reindex(observations.bldg_id).reset_index(drop=True),
            ],
            axis=1,
        )
        if observations.eligible.isna().any():
            raise ValueError("Source case outside common building inventory")
        observations = observations.loc[
            observations.eligible & ~observations.upgrade.between(19, 23)
        ].copy()
        observations["source"] = leaf.source
        observations["leaf_id"] = leaf.leaf_id
        observations["period"] = leaf.period or "current"
        observations["track"] = leaf.track if leaf.track is not None else -1
        observations["state_kind"] = leaf.state_kind
        observations["family"] = observations.upgrade.map(FAMILIES)
        if leaf.source == "future":
            if not (
                observations.utc_offset_hours.eq(observations.source_utc_offset).all()
                and observations.dst_enabled.eq(observations.source_dst).all()
            ):
                raise ValueError("Future and construction clock conflict")
        else:
            observations["operating_weather_id"] = observations.construction_amy_id
            observations["weather_id"] = observations.construction_amy_id
            observations["physical_state_id"] = (
                observations.building_key + ":upgrade=" + observations.upgrade.astype(str)
            )
            observations["activity_realization_id"] = (
                observations.physical_state_id + ":" + self.current_namespace
            )
        return observations.reset_index(drop=True)

    def statistics(self, observations: pd.DataFrame) -> pd.DataFrame:
        columns = [f"{name}.{suffix}" for name in ACTIVITY_NAMES for suffix in ("mean", "status")]
        requests = observations.assign(
            stat_group=np.where(observations.source.eq("current"), observations.upgrade, -1)
        )

        def read_group(item: tuple) -> pd.DataFrame:
            key, group = item
            source, state, puma, upgrade = cast(tuple, key)
            if source == "current":
                path = (
                    self.paths.data
                    / f"statistics/state={state}/upgrade={upgrade}/puma={puma}.parquet"
                )
                table = read(self.bindings.verify(path), ["bldg_id", *columns]).assign(
                    upgrade=upgrade
                )
            else:
                publication = self.future.publications[str(puma)]
                path = publication.verify("statistics.parquet", content=False)
                table = read(
                    self.bindings.verify(path, publication.files["statistics.parquet"].sha256),
                    ["bldg_id", "upgrade", *columns],
                )
            joined = group[["bldg_id", "upgrade", "observation_row"]].merge(
                table, on=["bldg_id", "upgrade"], how="left", validate="many_to_one", indicator=True
            )
            if not joined._merge.eq("both").all():
                raise ValueError("Recorded observation lacks annual activity statistics")
            return joined.drop(columns="_merge")

        groups = requests.groupby(["source", "state", "puma", "stat_group"], sort=True)
        # Results retain selected small annual-statistic rows, never full windows.
        # map preserves the deterministic group order while overlapping small I/O.
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="statistics-reader") as workers:
            frames = list(workers.map(read_group, groups))
        return pd.concat(frames, ignore_index=True).set_index("observation_row")

    def compile(self, observations: pd.DataFrame, device: str) -> CompiledStatic:
        """Resolve/compile by upgrade in bounded chunks, avoiding per-PUMA metadata rereads."""
        statistics = self.statistics(observations)
        compiled = None
        for upgrade, group in observations.groupby("upgrade", sort=True):
            for start in range(0, len(group), 4096):
                chunk = group.iloc[start : start + 4096]
                resolved = exclude_ev_pv(
                    self.metadata.resolve(int(str(upgrade)), chunk.bldg_id.to_numpy())
                )
                if len(resolved.rows) != len(chunk):
                    raise ValueError(
                        f"Planned state failed full resolution: {upgrade}: {resolved.omitted}"
                    )
                canonical = resolved.rows.assign(
                    state=chunk.state.to_numpy(),
                    dst_start_day=chunk.dst_start_day.to_numpy(),
                    dst_end_day=chunk.dst_end_day.to_numpy(),
                )
                stats = statistics.loc[chunk.observation_row].reset_index(drop=True)
                refs = PreparedObservations(
                    torch.arange(len(chunk)),
                    torch.arange(len(chunk)),
                    torch.tensor(chunk.construction_row.to_numpy()),
                )
                sample = refs.compile(canonical, stats, self.climate, self.layout)
                if compiled is None:
                    compiled = CompiledStatic.allocate_like(sample, len(observations), device)
                compiled = compiled.write(
                    torch.tensor(chunk.observation_row.to_numpy(), device=device), sample
                )
        if compiled is None:
            raise ValueError("No supported observations to compile")
        return compiled

    def windows(
        self, observations: pd.DataFrame, targets: TargetSpec, *, steps: int, seed: int, fixed: bool
    ) -> WindowChunk:
        """Load one selected partition; trim/shift exactly once, retaining source window IDs."""
        first = observations.iloc[0]
        source, puma, state = first.source, first.puma, first.state
        if observations.leaf_id.nunique() != 1 or observations.puma.nunique() != 1:
            raise ValueError("Window reads require one partition")
        activity_columns = [f"out.schedules.{name}" for name in (*ACTIVITY_NAMES, "occupants")]
        raw_columns = [*activity_columns, *(x.source_column for x in targets.outputs)]
        if source == "current":
            path = (
                self.paths.data
                / f"windows/state={state}/upgrade={first.upgrade}/puma={puma}.parquet"
            )
            frame = read(self.bindings.verify(path))
            key = "bldg_id"
        else:
            publication = self.future.publications[puma]
            name = self.future.partitions[puma, first.leaf_id].windows
            path = publication.verify(name, content=False)
            frame = read(self.bindings.verify(path, publication.files[name].sha256))
            key = "observation_key"
        frame = frame.loc[frame[key].isin(observations[key])].sort_values(
            [key, "window_id", "timestep"]
        )
        if frame.empty:
            raise ValueError(f"Recorded cases lack windows: {path}")
        if set(frame[key]) != set(observations[key]) or not (
            frame.groupby(key).window_id.nunique().eq(4).all()
        ):
            raise ValueError(f"Recorded observation lacks its four promised windows: {path}")
        if not frame.groupby([key, "window_id"]).size().eq(192).all():
            raise ValueError(f"Malformed window length: {path}")
        lookup = observations.set_index(key)
        members = lookup.loc[frame.iloc[::192][key]].reset_index()
        if not (
            frame.bldg_id.to_numpy().reshape(-1, 192) == members.bldg_id.to_numpy()[:, None]
        ).all():
            raise ValueError(f"Window observation/building mismatch: {path}")
        if (
            "upgrade" in frame
            and not (
                frame.upgrade.to_numpy().reshape(-1, 192) == members.upgrade.to_numpy()[:, None]
            ).all()
        ):
            raise ValueError(f"Window observation/upgrade mismatch: {path}")
        q = frame.timestep.to_numpy(dtype=np.int64).reshape(-1, 192)
        ends = frame.final_timestep.to_numpy(dtype=np.int64).reshape(-1, 192)
        if (
            not np.array_equal(q, ends[:, :1] - np.arange(191, -1, -1))
            or not (ends == ends[:, :1]).all()
        ):
            raise ValueError(f"Noncontiguous window: {path}")
        columns = [*raw_columns, *(WEATHER_COLUMNS if source == "future" else ())]
        overlap = frame.duplicated([key, "timestep"], keep=False)
        if (
            frame.loc[overlap]
            .drop_duplicates([key, "timestep", *columns])
            .duplicated([key, "timestep"])
            .any()
        ):
            raise ValueError(f"Conflicting overlapping source anchors: {path}")
        raw = frame[raw_columns].to_numpy(dtype=np.float32).reshape(-1, 192, len(raw_columns))
        window_ids = frame.iloc[::192].window_id.to_numpy(dtype=np.int64)
        if source == "current":
            q = q + (4 * (members.utc_offset_hours.to_numpy() + 5)).astype(np.int64)[:, None]
        rng = np.random.default_rng(stable_seed(seed, "crops", str(puma), str(first.leaf_id)))
        starts = (
            np.full(len(q), 192 - steps) if fixed else rng.integers(0, 193 - steps, size=len(q))
        )
        positions = starts[:, None] + np.arange(steps)
        take = np.arange(len(q))[:, None]
        raw, q = raw[take, positions], q[take, positions]
        outside = (q[:, 0] < (3 if source == "current" else 0)) | (q[:, -1] >= 35040)
        dst = np.zeros(len(q), dtype=bool)
        if source == "current":
            day = q // 96 + 1
            dst = members.dst_enabled.to_numpy() & ((day == 70) | (day == 308)).any(1)
        keep = ~(outside | dst)
        if source == "future":
            forcing = torch.from_numpy(
                frame[list(WEATHER_COLUMNS)]
                .to_numpy(dtype=np.float32)
                .reshape(-1, 192, 6)[take, positions]
                .copy()
            )
        else:
            forcing = weather_at_quarters(
                self.hourly, torch.tensor(members.construction_row.to_numpy()), torch.from_numpy(q)
            )
        available = np.isfinite(raw[..., :12]).all(1) & (raw[..., :12] >= 0).all(1)
        available[:, 11] &= (raw[..., 11] <= 1).all(1)
        # Keep missingness flags; zeros here are only storage placeholders.
        raw[..., :12] = np.where(available[:, None], raw[..., :12], 0)
        return WindowChunk(
            torch.from_numpy(raw[keep].copy()),
            forcing[torch.from_numpy(keep)],
            torch.from_numpy(available[keep]),
            torch.from_numpy(q[keep].copy()),
            torch.tensor(members.observation_row.to_numpy()[keep]),
            torch.from_numpy(window_ids[keep]),
            dict(Counter(clock_boundary=int(outside.sum()), dst_transition=int(dst.sum()))),
        )
