"""Select and verify files from the compact training and full-year reference releases."""

import json
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from urllib.parse import urlsplit

from ._downloads import Cache, location
from .assets import cache_directory
from .training.schedule import TrainingSchedule

# Registered manifests may require authenticated S3 access.
RELEASES = {
    "hourly-models-v1": (
        "s3://building-timeseries-modeling/releases/hourly-models-v1/manifest.json",
        "63c009dd8608302ba8f242866696f73fb7404453fe0deca1d3ad1e7b813c3c6d",
    ),
    "energy-ai-v1": (
        "s3://building-timeseries-modeling/releases/energy-ai-v1/manifest.json",
        "5493aba7a0abf5e7dd8354f6ebaaf31d41508eb6354e81d0a087c6e64f8a2249",
    ),
}
_PERIODS = {"current", "mid", "late"}
_STATES = {"baseline", "upgraded"}
_METADATA = {
    "cases.parquet",
    "states.parquet",
    "weather.parquet",
    "coverage.csv",
    "README.md",
    "thermal.parquet",
    "quality.parquet",
}


@dataclass(frozen=True, slots=True)
class ReleaseFile:
    """A logical file, its immutable source key and optional hourly partition."""

    path: str
    size: int
    sha256: str
    source: str
    partition: tuple[str, str, str] | None = None


@dataclass(frozen=True)
class Selection:
    """Files selected from a pinned release. Accessing size does no further I/O."""

    files: tuple[ReleaseFile, ...]
    _base: str | Path
    _cache: Cache
    _complete: bool

    @property
    def size(self) -> int:
        """Total logical bytes, before reuse of files already cached."""
        return sum(f.size for f in self.files)

    def fetch(self, *, workers: int = 8) -> Path:
        """Verify selected files and return their local data root. Treat files as read-only."""
        if workers < 1:
            raise ValueError("workers must be positive")

        def get(entries: list[ReleaseFile]) -> None:
            for file in entries:
                source = location(self._base, file.source)
                self._cache.materialize(source, file.path, file.sha256, file.size)

        # Bound queued downloads even for the 328,671-file training release.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for group in batched(self.files, 1024, strict=False):
                # Different logical paths sometimes refer to identical bytes.
                # Give each digest one writer, even on the first cold download.
                by_digest: dict[str, list[ReleaseFile]] = {}
                for file in group:
                    by_digest.setdefault(file.sha256, []).append(file)
                for _ in pool.map(get, by_digest.values()):
                    pass
        if self._complete:
            self._cache.complete()
        return self._cache.root


def _choices(values: Sequence[str], allowed: set[str]) -> set[str]:
    if not values or tuple(values) == ("all",):
        return allowed
    if isinstance(values, str) or not set(values) <= allowed:
        raise ValueError(f"Choose from {sorted(allowed)} or use 'all' alone")
    return set(values)


@dataclass(frozen=True)
class _TrainingIndex:
    """Shared inputs and the fitting geography, independent of any particular fit."""

    puma_states: dict[str, str]
    common_paths: tuple[str, ...]

    def paths(self, schedule: TrainingSchedule) -> list[str]:
        # Share the actual PUMA draws with MixedPresentation. Changing model size,
        # context length or training device never changes the data selection.
        from .training.selection import SelectionPolicy, plan_assignments

        policy = SelectionPolicy()
        needed = set(self.common_paths)
        for rotation in range(schedule.rotations):
            rows = plan_assignments(
                self.puma_states, policy, seed=schedule.seed, residency=rotation
            ).rows
            for puma, leaf in zip(rows.puma, rows.leaf_id, strict=True):
                if leaf.startswith("current/"):
                    upgrade = leaf.removeprefix("current/")
                    state = self.puma_states[puma]
                    needed.add(f"current/metadata/{upgrade}.parquet")
                    for kind in ("windows", "statistics"):
                        needed.add(f"current/{kind}/state={state}/{upgrade}/puma={puma}.parquet")
                else:
                    base = f"future/puma={puma}/"
                    branch = leaf.removeprefix("future/")
                    needed.update(base + n for n in ("states.parquet", "statistics.parquet"))
                    needed.add(f"{base}{branch}/index.parquet")
                    needed.add(f"{base}{branch}/windows.parquet")
        return sorted(needed)


@dataclass(frozen=True)
class Release:
    """A pinned manifest. Select a subset explicitly before transferring data."""

    sha256: str
    files: tuple[ReleaseFile, ...]
    _base: str | Path
    _cache: Cache
    _hourly: bool
    _smoke_paths: tuple[str, ...] = ()
    _training_index: _TrainingIndex | None = None

    def training(
        self,
        *,
        schedule: TrainingSchedule | None = None,
        smoke: bool = False,
        dry_run: bool = False,
    ) -> Selection:
        """Plan a fit's inputs without opening partitions. Defaults to the paper schedule.

        Pass the same schedule to train(). Use select(all_files=True) for the
        complete release, including partitions unused by this schedule.
        """
        if not self._smoke_paths:
            raise ValueError("Expected a revised training release with a smoke selection")
        if sum((smoke, dry_run, schedule is not None)) > 1:
            raise ValueError("Choose one of smoke, dry_run or a schedule")
        if dry_run:
            return self.select(paths=["controls/transforms.pt"])
        if smoke:
            return self.select(paths=self._smoke_paths)
        if self._training_index is None:
            if schedule is not None:
                raise ValueError("This fixed selection has no training index for custom schedules")
            return self.select(all_files=True)
        return self.select(paths=self._training_index.paths(schedule or TrainingSchedule()))

    def select(
        self,
        *,
        paths: Sequence[str] = (),
        location: str | None = None,
        periods: Sequence[str] = (),
        states: Sequence[str] = (),
        metadata_only: bool = False,
        all_files: bool = False,
    ) -> Selection:
        """Select exact paths, metadata, a historical location with metadata, or all files.

        Use location="all" to filter across locations. Periods and states default to all.
        """
        if sum((bool(paths), location is not None, metadata_only, all_files)) != 1:
            raise ValueError("Choose one of paths, location, metadata_only or all_files")
        if (periods or states) and location is None:
            raise ValueError("Period and state filters require a location")
        if all_files:
            files = self.files
        elif paths:
            if isinstance(paths, str):
                raise ValueError("Pass a sequence of file paths")
            wanted = set(paths)
            files = tuple(f for f in self.files if f.path in wanted)
            if len(files) != len(wanted):
                raise ValueError(
                    f"Unknown release paths: {sorted(wanted - {f.path for f in files})}"
                )
        else:
            if not self._hourly:
                raise ValueError("Only full-year references support location or metadata selection")
            periods_used = _choices(periods, _PERIODS)
            states_used = _choices(states, _STATES)
            metadata = tuple(f for f in self.files if f.partition is None)
            targets = tuple(
                f
                for f in self.files
                if f.partition is not None
                and location in ("all", f.partition[0])
                and f.partition[1] in periods_used
                and f.partition[2] in states_used
            )
            if not metadata_only and not targets:
                raise ValueError(f"No hourly partitions match the request at {location!r}")
            files = metadata + targets
        return Selection(files, self._base, self._cache, all_files)


def _digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest in lowercase hexadecimal")
    return value


def _path(name: str) -> str:
    # Use the same portable path rules on workstations and in Linux containers.
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9._=+,-]+(?:/[A-Za-z0-9._=+,-]+)*", name
    ):
        raise ValueError(f"Unsafe release path: {name!r}")
    for part in name.split("/"):
        if part.endswith(".") or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", part):
            raise ValueError(f"Unsafe release path: {name!r}")
    return name


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key in manifest")
    return result


def _parse(
    data: bytes,
) -> tuple[tuple[ReleaseFile, ...], bool, bool, tuple[str, ...], _TrainingIndex | None]:
    manifest = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(manifest, dict) or not manifest.get("files"):
        raise ValueError("Expected a nonempty release manifest")
    items = manifest["files"]
    version = manifest.get("schema_version")
    schema = manifest.get("schema")
    hourly = schema in ("hourly-reference-v1", "hourly-reference-v2")
    shared = schema == "hourly-reference-v2" or version == 2
    files: list[ReleaseFile] = []
    if hourly and isinstance(items, dict) and version is None:
        for name, record in items.items():
            name = _path(name)
            part = None
            if name.startswith("hourly/"):
                loc = record["construction_amy_id"]
                period = record["period"]
                state = record["state_kind"]
                if (
                    not isinstance(loc, str)
                    or "/" in loc
                    or period not in _PERIODS
                    or state not in _STATES
                    or name != f"hourly/{loc}/{period}/{state}.parquet"
                ):
                    raise ValueError(f"Inconsistent hourly partition: {name}")
                part = (loc, period, state)
            elif name not in _METADATA:
                raise ValueError(f"Expected a portable reference manifest, unexpected file: {name}")
            if not shared and "source" in record:
                raise ValueError("Explicit source keys require hourly-reference-v2")
            source = _path(record["source"]) if shared else name
            files.append(
                ReleaseFile(name, record["bytes"], _digest(record["sha256"]), source, part)
            )
        if "cases.parquet" not in items or not any(f.partition for f in files):
            raise ValueError("Expected the case index and hourly partitions")
    elif (
        type(version) is int
        and version in (1, 2)
        and isinstance(items, list)
        and "schema" not in manifest
    ):
        for record in items:
            name = _path(record["path"])
            if version == 1 and "source" in record:
                raise ValueError("Explicit source keys require training schema version 2")
            source = _path(record["source"]) if version == 2 else name
            files.append(ReleaseFile(name, record["size"], _digest(record["sha256"]), source))
    else:
        raise ValueError("Unsupported release schema")
    seen = {"manifest.json"}
    sizes: dict[str, int] = {}
    sources: dict[str, str] = {}
    for file in files:
        if type(file.size) is not int or file.size < 0:
            raise ValueError(f"Invalid file size: {file.path}")
        if sizes.setdefault(file.sha256, file.size) != file.size:
            raise ValueError(f"Conflicting sizes for the same digest: {file.path}")
        if shared and sources.setdefault(file.source, file.sha256) != file.sha256:
            raise ValueError(f"Conflicting digests for the same object: {file.source}")
        key = file.path.lower()
        if key in seen:
            raise ValueError(f"Duplicate or reserved path: {file.path}")
        seen.add(key)
    for key in seen:
        while "/" in key:
            key = key.rsplit("/", 1)[0]
            if key in seen:
                raise ValueError(f"Conflicting file and directory paths: {key}")
    smoke = manifest.get("smoke_paths", [])
    if not isinstance(smoke, list) or any(not isinstance(p, str) for p in smoke):
        raise ValueError("Expected a list of smoke paths")
    if smoke and (
        version != 2
        or len(set(smoke)) != len(smoke)
        or not set(smoke) <= {file.path for file in files}
        or "controls/transforms.pt" not in smoke
        or any(file.path.startswith("panels/test/") for file in files)
    ):
        raise ValueError("Inconsistent revised training selection")
    index = None
    if "training" in manifest:
        training = manifest["training"]
        if not smoke or not isinstance(training, dict):
            raise ValueError("Expected a revised training manifest")
        states = training["puma_states"]
        common = training["common_paths"]
        if (
            not isinstance(states, dict)
            or not states
            or not all(
                re.fullmatch(r"[A-Za-z0-9]+", k)
                and isinstance(v, str)
                and re.fullmatch("[A-Z]{2}", v)
                for k, v in states.items()
            )
            or not isinstance(common, list)
            or not all(isinstance(p, str) for p in common)
            or "controls/transforms.pt" not in common
            or not set(common) <= {file.path for file in files}
        ):
            raise ValueError("Inconsistent training geography or common paths")
        index = _TrainingIndex(states, tuple(common))
    return tuple(files), hourly, shared, tuple(smoke), index


def open_release(
    source: str | Path,
    *,
    sha256: str | None = None,
    cache: Path | None = None,
    offline: bool = False,
) -> Release:
    """Open a known release or a pinned local, HTTPS or S3 manifest.

    An explicit cache replaces BTM_CACHE. Offline mode reads only verified cached
    objects. Version 2 keys are relative to the directory containing the version
    folders. All other file keys are relative to the manifest.
    """
    if isinstance(source, str) and source in RELEASES:
        source, expected = RELEASES[source]
        if sha256 is not None and sha256 != expected:
            raise ValueError("Manifest digest differs from the registered release")
        sha256 = expected
    if sha256 is None:
        raise ValueError("Use a known release or supply a trusted manifest SHA-256")
    store = Cache((cache or cache_directory()) / "datasets", _digest(sha256), offline)
    if isinstance(source, str) and "://" in source:
        uri = urlsplit(source)
        if (
            not source.startswith(("https://", "s3://"))
            or not uri.hostname
            or uri.username is not None
            or uri.query
            or uri.fragment
            or not uri.path.endswith("/manifest.json")
        ):
            raise ValueError("Expected an HTTPS or S3 URI ending in /manifest.json")
        base = source.rsplit("/", 1)[0]
    else:
        source = Path(source).absolute()
        base = source.parent
    try:
        files, hourly, shared, smoke, index = _parse(store.read_manifest(source))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid release entry: {exc}") from exc
    if shared:
        if isinstance(base, str):
            if not urlsplit(base).path.strip("/"):
                raise ValueError("Schema v2 needs a version directory")
            base = base.rsplit("/", 1)[0]
        else:
            base = base.parent
    return Release(sha256, files, base, store, hourly, smoke, index)
