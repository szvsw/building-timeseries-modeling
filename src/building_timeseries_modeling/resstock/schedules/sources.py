"""Explicit acquisition of immutable public schedule resources; no import-time I/O."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE_ROOT = "resources/hpxml-measures/BuildResidentialScheduleFile/resources"
DEFAULTS = "resources/hpxml-measures/HPXMLtoOpenStudio/resources/data/default_schedules.csv"
COMMIT = "dfb702d505b9826ce4f0061073464c42ce9bbc5a"


def source_manifest() -> dict:
    return json.loads(Path(__file__).with_name("source_manifest.json").read_text())


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def resource_path(directory: Path, source: str) -> Path:
    """Accept both the upstream layout and the shorter packaged Windows-safe layout."""
    if (directory / "default_schedules.csv").is_file():
        path = Path(source)
        if path.is_relative_to(SOURCE_ROOT):
            return directory / path.relative_to(SOURCE_ROOT)
        return directory / path.name
    return directory / source


def verify_sources(directory: Path) -> None:
    """Check every required file against Git blob identities in the bundled manifest."""
    for entry in source_manifest()["files"]:
        path = resource_path(Path(directory), entry["path"])
        if not path.is_file() or _blob(path.read_bytes()) != entry["git_blob"]:
            raise ValueError(f"Missing or changed schedule source: {path}")


def acquire_sources(directory: Path, *, workers: int = 8) -> Path:
    """Download pinned public sources to a caller-chosen cache; reject changed files."""
    directory = Path(directory)
    if workers <= 0:
        raise ValueError("workers must be positive")

    def fetch(entry: dict) -> None:
        path = directory / entry["path"]
        if path.exists():
            if _blob(path.read_bytes()) != entry["git_blob"]:
                raise ValueError(f"Changed cached source (use a fresh cache): {path}")
            return
        url = f"https://raw.githubusercontent.com/NatLabRockies/resstock/{COMMIT}/{entry['path']}"
        request = Request(url, headers={"User-Agent": "building-timeseries-modeling"})
        with urlopen(request, timeout=120) as response:
            data = response.read()
        if _blob(data) != entry["git_blob"]:
            raise ValueError(f"Downloaded Git blob mismatch: {entry['path']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, source_manifest()["files"]))
    verify_sources(directory)
    return directory
