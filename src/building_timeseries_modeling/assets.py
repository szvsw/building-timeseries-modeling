"""Local artifacts and optional downloads from a versioned paper release."""

import gzip
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


def cache_directory() -> Path:
    """Base directory for model assets and verified research datasets."""
    return Path(os.environ.get("BTM_CACHE", Path.home() / ".cache" / "building-timeseries"))


def schedule_directory() -> Path:
    """Pinned HPXML schedule inputs, verified by ScheduleResources.load."""
    return Path(__file__).parent / "resstock" / "schedules" / "release"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_asset(source: str | Path) -> Path:
    """Resolve an explicit path or a paper:<name> from the published collection.

    Compressed samplers are decompressed once into a writable per-user cache.
    A path never triggers network access. Only named artifacts use the release URL.
    """
    name = source[6:] if isinstance(source, str) and source.startswith("paper:") else None
    path = Path(source)
    if name is None and path.suffix != ".gz":
        return path

    if name is not None:
        manifest = json.loads(Path(__file__).with_name("paper_models.json").read_bytes())
        if name not in manifest:
            raise ValueError(f"Unknown paper artifact {name!r}. Choose one of {sorted(manifest)}")
        expected = manifest[name]
        compressed = name == "resstock"
        key = expected
    else:
        compressed = True
        key = _digest(path)
        expected = None

    cache = cache_directory()
    cache.mkdir(exist_ok=True, parents=True)
    output = cache / f"{key}.pt"
    if output.is_file() and (not expected or _digest(output) == expected):
        return output

    remote = None
    if name is not None:
        base = os.environ.get("BTM_ARTIFACT_URL")
        if not base:
            raise ValueError(
                "Set BTM_ARTIFACT_URL to the paper release directory URL or pass a local path"
            )
        filename = name + (".pt.gz" if compressed else ".pt")
        remote = f"{base.rstrip('/')}/{filename}"
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        staged = Path(temp) / "artifact.pt"
        with (
            urlopen(remote, timeout=60) if remote else path.open("rb") as raw,
            staged.open("wb") as dest,
        ):
            if compressed:
                with gzip.GzipFile(fileobj=raw) as data:
                    shutil.copyfileobj(data, dest)
            else:
                shutil.copyfileobj(raw, dest)
        if expected and _digest(staged) != expected:
            raise ValueError(f"Checksum mismatch for {source}")
        staged.replace(output)
    return output
