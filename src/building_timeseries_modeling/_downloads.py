"""Verified local cache shared by the two research release formats."""

import hashlib
import shutil
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import cache
from http.client import IncompleteRead
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO
from urllib.parse import quote, urlsplit
from urllib.request import urlopen


@cache
def _s3():
    try:
        sdk = import_module("boto3")
    except ImportError as exc:
        raise ImportError("Install building-timeseries-modeling[s3] for S3 reads") from exc
    return sdk.Session().client("s3", region_name="us-east-1")


@contextmanager
def _stream(source: str | Path) -> Iterator[BinaryIO]:
    if isinstance(source, Path):
        with source.open("rb") as local:
            yield local
    elif source.startswith("https://"):
        with urlopen(source, timeout=60) as response:
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected an HTTPS download")
            yield response
    else:
        uri = urlsplit(source)
        try:
            body = _s3().get_object(Bucket=uri.netloc, Key=uri.path[1:])["Body"]
            with closing(body):
                yield body
        except (ImportError, ValueError, OSError):
            raise
        except Exception as exc:
            errors = import_module("botocore.exceptions")
            if isinstance(
                exc,
                (
                    errors.ResponseStreamingError,
                    errors.IncompleteReadError,
                    errors.ReadTimeoutError,
                    errors.ConnectionClosedError,
                ),
            ):
                raise ConnectionError(f"Interrupted transfer: {source}") from exc
            raise OSError(f"Could not read {source}: {exc}") from exc


def location(base: str | Path, key: str) -> str | Path:
    if isinstance(base, Path):
        return base / key
    return base + "/" + (quote(key, safe="/=") if base.startswith("https://") else key)


def _verified(path: Path, digest: str, size: int | None) -> bool:
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def _download(source: str | Path, dest: Path, digest: str, size: int | None) -> None:
    """Retry interrupted response bodies. Leave permanent and integrity errors visible."""
    for attempt in range(3):
        try:
            _transfer(source, dest, digest, size)
            return
        except (ConnectionError, IncompleteRead, TimeoutError):
            if isinstance(source, Path) or attempt == 2:
                raise
            time.sleep(attempt + 1)


def _transfer(source: str | Path, dest: Path, digest: str, size: int | None) -> None:
    """Stream to the destination volume. Failed transfers leave no visible result."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as tmp:
        checksum = hashlib.sha256()
        with _stream(source) as stream:
            while block := stream.read(1024 * 1024):
                if size is not None and tmp.tell() + len(block) > size:
                    raise ValueError(f"File larger than expected: {source}")
                tmp.write(block)
                checksum.update(block)
        if size is not None and tmp.tell() != size:
            raise ValueError(f"Wrong byte count for {source}")
        if checksum.hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {source}")
        tmp.close()
        Path(tmp.name).replace(dest)


def _install(blob: Path, dest: Path) -> None:
    """Share immutable bytes across releases. Copy only on filesystems without links."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # A new hard link is atomic. Only replacements and copies need scratch space.
    try:
        dest.hardlink_to(blob)
        return
    except OSError:
        pass
    with TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "file"
        try:
            tmp.hardlink_to(blob)
        except OSError:
            shutil.copyfile(blob, tmp)
        tmp.replace(dest)


class Cache:
    def __init__(self, directory: Path, digest: str, offline: bool):
        self.directory = directory.parent.resolve() / directory.name
        self.root = self.directory / digest
        self.manifest = self.directory / "manifests" / f"{digest}.json"
        self.digest = digest
        self.offline = offline

    def _check(self, path: Path) -> None:
        # The selected cache base may be a mount. Inside it, check each component
        # directly, including dangling links. Concurrent fetches create parents
        # while the destination is still missing on Windows.
        current = self.directory.parent
        for part in path.relative_to(current).parts:
            if part == "..":
                raise ValueError(f"Unsafe cache path: {path}")
            current = current / part
            if current.is_symlink() or current.is_junction():
                raise ValueError(f"Unexpected link in cache path: {current}")

    def read_manifest(self, source: str | Path) -> bytes:
        self._check(self.manifest)
        if self.manifest.is_file():
            data = self.manifest.read_bytes()
            if hashlib.sha256(data).hexdigest() == self.digest:
                return data
        if self.offline:
            raise FileNotFoundError("Missing or corrupt cached manifest in offline mode")
        _download(source, self.manifest, self.digest, None)
        data = self.manifest.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.digest:
            raise ValueError("Manifest changed during download")
        return data

    def materialize(self, source: str | Path, path: str, digest: str, size: int) -> None:
        dest = self.root / path
        self._check(dest)
        if _verified(dest, digest, size):
            return
        # A partial or interrupted selection must never certify the entire release.
        (self.root / "manifest.json").unlink(missing_ok=True)
        blob = self.directory / "objects" / digest[:2] / digest
        self._check(blob)
        if not _verified(blob, digest, size):
            if self.offline:
                raise FileNotFoundError(f"Missing or corrupt cached file in offline mode: {path}")
            _download(source, blob, digest, size)
        _install(blob, dest)

    def complete(self) -> None:
        dest = self.root / "manifest.json"
        self._check(dest)
        if not _verified(dest, self.digest, None):
            if not _verified(self.manifest, self.digest, None):
                raise ValueError("Cached manifest changed during materialization")
            _install(self.manifest, dest)
