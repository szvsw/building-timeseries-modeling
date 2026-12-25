"""Read just the upstream ResStock and weather records bound to a replay case."""

import hashlib
import json
import logging
import struct
import time
import zlib
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
from pathlib import Path
from random import SystemRandom
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.fs as fs
import pyarrow.parquet as pq

from .._downloads import _download
from ..resstock.expansion import ACTIVITY_NAMES

OEDI = "https://oedi-data-lake.s3.amazonaws.com/"
QUARTERS = pd.date_range("2018-01-01 00:15", periods=35040, freq="15min")
DRIVERS = (*ACTIVITY_NAMES, "occupants")
_LOG = logging.getLogger(__name__)
_JITTER = SystemRandom()
_ATTEMPTS = 6


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached(
    root: Path, kind: str, identity: tuple, build: Callable[[Path], None], *, offline: bool
) -> Path:
    """Versioned, source-bound prepared files. Never trust an incomplete cache write."""
    binding = json.dumps(("recorded-v1", kind, *identity), separators=(",", ":"))
    key = hashlib.sha256(binding.encode()).hexdigest()
    folder = root / kind / key[:2]
    path = folder / key
    receipt = path.with_suffix(".json")
    if receipt.is_file() and path.is_file():
        try:
            if json.loads(receipt.read_bytes()) == {
                "source": json.loads(binding),
                "sha256": digest(path),
            }:
                return path
        except ValueError:
            pass
    if offline:
        raise FileNotFoundError(f"Missing or corrupt {kind} in offline replay cache: {path}")
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        data = Path(tmp) / "data"
        manifest = Path(tmp) / "receipt"
        build(data)
        manifest.write_text(
            json.dumps({"source": json.loads(binding), "sha256": digest(data)}), encoding="utf-8"
        )
        data.replace(path)
        manifest.replace(receipt)
    return path


def metadata(path: Path, uri: str, etag: str, ids: np.ndarray) -> None:
    """Read only the columns used by PublishedMetadata and cache only requested roster IDs."""
    if not uri.startswith(OEDI):
        raise ValueError("Expected a public ResStock metadata table")

    def verify():
        with urlopen(Request(uri, method="HEAD", headers={"If-Match": etag}), timeout=60) as r:
            if r.headers["ETag"] != etag:
                raise ValueError("ResStock metadata version changed")

    verify()
    store = fs.S3FileSystem(anonymous=True, region="us-west-2")
    with store.open_input_file("oedi-data-lake/" + uri.removeprefix(OEDI)) as source:
        reader = pq.ParquetFile(source, pre_buffer=True)
        columns = [
            k
            for k in reader.schema_arrow.names
            if k in {"bldg_id", "upgrade", "completed_status", "applicability"}
            or k.startswith(("in.", "upgrade.", "out.params.", "out.capacity."))
        ]
        selected = []
        for batch in reader.iter_batches(columns=columns, batch_size=32768, use_threads=False):
            keep = np.isin(batch.column("bldg_id").to_numpy(), ids)
            if keep.any():
                selected.append(batch.filter(pa.array(keep)))
    verify()
    table = pa.Table.from_batches(selected)
    if not np.array_equal(np.sort(table["bldg_id"].to_numpy()), ids):
        raise ValueError("Missing or duplicate target dwellings in ResStock publication")
    pq.write_table(table, path, compression="zstd")


def schedules(path: Path, state: pd.Series) -> None:
    """Extract only recorded activities. Published timestamps are interval ends in fixed EST."""
    if not state.published_uri.startswith(OEDI):
        raise ValueError("Expected public ResStock time series")
    with TemporaryDirectory(dir=path.parent) as tmp:
        raw = Path(tmp) / "source"
        _download(state.published_uri, raw, state.source_sha256, int(state.published_size))
        with pq.ParquetFile(raw) as reader:
            fields = ["out.schedules." + name for name in DRIVERS]
            present = [f for f in fields if f in reader.schema_arrow.names]
            frame = reader.read(columns=["timestamp", *present], use_threads=False).to_pandas()
    shift = 4 * (5 + float(state.utc_offset_hours))
    if (
        not shift.is_integer()
        or abs(shift) >= 96
        or not pd.DatetimeIndex(frame.timestamp).as_unit("ns").equals(QUARTERS)
    ):
        raise ValueError("Expected 2018 fixed-EST quarter hours and a valid local offset")
    x = np.roll(frame.reindex(columns=fields).to_numpy(dtype=np.float64), int(shift), axis=0)
    status = []
    means = []
    for key, column in zip(fields, x.T, strict=True):
        if key not in present:
            label = "column_absent"
        elif np.isnan(column).all():
            label = "all_missing"
        elif not np.isfinite(column).all():
            label = "nonfinite"
        elif (column < 0).any():
            label = "negative"
        else:
            label = "ok" if column.any() else "zero"
        status.append(label)
        means.append(column.mean() if label in {"ok", "zero"} else np.nan)
    with path.open("wb") as f:
        np.savez_compressed(
            f, data=x.astype(np.float32), status=status, means=np.asarray(means, dtype=np.float32)
        )


def normalize(raw: bytes) -> bytes:
    """Match prepare_weather_v1. Preserve line endings and all populated values."""
    lines = raw.splitlines(keepends=True)
    for i in range(8, len(lines)):
        body = lines[i].rstrip(b"\r\n")
        fields = body.split(b",")
        if len(fields) == 35:
            for col, value in ((7, b"99.9"), (22, b"99"), (23, b"99")):
                if not fields[col].strip():
                    fields[col] = value
            lines[i] = b",".join(fields) + lines[i][len(body) :]
    return b"".join(lines)


def _retry_after(value: str | None) -> float:
    """Read Retry-After in seconds or as an HTTP date. Ignore malformed hints."""
    if not value:
        return 0
    value = value.strip()
    if value.isascii() and value.isdigit():
        return float(value)
    try:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, OSError, OverflowError):
        return 0


def _range(uri: str, start: int, stop: int, size: int, member: str) -> bytes:
    """Bound the response even if a multi-GB archive host ignores the Range header."""
    request = Request(
        uri, headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
    )
    source = f"{urlsplit(uri).hostname} member {member!r} bytes {start}-{stop}"
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            with urlopen(request, timeout=90) as response:
                if (
                    not response.geturl().startswith("https://")
                    or response.status != 206
                    or response.headers["Content-Range"] != f"bytes {start}-{stop}/{size}"
                ):
                    raise ValueError(
                        f"Expected a byte range of the pinned weather archive: {source}"
                    )
                payload = response.read(stop - start + 2)
                if len(payload) != stop - start + 1:
                    raise ConnectionError("Truncated weather range")
                return payload
        except (URLError, ConnectionError, IncompleteRead, TimeoutError) as exc:
            context = f"Weather download {source}, attempt {attempt}/{_ATTEMPTS}"
            exc.add_note(context)
            minimum = 0.0
            if isinstance(exc, HTTPError):
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                minimum = _retry_after(exc.headers.get("Retry-After") if exc.headers else None)
                reason = f"HTTP {exc.code}"
            else:
                cause = exc.reason if isinstance(exc, URLError) else exc
                if not isinstance(cause, (ConnectionError, IncompleteRead, TimeoutError)):
                    raise
                reason = type(cause).__name__
            if attempt == _ATTEMPTS:
                raise
            if minimum > 120:
                exc.add_note("Retry-After exceeds 120 seconds. Leaving this request for later.")
                raise
            base = 2**attempt
            delay = min(120, max(minimum, base) + _JITTER.uniform(0, base))
            _LOG.warning("%s failed (%s). Retrying in %.1f s", context, reason, delay)
            time.sleep(delay)
    raise AssertionError("Unexpected retry exhaustion")


def weather_file(path: Path, row: pd.Series) -> None:
    if row.recipe == "published_amy_csv":
        if not row.archive_url.startswith(OEDI):
            raise ValueError("Expected a public AMY weather CSV")
        _download(row.archive_url, path, row.raw_sha256, None)
        return
    if row.recipe not in {"original_epw", "prepare_weather_v1"} or not row.archive_url.startswith(
        ("https://zenodo.org/", "https://data.openei.org/")
    ):
        raise ValueError("Unsupported weather source or preparation")
    start, size, length = (
        int(row.member_header_offset),
        int(row.archive_size),
        int(row.member_compressed_size),
    )
    name = row.member.encode()
    # One range includes the local ZIP header and at most 65535 bytes of extra fields.
    stop = min(start + 30 + len(name) + 65535 + length, size) - 1
    block = _range(row.archive_url, start, stop, size, row.member)
    signature, _, flags, method, _, _, _, _, _, n, extra = struct.unpack_from("<4s5H3I2H", block)
    if signature != b"PK\x03\x04" or flags != 0 or method != 8 or block[30 : 30 + n] != name:
        raise ValueError("Unexpected ZIP member identity or compression")
    offset = 30 + n + extra
    inflater = zlib.decompressobj(-15)
    raw = inflater.decompress(
        block[offset : offset + length], int(row.member_uncompressed_size) + 1
    )
    if (
        not inflater.eof
        or inflater.unused_data
        or len(raw) != row.member_uncompressed_size
        or zlib.crc32(raw) != row.member_crc32
        or hashlib.sha256(raw).hexdigest() != row.raw_sha256
    ):
        raise ValueError("Incorrect archived EPW bytes")
    data = normalize(raw) if row.recipe == "prepare_weather_v1" else raw
    if hashlib.sha256(data).hexdigest() != row.operating_weather_id or len(data) != row.epw_size:
        raise ValueError("Incorrect operating EPW bytes")
    path.write_bytes(data)
