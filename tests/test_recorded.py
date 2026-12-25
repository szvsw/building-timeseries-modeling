"""Calendar, weather member and cache checks for recorded annual inputs."""

import hashlib
import io
from email.message import Message
from email.utils import formatdate
from unittest.mock import MagicMock
from urllib.error import HTTPError
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.inference import recorded_sources as sources


def test_schedules_keep_fixed_est_interval_end_and_whole_year_means(tmp_path, monkeypatch):
    candidate = tmp_path / "source.parquet"
    original = np.arange(35040, dtype=np.float64) / 35040
    driver = sources.DRIVERS[0]
    table = pd.DataFrame({"timestamp": sources.QUARTERS, "out.schedules." + driver: original})
    table.to_parquet(candidate)
    state = pd.Series(
        dict(
            published_uri=sources.OEDI + "fixture",
            source_sha256=sources.digest(candidate),
            published_size=candidate.stat().st_size,
            utc_offset_hours=-7,
        )
    )

    def copy(uri, raw, sha, size):
        raw.write_bytes(candidate.read_bytes())

    monkeypatch.setattr(sources, "_download", copy)
    path = tmp_path / "saved.npz"
    sources.schedules(path, state)
    with np.load(path) as data:
        assert data["status"].tolist() == ["ok", *(["column_absent"] * 11)]
        assert data["means"][0] == np.float32(original.mean())
        np.testing.assert_array_equal(data["data"][:, 0], np.roll(original, -8).astype(np.float32))
        assert np.isnan(data["data"][:, 1:]).all()
    table.at[0, "timestamp"] = sources.QUARTERS[1]
    table.to_parquet(candidate)
    with pytest.raises(ValueError, match="fixed-EST"):
        sources.schedules(path, state)


def test_projected_member_range_normalization_and_identity(tmp_path, monkeypatch):
    header = b"line\r\n" * 8
    fields = [b"1"] * 35
    fields[7], fields[22], fields[23] = b"", b" ", b"5"
    raw = header + b",".join(fields) + b"\r\n"
    fields[7], fields[22] = b"99.9", b"99"
    prepared = header + b",".join(fields) + b"\r\n"
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("other", b"unrelated")
        z.writestr("daily.epw", raw)
        info = z.getinfo("daily.epw")
        z.writestr("other2", b"unrelated")
    blob = buf.getvalue()

    def fetch(uri, start, stop, size, member):
        assert start == info.header_offset and size == len(blob)
        return blob[start : stop + 1]

    monkeypatch.setattr(sources, "_range", fetch)
    row = pd.Series(
        dict(
            archive_url="https://data.openei.org/fixture",
            archive_size=len(blob),
            member_header_offset=info.header_offset,
            member_compressed_size=info.compress_size,
            member_uncompressed_size=info.file_size,
            member=info.filename,
            member_crc32=info.CRC,
            raw_sha256=hashlib.sha256(raw).hexdigest(),
            recipe="prepare_weather_v1",
            operating_weather_id=hashlib.sha256(prepared).hexdigest(),
            epw_size=len(prepared),
        )
    )
    path = tmp_path / "prepared"
    sources.weather_file(path, row)
    assert path.read_bytes() == prepared
    row["operating_weather_id"] = row.raw_sha256
    with pytest.raises(ValueError, match="operating EPW"):
        sources.weather_file(path, row)
    row["member"] = "other"
    with pytest.raises(ValueError, match="member identity"):
        sources.weather_file(path, row)


def test_projected_range_retries_then_verifies_response(monkeypatch, caplog):
    url = "https://zenodo.org/archive.zip?secret=omitted"
    headers = Message()
    headers["Retry-After"] = formatdate(160, usegmt=True)
    response = MagicMock(status=206, headers={"Content-Range": "bytes 4-6/10"})
    response.__enter__.return_value = response
    response.geturl.return_value = url
    response.read.return_value = b"zip"
    fetch = MagicMock(side_effect=[HTTPError(url, 504, "timeout", headers, None), response])
    waits = []
    monkeypatch.setattr(sources, "urlopen", fetch)
    monkeypatch.setattr(sources, "time", MagicMock(time=lambda: 100, sleep=waits.append))
    assert sources._range(url, 4, 6, 10, "daily.epw") == b"zip"
    assert len(waits) == 1 and 60 <= waits[0] <= 62
    assert "zenodo.org" in caplog.text and "daily.epw" in caplog.text
    assert "504" in caplog.text and "secret" not in caplog.text


@pytest.mark.parametrize("code, hint, attempts", [(503, "7", 6), (404, "7", 1), (429, "900", 1)])
def test_projected_range_stops_on_permanent_or_exhausted_error(monkeypatch, code, hint, attempts):
    url = "https://data.openei.org/archive.zip"
    headers = Message()
    headers["Retry-After"] = hint
    errors = [HTTPError(url, code, "failed", headers, None) for _ in range(6)]
    fetch = MagicMock(side_effect=errors)
    waits = []
    monkeypatch.setattr(sources, "urlopen", fetch)
    monkeypatch.setattr(sources, "time", MagicMock(sleep=waits.append))
    with pytest.raises(HTTPError, match=str(code)) as failure:
        sources._range(url, 4, 6, 10, "daily.epw")
    assert fetch.call_count == attempts and len(waits) == attempts - 1
    assert all(max(7, 2**i) <= w <= max(7, 2**i) + 2**i for i, w in enumerate(waits, 1))
    assert "daily.epw" in failure.value.__notes__[0]


def test_derived_cache_rejects_corruption_or_clock_change_offline(tmp_path):
    def build(path):
        path.write_bytes(b"verified")

    def forbidden(path):
        pytest.fail("offline replay attempted acquisition")

    path = sources.cached(tmp_path, "activities", ("state", -5), build, offline=False)
    assert sources.cached(tmp_path, "activities", ("state", -5), forbidden, offline=True) == path
    with pytest.raises(FileNotFoundError):
        sources.cached(tmp_path, "activities", ("state", -6), forbidden, offline=True)
    path.write_bytes(b"corrupt")
    with pytest.raises(FileNotFoundError):
        sources.cached(tmp_path, "activities", ("state", -5), forbidden, offline=True)
    sources.cached(tmp_path, "activities", ("state", -5), build, offline=False)
    assert path.read_bytes() == b"verified"
