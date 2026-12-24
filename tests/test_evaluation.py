"""Synthetic annual row groups, with a missing load and an unavailable sibling."""

import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from building_timeseries_modeling.evaluation import HourlyTargets, References

HOURS = 8760
PART = "hourly/north/current/baseline.parquet"


def _write_fixture(tmp_path, fault=None):
    source = tmp_path / "source"
    (source / PART).parent.mkdir(parents=True)
    cases = []
    tables = []
    for i, missing in enumerate((HOURS, 1)):
        case_id = f"current-{i}"
        ends = np.arange(1, HOURS + 1, dtype=np.int16)
        if fault == "clock":
            ends[0] = 0
        data = {"case_id": pa.array([case_id] * HOURS), "hour_end": pa.array(ends)}
        counts = dict.fromkeys(HourlyTargets.names, 0)
        counts["delivered_cooling"] = 1 if fault == "partial" else missing
        digest = hashlib.sha256(case_id.encode() + ends.astype("<i2").tobytes())
        for j, name in enumerate(HourlyTargets.names):
            values = np.full(HOURS, i + j, dtype=np.float32)
            values[: counts[name]] = np.nan
            valid = np.isfinite(values)
            if fault == "mask":
                valid[10] = False
            digest.update(values.astype("<f4").tobytes() + valid.tobytes())
            data[name] = pa.array(values)
            data["valid_" + name] = pa.array(valid)
        tables.append(pa.table(data))
        cases.append(
            dict(
                case_id=case_id,
                period="current",
                state_kind="baseline",
                upgrade=0,
                building_id=i,
                climate_zone="3B",
                construction_amy_id="north",
                status="ready",
                file=PART,
                row_group=1 - i if fault == "order" else i,
                state_key=f"b{i}",
                physical_state_hash=f"physical-{i}",
                source_sha256=f"src-{i}",
                infer_heating=False,
                infer_cooling=i == 0,
                invalid_hours=json.dumps(counts),
                hourly_sha256="0" * 64 if fault == "digest" else digest.hexdigest(),
            )
        )
    pq.write_table(pa.concat_tables(tables), source / PART, row_group_size=HOURS)
    cases.append(
        dict(
            cases[1],
            case_id="future",
            period="mid",
            state_kind="upgraded",
            upgrade=9,
            status="unavailable_sibling",
            file=None,
            row_group=None,
        )
    )
    df = pd.DataFrame(cases).astype({"row_group": "Int64"})
    df.to_parquet(source / "cases.parquet", index=False)
    audit = df.loc[[0], ["case_id", "source_sha256", "physical_state_hash", "state_key"]].copy()
    audit["channel"] = "cooling"
    audit["zero_supported"] = True
    if fault == "source":
        audit["source_sha256"] = "other"
    audit.to_parquet(source / "thermal.parquet", index=False)
    df.iloc[:2][["case_id"]].to_parquet(source / "quality.parquet", index=False)
    df[["state_key"]].to_parquet(source / "states.parquet", index=False)
    pd.DataFrame({"weather_id": ["north"]}).to_parquet(source / "weather.parquet", index=False)
    files = {}
    for path in source.rglob("*.parquet"):
        data = path.read_bytes()
        files[path.relative_to(source).as_posix()] = dict(
            bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
        )
    files[PART].update(construction_amy_id="north", period="current", state_kind="baseline")
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps(dict(schema="hourly-reference-v1", files=files)))
    return manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_read_audited_and_partial_series(tmp_path):
    source, pin = _write_fixture(tmp_path)
    cache = tmp_path / "cache"
    refs = References.open(source, sha256=pin, cache=cache)
    assert not list(cache.rglob("baseline.parquet"))
    assert refs.select(location="north", climate_zone="3B", building_id=1) == [
        "current-1",
        "future",
    ]
    assert refs.select(state="upgraded", upgrade=9, ready_only=True) == []
    with pytest.raises(ValueError, match="unavailable_sibling"):
        refs.read("future")
    with pytest.raises(KeyError):
        refs.read("unknown")

    year = refs.read(refs.select(period="current", state="baseline", upgrade=0)[0])
    assert year.raw.shape == (HOURS, 7)
    assert year.raw.dtype == np.float32
    assert year.case_id == "current-0"
    np.testing.assert_array_equal(year.hour_end, np.arange(1, HOURS + 1))
    assert year.inferred_zero.sum() == HOURS
    cooling = year.names.index("delivered_cooling")
    assert np.isnan(year.raw[:, cooling]).all() and not year.raw_valid[:, cooling].any()
    assert year.valid.all() and np.all(year.values[:, cooling] == 0)
    assert (year.values[:, year.names.index("indoor_temperature")] == 3).all()

    (source.parent / PART).unlink()
    partial = References.open(source, sha256=pin, cache=cache, offline=True).read("current-1")
    assert not partial.inferred_zero.any()
    assert np.isnan(partial.values[0, cooling]) and not partial.valid[0, cooling]
    assert partial.values[1, cooling] == 3 and partial.valid[1, cooling]


def test_grouped_reader_reuses_and_closes_partition(tmp_path, monkeypatch):
    source, pin = _write_fixture(tmp_path)
    refs = References.open(source, sha256=pin, cache=tmp_path / "cache")
    original = pq.ParquetFile
    opened = []

    def track(path):
        handle = original(path)
        opened.append(handle)
        return handle

    monkeypatch.setattr(pq, "ParquetFile", track)
    with refs.reader() as read:
        assert not opened
        assert read("current-0").inferred_zero.any()
        assert not read("current-1").inferred_zero.any()
        assert len(opened) == 1 and not opened[0].closed
    assert opened[0].closed


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("clock", "hour ends"),
        ("mask", "masks"),
        ("order", "identity"),
        ("digest", "digest"),
        ("source", "evidence"),
        ("partial", "contains valid hours"),
    ],
)
def test_reject_inconsistent_evidence_or_year(tmp_path, fault, message):
    source, pin = _write_fixture(tmp_path, fault)
    with pytest.raises(ValueError, match=message):
        References.open(source, sha256=pin, cache=tmp_path / "cache").read("current-0")
