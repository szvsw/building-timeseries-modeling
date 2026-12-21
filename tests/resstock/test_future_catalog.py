"""Publication failures must never become empty branches or replacement cases."""

import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd
import pytest

from building_timeseries_modeling.resstock.future_catalog import FutureCatalog


def publication(root: Path, *, upgraded_id: int = 4) -> Path:
    directory = root / "puma=P1"
    directory.mkdir(parents=True)
    files = []

    def save(name: str, frame: pd.DataFrame) -> None:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        body = path.read_bytes()
        files.append({"name": name, "size": len(body), "sha256": hashlib.sha256(body).hexdigest()})

    states = pd.DataFrame(
        [
            {
                "bldg_id": b,
                "upgrade": u,
                "physical_state_hash": f"state-{b}-{u}",
                "construction_weather_id": "construction",
                "utc_offset_hours": -8.0,
                "dst_enabled": True,
            }
            for b, u in itertools.product((1, 2), (0, upgraded_id))
        ]
    )
    save("states.parquet", states)
    save("statistics.parquet", states[["bldg_id", "upgrade"]].assign(**{"occupants.mean": 0.5}))
    save("weather_catalog.parquet", pd.DataFrame({"weather": ["construction", "mid", "late"]}))
    partitions = []
    for period, kind, track in itertools.product(("mid", "late"), ("baseline", "upgraded"), (0, 1)):
        prefix = f"period={period}/state_kind={kind}/track={track}"
        index = pd.DataFrame(
            [
                {
                    "bldg_id": b,
                    "upgrade": 0 if kind == "baseline" else upgraded_id,
                    "observation_id": f"{prefix}-{b}",
                    "observation_key": b,
                    "operating_weather_id": period,
                    "construction_weather_id": "construction",
                    "pair_id": f"{b}-{kind}-{track}",
                    "period": period,
                    "state_kind": kind,
                    "track": track,
                    "row_start": (b - 1) * 768,
                    "row_count": 768,
                    "window_file": f"{prefix}/windows.parquet",
                    "role": "legacy_test",
                }
                for b in (1, 2)
            ]
        )
        if (period, kind, track) == ("mid", "baseline", 1):
            index = index.iloc[:1]  # A missing original slot must remain missing.
        if (period, kind, track) == ("late", "upgraded", 1):
            index = index.iloc[:0]  # A catalogued empty branch still promises files.
        save(f"{prefix}/index.parquet", index)
        save(f"{prefix}/windows.parquet", pd.DataFrame({"value": [1.0]}))
        save(f"{prefix}/weather_monthly.parquet", pd.DataFrame({"mean": [10.0]}))
        partitions.append(
            {
                "period": period,
                "state_kind": kind,
                "track": track,
                "available": not index.empty,
                "observations": len(index),
                "window_rows": len(index) * 768,
                "windows": f"{prefix}/windows.parquet",
                "index": f"{prefix}/index.parquet",
                "weather_monthly": f"{prefix}/weather_monthly.parquet",
            }
        )
    save("partitions.parquet", pd.DataFrame(partitions))
    n = sum(p["observations"] for p in partitions)
    config = {
        "version": "future-weather-s3-puma-v2",
        "jobs": [{"puma": "P1", "buildings": 2, "observations": n, "plan_sha256": "b" * 64}],
    }
    raw = json.dumps(config).encode()
    (root / "config.json").write_bytes(raw)
    receipt = {
        "buildings": 2,
        "observations": n,
        "window_rows": n * 768,
        "files": files,
        "binding": {"config_sha256": hashlib.sha256(raw).hexdigest(), "plan_sha256": "b" * 64},
    }
    (directory / "complete.json").write_text(json.dumps(receipt))
    return root


def test_native_identities_clock_missing_slots_and_legacy_roles(tmp_path) -> None:
    catalog = FutureCatalog.open(publication(tmp_path))
    buildings = catalog.buildings()
    assert buildings.bldg_id.tolist() == [1, 2]
    assert buildings.construction_weather_id.eq("construction").all()
    a = catalog.read_observations("P1", "future/period=mid/state_kind=baseline/track=0")
    b = catalog.read_observations("P1", "future/period=late/state_kind=baseline/track=0")
    assert a.physical_state_id.tolist() == b.physical_state_id.tolist()
    assert a.activity_realization_id.tolist() == b.activity_realization_id.tolist()
    assert a.construction_weather_id.tolist() == b.construction_weather_id.tolist()
    assert a.operating_weather_id.tolist() != b.operating_weather_id.tolist()
    assert set(a.observation_uid).isdisjoint(b.observation_uid)
    assert a.utc_offset_hours.eq(-8).all()
    assert "role" not in a and a.legacy_role.eq("legacy_test").all()
    missing = catalog.read_observations("P1", "future/period=mid/state_kind=baseline/track=1")
    assert missing.bldg_id.tolist() == [1]
    assert missing.track.tolist() == [1]
    empty = catalog.read_observations("P1", "future/period=late/state_kind=upgraded/track=1")
    assert empty.empty


def test_missing_promised_file_in_empty_branch_is_failure(tmp_path) -> None:
    root = publication(tmp_path)
    (root / "puma=P1/period=late/state_kind=upgraded/track=1/windows.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        FutureCatalog.open(root)


def test_published_ev_cases_remain_catalogued_with_explicit_support_exclusion(tmp_path) -> None:
    catalog = FutureCatalog.open(publication(tmp_path, upgraded_id=20))
    rows = catalog.read_observations("P1", "future/period=mid/state_kind=upgraded/track=0")
    assert rows.bldg_id.tolist() == [1, 2]
    assert rows.upgrade.eq(20).all()
    assert not rows.upgrade_id_allowed.any()
    assert rows.upgrade_exclusion_reason.eq("ev_upgrade").all()
    baseline = catalog.read_observations("P1", "future/period=mid/state_kind=baseline/track=0")
    assert baseline.upgrade_id_allowed.all()
    assert baseline.upgrade_exclusion_reason.isna().all()


def test_same_size_corruption_detected_on_consumption_and_after_cached_verification(
    tmp_path,
) -> None:
    catalog = FutureCatalog.open(publication(tmp_path))
    puma = catalog.publications["P1"]
    name = "period=mid/state_kind=baseline/track=0/windows.parquet"
    path = puma.verify(name)
    body = path.read_bytes()
    path.write_bytes(bytes([body[0] ^ 1]) + body[1:])
    with pytest.raises(ValueError, match="SHA256"):
        puma.verify(name)
    # Metadata consumption, too, must verify content rather than trusting size.
    path = puma.path("states.parquet")
    body = path.read_bytes()
    path.write_bytes(bytes([body[0] ^ 1]) + body[1:])
    with pytest.raises(ValueError, match="SHA256"):
        catalog.read_observations("P1", "future/period=mid/state_kind=baseline/track=0")


def test_missing_receipt_or_changed_config_never_shrinks_the_universe(tmp_path) -> None:
    root = publication(tmp_path)
    path = root / "puma=P1/complete.json"
    receipt = path.read_text()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        FutureCatalog.open(root)
    path.write_text(receipt)
    with (root / "config.json").open("a") as output:
        output.write(" ")
    with pytest.raises(ValueError, match="binding mismatch"):
        FutureCatalog.open(root)


def test_cross_state_construction_reference_conflict_fails(tmp_path) -> None:
    catalog = FutureCatalog.open(publication(tmp_path))
    # Rebind a synthetic publication deliberately so this checks the semantic join,
    # rather than merely exercising the already-tested content-hash rejection.
    directory = tmp_path / "puma=P1"
    path = directory / "states.parquet"
    states = pd.read_parquet(path)
    states.loc[0, "construction_weather_id"] = "wrong"
    states.to_parquet(path, index=False)
    receipt_path = directory / "complete.json"
    receipt = json.loads(receipt_path.read_text())
    for reference in receipt["files"]:
        if reference["name"] == "states.parquet":
            reference.update(
                size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
    receipt_path.write_text(json.dumps(receipt))
    catalog = FutureCatalog.open(tmp_path)
    with pytest.raises(ValueError, match="whole-building state references"):
        catalog.buildings()
    with pytest.raises(ValueError, match="conflicting state/activity"):
        catalog.read_observations("P1", "future/period=mid/state_kind=baseline/track=0")
