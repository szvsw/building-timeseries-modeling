"""Tiny pinned manifests. No cloud, model or existing research data required."""

import hashlib
import io
import json
import sys

import pytest

from building_timeseries_modeling import _downloads, cli
from building_timeseries_modeling.releases import open_release
from building_timeseries_modeling.training.schedule import TrainingSchedule
from building_timeseries_modeling.training.selection import SelectionPolicy, plan_assignments


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(directory, body):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    data = json.dumps(body).encode()
    path.write_bytes(data)
    return path, digest(data)


def entry(name, data, **extra):
    return {"path": name, "sha256": digest(data), "size": len(data), **extra}


def test_training_reuse_and_offline_verification(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("BTM_CACHE", str(cache))
    base = tmp_path / "v1"
    path = "current/state=AL/puma=one.parquet"
    blobs = {path: b"sample", "weather/manifest.json": b"{}", "other": b"sample"}
    files = [entry(k, v) for k, v in blobs.items()]
    source, pin = manifest(base, {"schema_version": 1, "files": files})
    release = open_release(source, sha256=pin)
    with pytest.raises(ValueError, match="Choose one"):
        release.select()
    (base / path).parent.mkdir(parents=True)
    (base / path).write_bytes(blobs[path])
    root = release.select(paths=[path]).fetch()
    assert root.is_relative_to(cache)
    assert not (root / "manifest.json").exists()
    (base / "weather").mkdir()
    (base / "weather/manifest.json").write_bytes(b"{}")
    # Two logical paths have identical bytes. Only the first source is present.
    assert release.select(all_files=True).fetch() == root
    assert (root / "other").read_bytes() == b"sample"
    assert (root / "manifest.json").read_bytes() == source.read_bytes()

    changed = entry("controls/split", b"revised", source="v2/split")
    kept = entry("renamed", b"sample", source="v1/" + path)
    revised, pin2 = manifest(tmp_path / "v2", {"schema_version": 2, "files": [kept, changed]})
    (revised.parent / "split").write_bytes(b"revised")
    # A fresh cache must resolve the original v1 object under the common root.
    fresh = open_release(revised, sha256=pin2, cache=tmp_path / "fresh")
    assert (fresh.select(paths=["renamed"]).fetch() / "renamed").read_bytes() == b"sample"
    (base / path).unlink()
    source.unlink()
    other = open_release(revised, sha256=pin2).select(all_files=True).fetch()
    assert other != root
    assert (other / "renamed").read_bytes() == b"sample"
    assert (other / "controls/split").read_bytes() == b"revised"
    offline = open_release(source, sha256=pin, offline=True)
    assert offline.select(all_files=True).fetch() == root
    (root / path).write_bytes(b"broken")
    with pytest.raises(FileNotFoundError, match="offline"):
        offline.select(paths=[path]).fetch()
    assert not (root / "manifest.json").exists()
    (base / path).write_bytes(blobs[path])
    release.select(all_files=True).fetch(workers=1)
    assert (root / path).read_bytes() == b"sample"


def test_revised_training_selects_before_download(tmp_path, monkeypatch):
    dry = "controls/transforms.pt"
    small = "future/small.parquet"
    large = "future/full.parquet"
    files = [entry(name, b"x", source="v1/" + name) for name in (dry, small, large)]
    body = dict(schema_version=2, files=files, smoke_paths=[dry, small])
    source, pin = manifest(tmp_path / "v2", body)
    monkeypatch.setenv("BTM_CACHE", str(tmp_path / "cache"))
    release = open_release(source, sha256=pin)
    assert [f.path for f in release.training(dry_run=True).files] == [dry]
    assert [f.path for f in release.training(smoke=True).files] == [dry, small]
    assert len(release.training().files) == 3
    with pytest.raises(ValueError):
        release.training(dry_run=True, smoke=True)
    for bad in ([small], [dry, "missing"], [dry, dry]):
        source, pin = manifest(tmp_path / "v2", dict(body, smoke_paths=bad))
        with pytest.raises(ValueError, match="training selection"):
            open_release(source, sha256=pin)


def test_one_catalog_supports_short_long_and_reseeded_fits(tmp_path):
    common = "controls/transforms.pt"
    puma = "G13001002"
    policy = SelectionPolicy()
    branches = {}
    for leaf in policy.leaves():
        if leaf.source == "current":
            paths = {f"current/metadata/upgrade={leaf.upgrade}.parquet"}
            for folder in ("statistics", "windows"):
                paths.add(f"current/{folder}/state=GA/upgrade={leaf.upgrade}/puma={puma}.parquet")
        else:
            base = f"future/puma={puma}"
            branch = f"period={leaf.period}/state_kind={leaf.state_kind}/track={leaf.track}"
            paths = {
                f"{base}/states.parquet",
                f"{base}/statistics.parquet",
                f"{base}/{branch}/windows.parquet",
                f"{base}/{branch}/index.parquet",
            }
        branches[leaf.leaf_id] = paths

    catalog = {common}.union(*branches.values())
    body = {
        "schema_version": 2,
        "files": [entry(p, p.encode(), source="v1/" + p) for p in sorted(catalog)],
        "smoke_paths": [common],
        "training": {"common_paths": [common], "puma_states": {puma: "GA"}},
    }
    source, pin = manifest(tmp_path / "v2", body)
    release = open_release(source, sha256=pin, cache=tmp_path / "cache")

    def selection(schedule):
        expected = {common}
        for rotation in range(schedule.rotations):
            plan = plan_assignments([puma], policy, seed=schedule.seed, residency=rotation)
            expected.update(branches[plan.rows.leaf_id.iloc[0]])
        actual = {f.path for f in release.training(schedule=schedule).files}
        assert actual == expected
        return actual

    pilot = selection(TrainingSchedule(refresh_every_epochs=10, stop_after=21))
    assert pilot == selection(TrainingSchedule(stop_after=51))
    default = {f.path for f in release.training().files}
    assert pilot < default < selection(TrainingSchedule(epochs=600)) < catalog
    assert default != selection(TrainingSchedule(seed=42))
    assert {f.path for f in release.select(all_files=True).files} == catalog


def test_select_reference_partitions(tmp_path, monkeypatch):
    def metadata(data, **kwargs):
        return dict(bytes=len(data), sha256=digest(data), **kwargs)

    meta = {"cases.parquet": metadata(b"index")}
    name = "hourly/north/current/baseline.parquet"
    files = dict(meta)
    for loc, period, state in [
        ("north", "current", "baseline"),
        ("north", "mid", "baseline"),
        ("north", "current", "upgraded"),
        ("south", "current", "baseline"),
    ]:
        path = f"hourly/{loc}/{period}/{state}.parquet"
        files[path] = metadata(
            path.encode(), construction_amy_id=loc, period=period, state_kind=state
        )
    body = {"schema": "hourly-reference-v1", "files": files}
    src, pin = manifest(tmp_path / "inputs", body)
    (src.parent / "cases.parquet").write_bytes(b"index")
    cache = tmp_path / "cache"
    release = open_release(src, sha256=pin, cache=cache)
    root = release.select(metadata_only=True).fetch()
    assert [p.name for p in root.iterdir()] == ["cases.parquet"]
    assert len(release.select(location="all", periods=["current"]).files) == 4
    with pytest.raises(ValueError):
        release.select(location="all", periods=["all", "mid"])
    with pytest.raises(ValueError):
        release.select(location="missing")
    (src.parent / name).parent.mkdir(parents=True)
    (src.parent / name).write_bytes(name.encode())
    args = ["btm", "data", "fetch", str(src), "--cache", str(cache), "--sha256", pin]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit, match="2"):
        cli.main()
    monkeypatch.setattr(
        sys, "argv", [*args, "--location", "north", "--periods", "current", "--states", "baseline"]
    )
    cli.main()
    assert (root / name).read_bytes() == name.encode()
    assert not (root / "manifest.json").exists()
    files["receipts/1.json"] = metadata(b"private")
    src, pin = manifest(src.parent, body)
    with pytest.raises(ValueError, match="portable"):
        open_release(src, sha256=pin, cache=cache)


def test_interrupted_https_download_and_manifest_pin(tmp_path, monkeypatch):
    uri = "https://example.org/release/manifest.json"
    data = json.dumps({"schema_version": 1, "files": [entry("file", b"abc")]}).encode()
    calls = []
    blocks = iter([b"ab", b"xyz", b"abc"])

    class Response(io.BytesIO):
        def geturl(self):
            return uri

    def get(url, timeout):
        calls.append(url)
        if len(calls) == 3:
            raise ConnectionResetError("interrupted connection")
        return Response(data if url == uri else next(blocks))

    monkeypatch.setattr(_downloads, "urlopen", get)
    monkeypatch.setattr(_downloads.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="SHA-256"):
        open_release(uri, sha256="0" * 64, cache=tmp_path)
    release = open_release(uri, sha256=digest(data), cache=tmp_path)
    selection = release.select(all_files=True)
    for reason in ("byte count", "SHA-256"):
        with pytest.raises(ValueError, match=reason):
            selection.fetch()
        assert not list(tmp_path.rglob("file"))
        assert not list(tmp_path.rglob("manifest.json"))
    root = selection.fetch()
    assert (root / "file").read_bytes() == b"abc"
    assert selection.fetch() == root
    assert calls == [uri, uri] + ["https://example.org/release/file"] * 4


def test_s3_uses_exact_keys(tmp_path, monkeypatch):
    data = json.dumps({"schema_version": 1, "files": [entry("x=1", b"abc")]}).encode()
    calls = []

    class Client:
        def get_object(self, *, Bucket, Key):
            calls.append((Bucket, Key))
            return {"Body": io.BytesIO(data if Key.endswith("manifest.json") else b"abc")}

    monkeypatch.setattr(_downloads, "_s3", Client)
    uri = "s3://test/releases/v1/manifest.json"
    root = open_release(uri, sha256=digest(data), cache=tmp_path).select(all_files=True).fetch()
    assert (root / "x=1").read_bytes() == b"abc"
    assert calls == [("test", "releases/v1/manifest.json"), ("test", "releases/v1/x=1")]


@pytest.mark.parametrize(
    "names", [["../a"], ["/a"], ["a\\b"], ["a", "A"], ["a", "a/b"], ["manifest.json"], ["a", "a"]]
)
def test_reject_unsafe_destinations(tmp_path, names):
    files = [entry(n, b"x") for n in names]
    source, pin = manifest(tmp_path, {"schema_version": 1, "files": files})
    with pytest.raises(ValueError):
        open_release(source, sha256=pin, cache=tmp_path)


def test_reject_untrusted_source(tmp_path):
    record = entry("a", b"x", source="../outside")
    for version in (1, 2):
        source, pin = manifest(tmp_path, {"schema_version": version, "files": [record]})
        with pytest.raises(ValueError):
            open_release(source, sha256=pin, cache=tmp_path)


def test_shared_hourly_partition(tmp_path):
    """An hourly view can share existing bytes without granting access to other files."""
    name = "hourly/north/current/baseline.parquet"
    src = tmp_path / "original" / name
    src.parent.mkdir(parents=True)
    src.write_bytes(b"hours")
    files = {
        "cases.parquet": dict(bytes=5, sha256=digest(b"index"), source="new/cases.parquet"),
        name: dict(
            bytes=5,
            sha256=digest(b"hours"),
            source="original/" + name,
            construction_amy_id="north",
            period="current",
            state_kind="baseline",
        ),
    }
    directory = tmp_path / "new"
    path, pin = manifest(directory, {"schema": "hourly-reference-v2", "files": files})
    (directory / "cases.parquet").write_bytes(b"index")
    release = open_release(path, sha256=pin, cache=tmp_path / "cache")
    root = release.select(location="north").fetch()
    assert (root / name).read_bytes() == b"hours"
    assert (root / "cases.parquet").read_bytes() == b"index"
    assert not (root / "original").exists()
    files[name]["source"] = "../untrusted"
    path, pin = manifest(directory, {"schema": "hourly-reference-v2", "files": files})
    with pytest.raises(ValueError, match="Unsafe"):
        open_release(path, sha256=pin, cache=tmp_path / "cache")
