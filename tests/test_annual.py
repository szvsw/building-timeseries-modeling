"""Recorded annual selection, streaming, saved outputs and failure behavior."""

import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.evaluation import HourlyTargets
from building_timeseries_modeling.inference import annual
from building_timeseries_modeling.inference.annual_results import AnnualRun

FF = "FF-EH-24-L"
GRU = "GRU-EH-24-L"


@pytest.fixture
def panel(tmp_path, monkeypatch):
    # Two dwellings in the same partition. One has no future references.
    rows = [
        dict(
            case_id=f"b{b}-{p}-{s}",
            building_id=b,
            construction_amy_id="north",
            current_pair_id=f"current-{b}",
            projection_id=f"future-{b}" if p != "current" else None,
            operating_weather_id=p,
            physical_state_hash=f"{b}-{s}",
            period=p,
            state_kind=s,
            status="unavailable" if b == 2 and p != "current" else "ready",
        )
        for b in (2, 1)
        for p in ("current", "mid", "late")
        for s in ("baseline", "upgraded")
    ]
    cases = pd.DataFrame(rows).set_index("case_id").convert_dtypes(dtype_backend="pyarrow")
    timeline = np.arange(1, 8761)
    observed = []
    prepared = []

    def read(key):
        assert cases.loc[key, "status"] == "ready"
        observed.append(key)
        y = np.broadcast_to(timeline[:, None], (8760, 7)).astype(np.float32)
        return HourlyTargets(key, timeline, y, y > 0, y < 0)

    def models(source, pin, cells, device, cache, offline):
        assert offline
        return {
            cell.name: SimpleNamespace(
                predictor=2 if cell.gru else 1, record={"short_name": cell.short_name}, spec=None
            )
            for cell in cells
        }

    def prepare(spec, years, device):
        prepared.append([year.case_id for year in years])
        return np.array([int(year.case_id[1]) for year in years])

    def predict(model, buildings, *, chunk_hours, reset_every_hours):
        data = timeline[None, :] + model * buildings[:, None]
        return np.broadcast_to(data[:, :, None], (*data.shape, 7)).astype(np.float32)

    source = SimpleNamespace(load=lambda keys: [SimpleNamespace(case_id=k) for k in keys])
    monkeypatch.setattr(annual, "RecordedInputs", lambda *a, **k: nullcontext(source))
    monkeypatch.setattr(annual, "_models", models)
    monkeypatch.setattr(annual, "prepare_years", prepare)
    monkeypatch.setattr(annual, "predict_years", predict)
    cache = SimpleNamespace(directory=tmp_path / "datasets", offline=True)
    refs = SimpleNamespace(
        cases=cases,
        reader=lambda: nullcontext(read),
        release=SimpleNamespace(_cache=cache, sha256="a" * 64),
    )
    params = dict(
        refs=refs, location="north", checkpoints=tmp_path, output=tmp_path / "results", batch_size=1
    )
    return params, prepared, observed


def test_multi_model_stream_and_selective_retention(panel):
    opts, prepared, observed = panel
    run = annual.infer(**opts, models=[FF, "h24-ff-encoders-heads", GRU], save_hourly=[GRU])
    assert len(prepared) == 2 and all(len(keys) == 6 for keys in prepared)
    assert len(observed) == 8
    assert len(run.cases) == 12 and len(run.manifest["models"]) == 2
    assert len(run.summaries(FF, location="north")) == (15 + 3) * 7
    cols = ["kind", "absolute_error_sum"]
    frame = run.summaries(GRU, columns=cols)
    assert (frame.loc[frame.kind != "annual", "absolute_error_sum"] == 0).all()
    assert (frame.loc[frame.kind == "annual", "absolute_error_sum"] == 4 * 8760).sum() == 14
    np.testing.assert_array_equal(
        run.read("h24-gru-encoders-heads", "b2-mid-upgraded")[:, 0], np.arange(1, 8761) + 4
    )
    with pytest.raises(ValueError, match="No hourly"):
        run.read(FF, "b1-current-upgraded")
    with pytest.raises(FileExistsError):
        annual.infer(**opts, models=[FF])
    path = next(run.root.glob("*/hourly/north/mid/upgraded.parquet"))
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid prediction file"):
        AnnualRun(run.root).read(GRU, "b2-mid-upgraded")


def test_prediction_only_replay_and_subset(panel):
    opts, prepared, observed = panel
    key = "b1-late-upgraded"
    run = annual.infer(
        **opts,
        models=[GRU],
        summaries=False,
        save_hourly=["all"],
        reset_every_hours=17,
        case_ids=[key],
        buildings=[1],
        periods=["late"],
        states=["upgraded"],
    )
    assert not observed and prepared == [[key]]
    assert run.manifest["variant"] == "reset-17h"
    assert run.read(GRU, key).shape == (8760, 7)
    with pytest.raises(ValueError, match="No summaries"):
        run.summaries(GRU)


def test_registered_collection_records_pin(panel):
    opts, _, _ = panel
    opts["checkpoints"] = "hourly-models-v1"
    run = annual.infer(**opts, models=[FF], case_ids=["b1-current-baseline"])
    assert run.manifest["checkpoint_manifest_sha256"] == annual.RELEASES["hourly-models-v1"][1]


def test_registered_collection_selects_one_predictor_and_rejects_wrong_pin(tmp_path, monkeypatch):
    alias = "hourly-models-v1"
    cell = annual._ALIASES[FF]
    path = tmp_path / f"{cell.name}.pt"
    path.write_bytes(b"test")
    item = dict(path=path.name, size=4, sha256=hashlib.sha256(b"test").hexdigest())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(schema_version=1, files=[item])))
    pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
    monkeypatch.setitem(annual.RELEASES, alias, (str(manifest), pin))
    monkeypatch.setattr(
        annual,
        "_load",
        lambda c, f, d: SimpleNamespace(
            record={"bytes": f.read_bytes()}, spec=SimpleNamespace(layout=())
        ),
    )
    args = ([cell], "cpu", tmp_path / "cache", False)
    with pytest.raises(ValueError, match="differs from the registered"):
        annual._models(alias, "0" * 64, *args)
    loaded = annual._models(alias, None, *args)
    assert loaded[cell.name].record["bytes"] == b"test"


def test_incomplete_run_has_no_manifest(panel, monkeypatch):
    opts, _, _ = panel
    with pytest.raises(ValueError, match="GRU"):
        annual.infer(**opts, models=[GRU, FF], reset_every_hours=17)
    with pytest.raises(ValueError, match="--save-hourly"):
        annual.infer(**opts, models=[GRU], summaries=False)
    with pytest.raises(ValueError, match="selection"):
        annual.infer(**opts, models=[GRU], case_ids=["other"])
    with pytest.raises(ValueError, match="No reference"):
        annual.infer(**opts, models=[GRU], case_ids=["b2-mid-upgraded"])
    assert not opts["output"].exists()
    monkeypatch.setattr(
        annual, "predict_years", lambda *a, **k: np.full((6, 8760, 7), np.nan, dtype=np.float32)
    )
    with pytest.raises(ValueError, match="nonfinite"):
        annual.infer(**opts, models=[GRU])
    assert not (opts["output"] / "manifest.json").exists()
