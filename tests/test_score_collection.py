"""Prediction collection selection, identity checks and lazy payload verification."""

import pandas as pd
import pytest

from building_timeseries_modeling.evaluation import HourlyTargets
from building_timeseries_modeling.inference.annual_results import finish
from building_timeseries_modeling.scoring.collection import Configuration, PredictionCollection

MODEL = "h24-gru-encoders-heads"
ALIAS = "GRU-EH-24-L"


def _run(path, buildings=(1,), reset=None, weights="b", location="north", **changes):
    path.mkdir(parents=True)
    cases = pd.DataFrame(
        {
            "building_id": buildings,
            "period": "current",
            "state_kind": "baseline",
            "status": "ready",
            "construction_amy_id": location,
            "prediction_group": range(len(buildings)),
        },
        index=pd.Index([f"building-{b}" for b in buildings], name="case_id"),
    )
    record = dict(short_name=ALIAS, checkpoint_sha256=weights * 64, transforms_sha256="c" * 64)
    metadata = dict(
        models={MODEL: record},
        reference_sha256="a" * 64,
        reference_view="audited",
        variant="continuous" if reset is None else f"reset-{reset}h",
        reset_every_hours=reset,
        first_hour_end=1,
        clock="2018-local-standard",
        history="repeat-january-1",
        targets=dict(zip(HourlyTargets.names, HourlyTargets.units, strict=True)),
        selected_cases=len(cases),
        available_references=len(cases),
        save_hourly=[],
        summaries=True,
    )
    metadata.update(changes)
    summary = path / MODEL / "summaries" / f"{location}.parquet"
    summary.parent.mkdir(parents=True)
    pd.DataFrame({"model": [MODEL]}).to_parquet(summary)
    finish(path, cases, metadata)
    return summary


def test_one_run_and_partial_overlaps_across_variants(tmp_path):
    one = tmp_path / "north" / "first"
    _run(one, buildings=(1, 2))
    direct = PredictionCollection.open(one)
    assert direct.select() == (Configuration(MODEL, ALIAS, "continuous"),)
    assert list(direct.manifest_hashes) == ["manifest.json"]

    # A smaller selection renumbers the same dwelling's local hourly row group.
    missing = _run(tmp_path / "north" / "reset", buildings=(2,), reset=25)
    missing.unlink()
    _run(tmp_path / "south" / "first", buildings=(3,), location="south")
    collection = PredictionCollection.open(tmp_path)
    assert len(collection.runs) == 3
    assert len(collection.select([ALIAS, MODEL])) == 2
    assert len(collection.runs_for(collection.select([MODEL], ["continuous"])[0])) == 2
    assert "0/1" in collection.describe()
    (reset,) = collection.select(["all"], ["reset-25h"])
    with pytest.raises(FileNotFoundError):
        collection.runs_for(reset)[0].summaries(ALIAS)
    with pytest.raises(ValueError):
        collection.select(variants=["reset-24h"])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({}, "Overlapping cases"),
        ({"variant": "reset-25h"}, "cadence"),
        ({"reset": 25, "weights": "c"}, "predictor identity"),
        ({"reset": 25, "location": "south"}, "case metadata"),
        ({"reset": 25, "reference_sha256": "d" * 64}, "reference"),
        ({"reset": 25, "reference_view": "raw"}, "reference"),
        ({"reset": 25, "clock": "utc"}, "clock"),
    ],
)
def test_conflicting_runs_are_not_pooled(tmp_path, changes, message):
    _run(tmp_path / "one")
    _run(tmp_path / "two", **changes)
    with pytest.raises(ValueError, match=message):
        PredictionCollection.open(tmp_path)
