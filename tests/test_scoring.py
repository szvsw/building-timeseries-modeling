"""Numerical checks with small annual products, unequal zones and missing references."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from building_timeseries_modeling.cli import main
from building_timeseries_modeling.evaluation import HourlyTargets
from building_timeseries_modeling.inference.annual_results import LocationWriter, finish
from building_timeseries_modeling.inference.statistics import summarize_years
from building_timeseries_modeling.scoring import Analysis, PredictionCollection, ScoringSuite, score

MODEL = "h24-ff-encoders-heads"
NAME = "FF-EH-24-L"


def _write(root, buildings):
    cases = pd.DataFrame(
        [
            dict(
                case_id=f"{b}-{period}-{state}",
                building_id=b,
                period=period,
                state_kind=state,
                construction_amy_id="north" if b <= 2 else "south",
                climate_zone="5A" if b <= 2 else "2A",
                severe_home=b == 4,
                status="unavailable" if b == 2 and period != "current" else "ready",
                current_pair_id=f"pair{b}",
                operating_weather_id=period,
                projection_id="future" if period != "current" else None,
                physical_state_hash=f"{b}-{state}",
                prediction_group=0,
            )
            for b in buildings
            for period in ("current", "mid", "late")
            for state in ("baseline", "upgraded")
        ]
    ).set_index("case_id")
    root.mkdir(parents=True)
    for loc, group in cases.loc[cases.status == "ready"].groupby("construction_amy_id"):
        assert isinstance(group, pd.DataFrame)
        y = np.zeros((len(group), 8760, 7), dtype=np.float32)
        error = np.zeros_like(y)
        valid = np.ones(y.shape, dtype=bool)
        for i, (_, row) in enumerate(group.iterrows()):
            b = row.building_id
            y[i, :, 0] = b
            error[i, :, 0] = b + (0 if row.period == "current" else 6)
            error[i, :, 3] = 2
            # Noncoincident peaks. True change is 2, predicted change is -1.
            if row.state_kind == "baseline":
                y[i, 0, 1] = 4
                error[i, 0, 1] = 3
            else:
                y[i, 1, 1] = 6
            valid[i, -1, 2] = False
            valid[i, :, 4] = False
        summaries = summarize_years(group, y, y + error, valid)
        summaries["model"], summaries["variant"] = MODEL, "continuous"
        with LocationWriter(root, str(loc)) as writer:
            writer.add_summaries(MODEL, summaries)
            writer.flush()
    finish(
        root,
        cases,
        dict(
            reference_sha256="a" * 64,
            reference_view="audited",
            models={
                MODEL: dict(short_name=NAME, checkpoint_sha256="b" * 64, transforms_sha256="c" * 64)
            },
            save_hourly=[],
            summaries=True,
            variant="continuous",
            reset_every_hours=None,
            first_hour_end=1,
            clock="2018-local-standard",
            history="repeat-january-1",
            selected_cases=len(cases),
            available_references=int(cases.status.eq("ready").sum()),
            targets=dict(zip(HourlyTargets.names, HourlyTargets.units, strict=True)),
        ),
    )


@pytest.fixture
def predictions(tmp_path):
    d = tmp_path / "runs"
    _write(d / "north", [1, 2])
    _write(d / "south", [3, 4])
    return PredictionCollection.open(d)


def test_pooled_variance_weighting_and_disjoint_locations(predictions, tmp_path):
    a = Analysis(
        name="pooled",
        series="condition",
        quantity="hourly",
        weighting=["equal_hour", "equal_climate_zone"],
        targets=["net_electricity"],
    )
    results = score(predictions, analyses=[a])
    current = np.array([1.0, 2.0, 3.0])
    future = np.array([1.0, 3.0])
    y = np.r_[current, future]
    err = np.r_[current, future + 6]
    for _, row in results.scores.iterrows():
        w = (
            np.r_[np.full(3, 1 / 6), 0.25, 0.25]
            if row.weighting == "equal_hour"
            else np.array([0.125, 0.125, 0.25, 0.25, 0.25])
        )
        assert row.n_dwellings == 3 and row.n_series == 14 and row.n_observations == 14 * 8760
        assert row.current_weight == pytest.approx(0.5)
        assert row.mae == pytest.approx(w @ err)
        assert row.bias == pytest.approx(w @ err)
        assert row.rmse == pytest.approx(np.sqrt(w @ (err**2)))
        assert row.r2 == pytest.approx(1 - (w @ (err**2)) / (w @ ((y - w @ y) ** 2)))
    cov = results.coverage.iloc[0]
    assert (cov.n_predictions, cov.n_unavailable, cov.n_quarantined) == (24, 4, 6)
    _write(tmp_path / "together", [1, 2, 3, 4])
    single = score(PredictionCollection.open(tmp_path / "together"), analyses=[a])
    pd.testing.assert_frame_equal(results.scores, single.scores)


def test_peak_change_complete_support_and_masks(predictions):
    def analysis(quantity, series="condition", population="primary"):
        return Analysis.model_validate(
            dict(
                series=series,
                quantity=quantity,
                population=population,
                weighting=["equal_hour"] if quantity == "hourly" else ["equal_dwelling"],
            )
        )

    suite = ScoringSuite(
        analyses={
            "change": analysis("peak_change", "retrofit"),
            "max-difference": analysis("maximum", "retrofit"),
            "annual": analysis("annual"),
            "all": analysis("hourly", population="all_available"),
            "panel": analysis("hourly", population="complete_panel"),
        }
    )
    out = score(predictions, suite=suite, periods=["current"])
    rows = out.scores.set_index(["analysis", "target"])
    assert rows.loc[("change", "delivered_heating")].bias == -3
    assert rows.loc[("max-difference", "delivered_heating")].bias == 0
    assert rows.loc[("annual", "net_electricity")].mae == pytest.approx(2 * 8760)
    assert rows.loc[("annual", "indoor_temperature")].mae == pytest.approx(2)
    assert pd.isna(rows.loc[("annual", "indoor_temperature")].r2)
    assert rows.loc[("annual", "delivered_cooling")].n_series == 0
    assert rows.loc[("all", "delivered_cooling")].n_observations == 8 * 8759
    assert rows.loc[("panel", "delivered_cooling")].n_observations == 4 * 8759
    assert pd.isna(rows.loc[("panel", "natural_gas")].rmse)
    separate = score(predictions, suite=suite, analyses=["change"], periods=["current"])
    pd.testing.assert_frame_equal(out.scores.iloc[:7], separate.scores)


def test_cli_and_resolved_suite(predictions, tmp_path, monkeypatch, capsys):
    def cli(action, *args):
        monkeypatch.setattr(sys, "argv", ["btm", "evaluate", action, *map(str, args)])
        main()
        return capsys.readouterr().out

    root = predictions.root
    assert NAME in cli("inspect", "--predictions", root)
    assert "Matched local hour" in cli("list", "--analysis", "hourly-accuracy")
    args = ["--predictions", root, "--targets", "net_electricity", "--states", "baseline"]
    dest = tmp_path / "scores"
    assert "2 summary files" in cli("score", *args, "--dry-run", "--output", dest)
    assert not dest.exists()
    cli("score", *args, "--csv", "--output", dest)
    manifest = json.loads((dest / "manifest.json").read_bytes())
    assert len(manifest["prediction_manifests"]) == 2
    assert (dest / "csv/hourly-accuracy.scores.csv").exists()
    resolved = ScoringSuite.from_yaml(dest / "specification.yaml")
    replay = score(predictions, suite=resolved)
    pd.testing.assert_frame_equal(pd.read_parquet(dest / "scores.parquet"), replay.scores)
    assert replay.scores.grouping.eq("period+state_kind").all()


def test_specification_refuses_ambiguous_inputs(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("analyses:\n  foo: {}\n  foo: {}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        ScoringSuite.from_yaml(path)
    with pytest.raises(ValidationError, match="weighting"):
        Analysis(series="condition", quantity="hourly", weighting=["equal_dwelling"])
    with pytest.raises(ValidationError, match="peak_change"):
        Analysis(series="condition", quantity="peak_change", weighting=["equal_dwelling"])
