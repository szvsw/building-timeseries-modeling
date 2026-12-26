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
from building_timeseries_modeling.scoring import (
    Analysis,
    Distribution,
    Histogram,
    PredictionCollection,
    ScoringSuite,
    score,
)

MODEL = "h24-ff-encoders-heads"
NAME = "FF-EH-24-L"


def _write(root, buildings, *, missing_gas=True):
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
            valid[i, :, 4] = not missing_gas
            # Propane has variance 1 or 0. Only R² loses the constant years.
            if not (
                (b == 1 and row.state_kind == "upgraded") or (b == 3 and row.period == "current")
            ):
                y[i, ::2, 5] = 2
            error[i, :, 5] = {1: -2, 2: 0, 3: 1}.get(b, 0)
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
                MODEL: dict(
                    short_name=NAME,
                    checkpoint_sha256="b" * 64,
                    transforms_sha256="c" * 64,
                    target_scales=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                )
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


def test_standardized_mse_uses_fitting_scales_after_hourly_pooling(tmp_path):
    _write(tmp_path / "runs", [1, 2, 3], missing_gas=False)
    collection = PredictionCollection.open(tmp_path / "runs")
    analysis = Analysis(
        name="overall",
        series="condition",
        quantity="hourly",
        standardized_mse=True,
        weighting=["equal_hour", "equal_climate_zone"],
    )
    by_state = analysis.model_copy(update={"name": "states", "group_by": ["state_kind"]})
    result = score(collection, analyses=[analysis, by_state])
    assert result.composites is not None and len(result.composites) == 6
    assert result.composites.n_targets.eq(7).all()
    for _, row in result.composites.iterrows():
        # Current homes 1, 2, 3, future homes 1, 3. The first two share a zone.
        w = np.array(
            [1 / 6, 1 / 6, 1 / 6, 1 / 4, 1 / 4]
            if row.weighting == "equal_hour"
            else [1 / 8, 1 / 8, 1 / 4, 1 / 4, 1 / 4]
        )
        electricity = w @ np.square([1, 2, 3, 7, 9])
        propane = w @ np.square([-2, 0, 1, -2, 1])
        baseline = 0.5 if row.analysis == "overall" else float(row.state_kind == "baseline")
        heating = baseline * 9 / 8760
        expected = (electricity + heating / 2**2 + 4 / 4**2 + propane / 6**2) / 7
        assert row.smse == pytest.approx(expected, rel=1e-12)
    dest = tmp_path / "results"
    result.write(dest, csv=True)
    pd.testing.assert_frame_equal(
        pd.read_parquet(dest / "composites.parquet").convert_dtypes(),
        result.composites.convert_dtypes(),
    )
    assert len(pd.read_csv(dest / "csv/overall.composites.csv")) == 2
    assert json.loads((dest / "manifest.json").read_bytes())["target_scales"]["propane"] == 6
    filtered = score(collection, analyses=[analysis], targets=["net_electricity"])
    assert filtered.composites is None and len(filtered.scores) == 2


def test_standardized_mse_requires_common_scales_and_all_targets(predictions):
    analysis = Analysis(
        name="all",
        series="condition",
        quantity="hourly",
        standardized_mse=True,
        weighting=["equal_hour"],
    )
    table = score(predictions, analyses=[analysis]).composites
    assert table is not None and table.n_targets.iloc[0] == 6 and table.smse.isna().all()
    metadata = predictions.runs[0].manifest["models"][MODEL]
    for invalid in [None, [1], [1.0] * 6 + [0], [1.0] * 6 + [float("nan")], [1.0] * 7]:
        metadata["target_scales"] = invalid
        with pytest.raises(ValueError, match="fitting scales"):
            score(predictions, analyses=[analysis])
    with pytest.raises(ValidationError, match="seven"):
        Analysis.model_validate(analysis.model_dump() | {"targets": ["natural_gas"]})
    with pytest.raises(ValidationError, match="hourly condition"):
        Analysis.model_validate(analysis.model_dump() | {"series": "retrofit"})


def test_specification_refuses_ambiguous_inputs(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("analyses:\n  foo: {}\n  foo: {}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        ScoringSuite.from_yaml(path)
    with pytest.raises(ValidationError, match="weighting"):
        Analysis(series="condition", quantity="hourly", weighting=["equal_dwelling"])
    with pytest.raises(ValidationError, match="peak_change"):
        Analysis(series="condition", quantity="peak_change", weighting=["equal_dwelling"])


def test_dwelling_quantiles_histogram_and_location_parity(predictions, tmp_path):
    analysis = Analysis(
        name="electricity",
        series="condition",
        quantity="hourly",
        targets=["net_electricity"],
        weighting=["equal_hour", "equal_climate_zone"],
        metrics=["mae", "r2"],
        distribution=Distribution(
            quantiles=[0, 0.3, 0.5, 0.75, 1], histogram=Histogram(minimum=2, maximum=7, bins=5)
        ),
    )
    out = score(predictions, analyses=[analysis])
    q, h = out.quantiles, out.histograms
    assert q is not None and h is not None
    # The pooled reference varies between dwellings, but each individual year is constant.
    assert out.scores.r2.notna().all()
    undefined = q.loc[q.metric == "r2"]
    assert undefined.n_undefined.eq(14).all() and undefined.value.isna().all()
    assert h.loc[h.metric == "r2", "mass"].isna().all()
    assert h.loc[h.metric == "r2", "count"].eq(0).all()
    # Six current series with errors 1, 2, 3 and eight future series with errors 7, 9.
    for weighting, p30, mass in (
        ("equal_dwelling", 2, [1 / 6, 1 / 6, 1 / 6, 0, 0, 0.25, 0.25]),
        ("equal_climate_zone", 3, [0.125, 0.125, 0.25, 0, 0, 0.25, 0.25]),
    ):
        pct = q.loc[(q.metric == "mae") & (q.weighting == weighting)].sort_values("quantile")
        np.testing.assert_allclose(pct.value, [1, p30, 3, 7, 9])
        np.testing.assert_allclose(pct.current_weight, 0.5)
        bins = h.loc[(h.metric == "mae") & (h.weighting == weighting)].sort_values("bin_index")
        assert list(bins.bin_kind) == ["underflow", *(["regular"] * 5), "overflow"]
        np.testing.assert_array_equal(bins["count"], [2, 2, 2, 0, 0, 4, 4])
        np.testing.assert_allclose(bins.mass, mass)
    _write(tmp_path / "together", [4, 3, 2, 1])
    single = score(PredictionCollection.open(tmp_path / "together"), analyses=[analysis])
    pd.testing.assert_frame_equal(q, single.quantiles)
    pd.testing.assert_frame_equal(h, single.histograms)


def test_undefined_r2_reweights_only_defined_dwelling_years(predictions):
    analysis = Analysis(
        name="propane",
        series="condition",
        quantity="hourly",
        targets=["propane"],
        weighting=["equal_hour", "equal_climate_zone"],
        distribution=Distribution(
            quantiles=[0, 0.5, 1], histogram=Histogram(minimum=0, maximum=1, bins=2)
        ),
    )
    out = score(predictions, analyses=[analysis])
    q, h = out.quantiles, out.histograms
    assert q is not None and h is not None
    assert q.loc[q.metric != "r2", "n_defined"].eq(14).all()
    assert q.loc[q.metric == "r2", "n_defined"].eq(9).all()
    # Dwelling 1 contributes one current and two future years, half of each period's
    # defined dwellings. Its negative R² therefore accounts for half the total mass.
    for weighting in ("equal_dwelling", "equal_climate_zone"):
        pct = q.loc[(q.metric == "r2") & (q.weighting == weighting)].sort_values("quantile")
        np.testing.assert_allclose(pct.value, [-3, -3, 1])
        bins = h.loc[(h.metric == "r2") & (h.weighting == weighting)].sort_values("bin_index")
        np.testing.assert_array_equal(bins["count"], [3, 4, 2, 0])
        np.testing.assert_allclose(bins.mass, [0.5, 0.25, 0.25, 0])


def test_dwelling_year_distribution_requires_hourly_series():
    with pytest.raises(ValidationError, match="hourly"):
        Analysis(
            series="condition",
            quantity="annual",
            weighting=["equal_dwelling"],
            distribution=Distribution(quantiles=[0.5]),
        )


@pytest.mark.parametrize("levels", [[0.5, 0.5], [0.9, 0.1], [-0.1], [1.01], []])
def test_invalid_distribution_levels(levels):
    with pytest.raises(ValidationError):
        Distribution(quantiles=levels)


def test_distribution_export_and_replay(predictions, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="distribution analysis"):
        score(predictions, save_observations=True)
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        """analyses:
  paired:
    series: retrofit
    quantity: hourly
    periods: [current]
    targets: [net_electricity]
    metrics: [mae, r2]
    weighting: [equal_hour, equal_climate_zone]
    distribution:
      quantiles: [0.5]
      histogram:
        mae: {minimum: 0, maximum: 1, bins: 2}
"""
    )
    dest = tmp_path / "results"
    argv = ["btm", "evaluate", "score", "--predictions", str(predictions.root)]
    argv += ["--suite", str(suite), "--output", str(dest), "--save-observations", "--csv"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    files = json.loads((dest / "manifest.json").read_bytes())["outputs"]
    assert "observations.parquet" in files and "observations.csv" not in files
    assert "csv/paired.quantiles.csv" in files and "csv/paired.histograms.csv" in files
    obs = pd.read_parquet(dest / "observations.parquet").sort_values("building_id")
    assert obs.building_id.tolist() == [1, 2, 3]
    assert obs.construction_amy_id.tolist() == ["north", "north", "south"]
    assert obs.upgrade.isna().all()
    assert obs.case_id.tolist() == [f"{i}-current-upgraded" for i in (1, 2, 3)]
    assert obs.from_case_id.tolist() == [f"{i}-current-baseline" for i in (1, 2, 3)]
    assert obs.n_valid.eq(8760).all() and obs.mae.eq(0).all()
    assert obs[["r2", "bias", "rmse"]].isna().to_numpy().all()
    result = score(predictions, suite=ScoringSuite.from_yaml(dest / "specification.yaml"))
    assert result.observations is None
    assert result.histograms is not None and result.histograms.metric.eq("mae").all()
    pd.testing.assert_frame_equal(result.histograms, pd.read_parquet(dest / "histograms.parquet"))
    pd.testing.assert_frame_equal(result.quantiles, pd.read_parquet(dest / "quantiles.parquet"))
