"""Independent checks of exposure ranking and cohorts for local hourly outputs."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from building_timeseries_modeling.scoring.exposure import ExposureSuite, reduce_exposure
from building_timeseries_modeling.scoring.screening import screening


def _suite() -> ExposureSuite:
    return ExposureSuite.model_validate(
        {
            "configurations": [{"model": "FF", "variant": "continuous"}],
            "recall_targets": [0.65],
            "analyses": {
                key: {
                    "population": "absent" if key == "annual" else None,
                    "thresholds_c": [35],
                    "rules": {"longest_run_hours": {"violations": [5], "curves": [5]}},
                }
                for key in ("first_24h", "first_168h", "annual")
            },
        }
    )


def _cases():
    # Two sites. Home 1 also contributes to another period. Homes 5 and 6
    # represent an installed system with a year-round outage and no system.
    panel = pd.DataFrame(
        dict(
            case_id=list("abcdefg"),
            building_id=[1, 2, 3, 4, 1, 5, 6],
            construction_amy_id=list("aabbabb"),
            period=["current"] * 4 + ["late", "current", "current"],
            state_kind="baseline",
        )
    ).set_index("case_id")
    rows = []
    for case, y, p, length in zip(
        panel.index,
        [5, 0, 5, 5, 5, 0, 0],
        [7, 6, 5, 4, 5, 0, 0],
        [168, 168, 168, 24, 168, 0, 0],
        strict=True,
    ):
        kind = {"f": "disabled_all_year", "g": "absent"}.get(case, "equipped")
        for hours, key in [(24, "first_24h"), (168, "first_168h"), (8760, "annual")]:
            complete = hours <= length or key == "annual"
            rows.append(
                dict(
                    short_name="FF",
                    variant="continuous",
                    case_id=case,
                    query=key,
                    threshold_c=35,
                    direction="above",
                    status="complete" if complete else "no_event",
                    eligibility="eligible" if complete else ("too_short" if length else "no_event"),
                    cooling_availability=kind,
                    scheduled_hours=length,
                    n_hours=hours if complete else 0,
                    reference_max_c=36,
                    prediction_max_c=36,
                    reference_hours_above=y,
                    prediction_hours_above=p,
                    reference_degree_hours=y,
                    prediction_degree_hours=p,
                    reference_longest_run_hours=y,
                    prediction_longest_run_hours=p,
                )
            )
    return panel, pd.DataFrame(rows)


def _sites(folder, panel, rows, **window_settings):
    paths = []
    settings = dict(
        operation="temperature_windows",
        thresholds_c=[35],
        queries=[],
        longest_run="reference_longest_run_hours" in rows,
        onset_hours=[24, 168] if "scheduled_hours" in rows else [],
        **window_settings,
    )
    for name, members in panel.groupby("construction_amy_id"):
        site = folder / str(name)
        paths.append(site)
        site.mkdir()
        cases = pd.DataFrame(members).reset_index()
        cases.to_parquet(site / "membership.parquet", index=False)
        groups = cases.groupby(["period", "state_kind"], as_index=False).agg(
            n_eligible=("case_id", "size")
        )
        groups.to_parquet(site / "coverage.parquet", index=False)
        rows.loc[rows.case_id.isin(members.index)].to_parquet(
            site / "temperature.parquet", index=False
        )
        (site / "specification.yaml").write_text(
            yaml.safe_dump({"analyses": {"temperature": settings}})
        )
        record = dict(
            reference_sha256="a" * 64,
            reference_view="audited",
            configurations=[
                dict(short_name="FF", variant="continuous", checkpoint_sha256="b" * 64)
            ],
            location=name,
            cases=len(members),
            outputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in site.iterdir()},
        )
        (site / "manifest.json").write_text(json.dumps(record))
    return paths


def test_pool_locations_before_ranking_and_retain_distinct_support(tmp_path):
    sites = _sites(tmp_path, *_cases())
    output = tmp_path / "result"
    suite = _suite()
    report = reduce_exposure(sites, output, suite)
    assert "best_at_recall.parquet" not in report["outputs"]
    assert not (output / "best_at_recall.parquet").exists()
    pools = pd.read_parquet(output / "pools.parquet")
    totals = pools.loc[pools.period.eq("all")].set_index("query")
    assert totals.n_cases.to_dict() == {"first_24h": 5, "first_168h": 4, "annual": 1}
    assert totals.n_dwellings.to_dict() == {"first_24h": 4, "first_168h": 3, "annual": 1}

    def read(name):
        table = pd.read_parquet(output / f"{name}.parquet")
        return table.loc[table["query"].eq("first_24h")]

    matched = read("matched")
    current = matched.loc[matched.period.eq("current")].iloc[0]
    assert current.average_precision == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)
    assert current.roc_auc == pytest.approx(1 / 3)
    assert (current.n, current.tp, current.fp, current.fn) == (4, 2, 1, 1)
    late = matched.loc[matched.period.eq("late")].iloc[0]
    assert pd.isna(late.average_precision) and pd.isna(late.roc_auc)
    # Under the same recall floor, maximizing F1 or precision flags more homes here.
    fewest = read("recall")
    assert fewest.loc[fewest.period.eq("current")].iloc[0].decision == 5
    extra = tmp_path / "extra"
    suite.best_at_recall = True
    expanded = reduce_exposure(sites, extra, suite)
    for name, details in report["outputs"].items():
        assert expanded["outputs"][name] == details
    best = pd.read_parquet(extra / "best_at_recall.parquet")
    best = best.loc[best["query"].eq("first_24h")]
    assert best.loc[best.period.eq("current")].decision.tolist() == [4, 4]


@pytest.mark.parametrize("minimum", [12, 24])
def test_whole_outage_uses_recorded_minimum(tmp_path, minimum):
    panel, rows = _cases()
    rows = rows.loc[rows["query"].eq("first_24h")].copy()
    rows["query"] = "active_outage"
    rows.loc[rows.case_id.eq("d"), "scheduled_hours"] = 12
    rows["n_hours"] = rows.scheduled_hours
    sites = _sites(tmp_path, panel, rows, minimum_outage_hours=minimum)
    suite = _suite()
    suite.analyses = {"active_outage": suite.analyses["first_24h"]}
    output = tmp_path / "result"
    if minimum == 24:
        with pytest.raises(ValueError, match="Invalid complete active interruption"):
            reduce_exposure(sites, output, suite)
    else:
        reduce_exposure(sites, output, suite)
        pools = pd.read_parquet(output / "pools.parquet")
        assert pools.loc[pools.period.eq("all"), "n_cases"].item() == 5


def test_annual_screening_without_interruption_data_or_saved_streaks(tmp_path):
    panel, rows = _cases()
    rows = rows.loc[rows["query"].eq("annual")].drop(
        columns=[
            "eligibility",
            "scheduled_hours",
            "reference_longest_run_hours",
            "prediction_longest_run_hours",
        ]
    )
    sites = _sites(tmp_path, panel, rows)
    options = _suite().model_dump()
    options["analyses"] = {
        "annual": dict(
            population="disabled_all_year",
            thresholds_c=[35],
            rules=dict(hours_above=dict(grid=[0, 1, 1])),
        )
    }
    suite_file = tmp_path / "exposure.yaml"
    suite_file.write_text(yaml.safe_dump(options))
    output = tmp_path / "result"
    reduce_exposure(sites, output, ExposureSuite.from_yaml(suite_file))
    matches = pd.read_parquet(output / "matched.parquet")
    assert matches.n.tolist() == [1, 1]
    assert matches.n_positive.tolist() == [0, 0]
    assert pd.read_parquet(output / "curves.parquet").empty


def test_population_is_explicit(tmp_path):
    options = _suite().model_dump()
    options["analyses"]["annual"].pop("population")
    with pytest.raises(ValueError, match="population"):
        ExposureSuite.model_validate(options)
    options["analyses"]["annual"]["population"] = "all"
    sites = _sites(tmp_path, *_cases())
    report = reduce_exposure(sites, tmp_path / "default", ExposureSuite.model_validate(options))
    assert report["library_version"]
    pools = pd.read_parquet(tmp_path / "default" / "pools.parquet")
    assert pools.loc[pools.period.eq("all") & pools["query"].eq("annual"), "n_cases"].item() == 7


def test_duplicate_records_cannot_change_population(tmp_path):
    panel, rows = _cases()
    rows.at[0, "case_id"] = "b"
    sites = _sites(tmp_path, panel, rows)
    with pytest.raises(ValueError, match="Invalid temperature case keys"):
        reduce_exposure(sites, tmp_path / "result", _suite())


@pytest.mark.parametrize("comparator", ["ge", "gt"])
def test_roc_counts_ties_and_single_class_rules(comparator):
    reference = np.array([2, 3, 8, 9, 10])
    scores = np.array([5, 1, 5, 7, 6])
    sweep, _, _ = screening(reference, scores, violations=range(1, 12), comparator=comparator)
    for hours, auc in zip(sweep.violation, sweep.roc_auc, strict=True):
        label = reference >= hours if comparator == "ge" else reference > hours
        positive = scores[label]
        negative = scores[~label]
        if len(positive) and len(negative):
            gaps = positive[:, None] - negative
            assert auc == pytest.approx((gaps > 0).mean() + 0.5 * (gaps == 0).mean())
        else:
            assert np.isnan(auc)
