"""Hand calculations for annual summaries and matched counterfactuals."""

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.inference.statistics import summarize_years


def panel():
    # A full panel and a second dwelling with only two current years.
    data = []
    for home in ("a", "b"):
        for period in ("current", "mid", "late") if home == "a" else ("current",):
            for state in ("baseline", "upgraded"):
                data.append(
                    dict(
                        case_id=f"{home}-{period}-{state}",
                        building_id=home,
                        current_pair_id=f"pair-{home}",
                        period=period,
                        state_kind=state,
                        construction_amy_id="north",
                        operating_weather_id=f"{home}-{period}",
                        physical_state_hash=f"{home}-{state}",
                        projection_id=None if period == "current" else f"future-{home}",
                    )
                )
    return pd.DataFrame(data).set_index("case_id").convert_dtypes(dtype_backend="pyarrow")


def test_differences_are_directional_and_match_both_masks():
    cases = panel()
    baseline = np.arange(8760, dtype=np.float32)[None, :, None]
    y = np.broadcast_to(baseline, (len(cases), 8760, 7)).copy()
    y += np.arange(len(cases), dtype=np.float32)[:, None, None]
    p = y.copy()
    p[1::2] -= 3
    p[2] += 10
    ok = np.ones_like(y, dtype=bool)
    ok[0, 1, 0] = ok[1, -1, 0] = False
    y[~ok] = np.nan
    inferred = np.zeros_like(ok)
    inferred[0, :, 1] = True
    y[inferred] = 0
    shuffled = [2, 7, 1, 6, 5, 4, 3, 0]
    result = summarize_years(
        cases.iloc[shuffled],
        y[shuffled],
        p[shuffled],
        ok[shuffled],
        inferred_zero=inferred[shuffled],
    )
    power = result.loc[result.target == "net_electricity"]
    assert power.kind.value_counts().to_dict() == dict(annual=8, retrofit=4, climate=4, combined=2)
    home = power.loc[power.from_case_id.eq("a-current-baseline")].set_index("case_id")
    assert home.at["a-current-upgraded", "n_valid"] == 8758
    assert home.at["a-current-upgraded", "reference_sum"] == 8758
    assert home.at["a-current-upgraded", "prediction_sum"] == -2 * 8758
    assert home.at["a-mid-baseline", "reference_sum"] == 2 * 8759
    assert home.at["a-mid-baseline", "absolute_error_sum"] == 10 * 8759
    assert home.at["a-late-upgraded", "prediction_sum"] == 2 * 8759
    assert home.at["a-late-upgraded", "reference_m2"] == 0
    assert result.loc[result.uses_inferred_zero, "target"].unique().tolist() == [
        "delivered_heating"
    ]
    assert result.uses_inferred_zero.sum() == len(home) + 1
    # Annual results must agree alone and in a mixed batch with paired differences.
    single = summarize_years(cases.iloc[:1], y[:1], p[:1], ok[:1], inferred_zero=inferred[:1])
    source = result.loc[result.kind.eq("annual") & result.case_id.eq("a-current-baseline")]
    pd.testing.assert_frame_equal(single, source.reset_index(drop=True), check_exact=True)


def test_masked_percentiles_peak_ties_and_constant_references():
    cases = panel().iloc[:1].drop(columns=["projection_id"])
    y = np.zeros((1, 8760, 7), dtype=float)
    p = np.zeros_like(y)
    ok = np.ones_like(y, dtype=bool)
    ok[:, :, 0:2] = False
    ok[0, 1:5, 0] = True
    y[0, 1:5, 0] = [5.0, -2.0, 1.0, 5.0]
    p[0, :5, 0] = [12345.0, 1.0, 3.0, 4.0, 4.0]
    y[0, :, 2] = 0.1
    rows = summarize_years(cases, y, p, ok)
    assert rows.n_valid[0] == 4 and rows.n_valid[1] == 0
    assert rows.reference_max_hour[0] == 2 and rows.prediction_max_hour[0] == 4
    assert rows.reference_at_prediction_max[0] == 1 and rows.prediction_at_reference_max[0] == 1
    assert rows.reference_p05[0] == np.float32(np.percentile(y[0, 1:5, 0], 5))
    assert rows.absolute_error_p99[0] == np.float32(np.percentile([4.0, 5.0, 3.0, 1.0], 99))
    assert pd.isna(rows.reference_min_hour[1]) and np.isnan(rows.squared_error_sum[1])
    assert np.isnan(rows.prediction_p50[1])
    assert rows.reference_m2[2] == 0
    assert p[0, 0, 0] == 12345.0


@pytest.mark.parametrize(
    ("index", "field"),
    [
        (1, "operating_weather_id"),
        (4, "physical_state_hash"),
        (3, "projection_id"),
        (2, "current_pair_id"),
    ],
)
def test_reject_incompatible_pairs(index, field):
    cases = panel()
    cases.loc[cases.index[index], field] = "unrelated"
    y = np.zeros((len(cases), 8760, 7), dtype=np.float32)
    with pytest.raises(ValueError, match=r"Inconsistent|Unmatched"):
        summarize_years(cases, y, y, y == 0)
