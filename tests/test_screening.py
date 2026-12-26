"""Numerical checks for paired reconstruction and fixed-label screening."""

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.scoring.screening import (
    operating_point,
    reconstruction,
    screening,
)


def test_reconstruction_uses_all_pairs_and_preserves_fractional_values():
    result = reconstruction([0, 1, 2], [0.5, 1.25, 1])
    assert result == pytest.approx(
        dict(
            n=3,
            mae=1.75 / 3,
            rmse=np.sqrt(1.3125 / 3),
            bias=-0.25 / 3,
            r2=1 - 1.3125 / 2,
            reference_mean=1,
            prediction_mean=2.75 / 3,
        )
    )
    assert reconstruction([0.1] * 3, [0, 1, 2])["r2"] is None


def test_strict_screening_groups_ties_and_can_flag_zero_scores():
    y, p = [0, 2, 2, 1, 3], [3, 2, 2, 2, 0]
    matched, high, curve = screening(
        y, p, violations=[1, 2], recall_targets=[0.5, 2 / 3, 0.9], curve_violations=[1]
    )
    first = matched.iloc[0]
    assert (first.tp, first.fp, first.fn, first.tn) == (2, 2, 1, 0)
    assert (first.prevalence, first.precision, first.recall, first.f1) == (3 / 5, 0.5, 2 / 3, 4 / 7)
    assert first.average_precision == pytest.approx((2 * 0.5 + 3 / 5) / 3)
    assert matched.iloc[1].average_precision == pytest.approx(1 / 5)
    assert curve.decision.tolist() == [3, 2, 0, -np.inf]
    assert curve.n_positive.tolist() == [3] * 4
    assert curve.tp.tolist() == [0, 0, 2, 3]
    assert pd.isna(curve.iloc[0].precision)
    assert high.decision.tolist()[:3] == [0, 0, -np.inf]
    assert high.flagged_fraction.tolist()[:3] == [4 / 5, 4 / 5, 1]
    assert high.recall.tolist()[:3] == [2 / 3, 2 / 3, 1]
    for _, row in high.iterrows():
        point = operating_point(y, p, violation=row.violation, decision=row.decision)
        assert point["precision"] == row.precision
        assert point["recall"] == row.recall


def test_inclusive_duration_and_custom_decision_use_exact_boundaries():
    y, p = [0, 1, 2, 3], [2, 1.9999, 2, 0]
    matched, high, curve = screening(
        y, p, violations=[2], comparator="ge", recall_targets=[0.5, 1], curve_violations=[2]
    )
    row = matched.iloc[0]
    assert (row.tp, row.fp, row.fn, row.tn) == (1, 1, 1, 1)
    assert curve.decision.tolist() == [np.inf, 2, 1.9999, 0]
    assert high.decision.tolist() == [2, 0]
    point = operating_point(y, p, violation=2, decision=1.9999, comparator="ge")
    assert point["recall"] == 0.5 and point["precision"] == 1 / 3


def test_absent_classes_leave_undefined_metrics_missing():
    matched, high, curve = screening([1, 1], [0, 0], violations=[0, 1], recall_targets=[0.95])
    assert curve.empty and matched.average_precision.isna().all()
    assert matched.precision.isna().all()
    assert matched.iloc[0].f1 == 0 and pd.isna(matched.iloc[1].f1)
    assert high.iloc[0].recall == 1 and high.iloc[0].decision == -np.inf
    assert high.iloc[1].n_positive == 0 and pd.isna(high.iloc[1].decision)
    assert pd.isna(high.iloc[1].recall)


@pytest.mark.parametrize(
    ("y", "p"),
    [([], []), ([1], [1, 2]), ([[1]], [[1]]), ([np.nan], [0]), ([0], [np.inf])],
)
def test_invalid_pairs_are_rejected(y, p):
    with pytest.raises(ValueError):
        reconstruction(y, p)
    with pytest.raises(ValueError):
        screening(y, p, violations=[0])
