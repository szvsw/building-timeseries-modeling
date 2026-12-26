"""Unweighted reconstruction and screening of paired scalar building outcomes."""

from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

type Comparator = Literal["gt", "ge"]


def _paired(reference: ArrayLike, prediction: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    if np.ma.is_masked(reference) or np.ma.is_masked(prediction):
        raise ValueError("Masked values in reference or prediction")
    y = np.asarray(reference, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("Expected equal, nonempty one-dimensional reference and prediction arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Reference and prediction must be finite")
    return y, p


def reconstruction(reference: ArrayLike, prediction: ArrayLike) -> dict[str, int | float | None]:
    """Compare paired, finite vectors in their original units, with equal weight per pair.

    Bias is mean prediction minus reference. R² is undefined (None) for a
    constant reference. All inputs are aligned by position and reduced in float64.
    """
    y, p = _paired(reference, prediction)
    error = p - y
    mse = float(np.mean(error**2))
    variance = float(np.var(y - y[0]))
    return dict(
        n=len(y),
        mae=float(np.mean(np.abs(error))),
        rmse=float(np.sqrt(mse)),
        bias=float(error.mean()),
        r2=1 - mse / variance if variance else None,
        reference_mean=float(y.mean()),
        prediction_mean=float(p.mean()),
    )


def _comparison(comparator: Comparator):
    if comparator == "gt":
        return np.greater
    if comparator == "ge":
        return np.greater_equal
    raise ValueError("Expected comparator 'gt' or 'ge'")


def _point(
    violation: float,
    decision: float | np.ndarray,
    n: int,
    positives: int,
    flagged: int | float | np.ndarray,
    tp: int | float | np.ndarray,
):
    """Compute one point or an entire curve. Zero denominators give NaN."""
    with np.errstate(invalid="ignore"):
        return dict(
            violation=violation,
            decision=decision,
            n=n,
            n_positive=positives,
            prevalence=positives / n,
            tp=tp,
            fp=flagged - tp,
            fn=positives - tp,
            tn=n - positives - (flagged - tp),
            precision=np.divide(tp, flagged),
            recall=np.divide(tp, positives),
            f1=np.divide(2 * tp, positives + flagged),
            flagged_fraction=flagged / n,
        )


def operating_point(
    reference: ArrayLike,
    prediction: ArrayLike,
    *,
    violation: float,
    decision: float,
    comparator: Comparator = "gt",
) -> dict[str, int | float]:
    """Score a fixed decision on finite, positionally paired reference and prediction vectors.

    For ``gt``, a positive has reference > violation and a flag has prediction > decision.
    For ``ge``, both comparisons include equality. A decision of negative infinity flags
    everyone and positive infinity flags nobody. Undefined rates are NaN.
    """
    y, p = _paired(reference, prediction)
    compare = _comparison(comparator)
    if not np.isfinite(violation) or np.isnan(decision):
        raise ValueError("Expected finite violation and a non-NaN decision")
    positives, flagged = compare(y, violation), compare(p, decision)
    point = _point(
        violation,
        decision,
        len(y),
        int(positives.sum()),
        int(flagged.sum()),
        int((positives & flagged).sum()),
    )
    return {name: np.asarray(value).item() for name, value in point.items()}


def screening(
    reference: ArrayLike,
    prediction: ArrayLike,
    *,
    violations: Iterable[float],
    recall_targets: Iterable[float] = (0.9, 0.95, 0.99),
    comparator: Comparator = "gt",
    curve_violations: Iterable[float] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate matched decisions, recall targets and selected precision-recall curves.

    Provide two finite vectors with one scalar per case, aligned by position.
    Each violation fixes the positive class throughout a sweep. Both reference
    and prediction use strict > (``gt``) or inclusive >= (``ge``), as in
    `operating_point`. No predictions are rounded or ties split.

    The first table uses decision = violation. Average precision sums precision
    times the increase in recall at each group of tied predictions. ROC AUC gives
    each positive-negative pair one point for correct order and half for a tie,
    averaged over pairs. Both scores are NaN if either class is absent. Rates with
    zero denominators are NaN.

    The second table selects the fewest flags meeting each recall target in (0, 1].
    With no positives the decision and its metrics are missing. These decisions
    describe the supplied sample and can be evaluated separately on another one.

    The third table traces each requested curve from no flags to all flags.
    Decisions are distinct predictions in descending order, including zero when
    observed. Strict > adds -inf to include the lowest score, and >= adds +inf
    to exclude the highest. The second table uses the same decisions.
    """
    y, p = _paired(reference, prediction)
    compare = _comparison(comparator)
    levels = np.asarray(tuple(violations), dtype=np.float64)
    targets = np.asarray(tuple(recall_targets), dtype=np.float64)
    curves = set(curve_violations)
    if levels.ndim != 1 or not levels.size or not np.isfinite(levels).all():
        raise ValueError("Provide at least one finite violation threshold")
    if targets.ndim != 1 or not ((targets > 0) & (targets <= 1)).all():
        raise ValueError("Recall targets must lie in (0, 1]")
    if not curves.issubset(levels):
        raise ValueError("curve_violations must be a subset of violations")

    # Sort once. Every possible flag set ends at a boundary between tied scores.
    order = np.argsort(p)[::-1]
    y, p = y[order], p[order]
    n = len(y)
    flagged = np.r_[0, np.flatnonzero(p[1:] != p[:-1]) + 1, n]
    scores = p[flagged[:-1]]
    if comparator == "gt":
        decisions = np.r_[scores, -np.inf]
        matched_indices = np.searchsorted(-scores, -levels, side="left")
    else:
        decisions = np.r_[np.inf, scores]
        matched_indices = np.searchsorted(-scores, -levels, side="right")

    matched, selected, traces = [], [], []
    for level, i in zip(levels, matched_indices, strict=True):
        tp = np.r_[0, np.cumsum(compare(y, level))[flagged[1:] - 1]]
        positives = int(tp[-1])
        point = _point(level, level, n, positives, flagged[i], tp[i])
        ap = auc = np.nan
        if 0 < positives < n:
            ap = np.sum(np.diff(tp) * (tp[1:] / flagged[1:])) / positives
            # Each newly flagged negative ranks below all earlier positives.
            # The trapezoid gives half credit to positives in the same score group.
            fp = flagged - tp
            auc = np.trapezoid(tp.astype(float), fp) / (positives * (n - positives))
        matched.append(dict(**point, average_precision=ap, roc_auc=auc))
        if positives:
            indices = np.searchsorted(tp / positives, targets)
            for target, j in zip(targets, indices, strict=True):
                row = _point(level, decisions[j], n, positives, flagged[j], tp[j])
                selected.append(dict(**row, recall_target=target))
        else:
            row = _point(level, np.nan, n, positives, np.nan, np.nan)
            selected.extend(dict(**row, recall_target=target) for target in targets)
        if level in curves:
            traces.append(pd.DataFrame(_point(level, decisions, n, positives, flagged, tp)))

    columns = pd.Index([key for key in matched[0] if key not in ("average_precision", "roc_auc")])
    return (
        pd.DataFrame(matched),
        pd.DataFrame(selected, columns=columns.insert(len(columns), "recall_target")),
        pd.concat(traces, ignore_index=True) if traces else pd.DataFrame(columns=columns),
    )
