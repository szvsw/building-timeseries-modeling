"""Within-cycle accuracy for GRU resets and clock-matched continuous controls."""

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from building_timeseries_modeling.evaluation import HourlyTargets

from .inputs import HourlyBatch
from .metrics import _errors

_CELL = ["construction_amy_id", "climate_zone", "period", "state_kind"]
_MODEL = ["short_name", "variant", "reset_every_hours"]
_AXIS = ["phase", "age_hours", "target", "unit"]
_SUMS = ["n_possible", "n_valid", "absolute_sum", "squared_sum", "signed_sum"]
_WIDTH = len(HourlyTargets.names)


def _scores(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(
        **_errors(
            frame.n_valid.to_numpy(),
            frame.absolute_sum.to_numpy(),
            frame.squared_sum.to_numpy(),
            frame.signed_sum.to_numpy(),
            frame.reference_m2.to_numpy(),
        )
    )


def merge_reset_age(
    frame: pd.DataFrame, *, by: tuple[str, ...] = ("period", "state_kind")
) -> pd.DataFrame:
    """Pool matched hours across disjoint site tables, optionally retaining extra dimensions.

    Always separate model, cadence, initial/subsequent cycles, age and target.
    Sum within-row M2 plus the variation between row means around the pooled mean.
    """
    keys = [*_MODEL, *by, *_AXIS]
    groups = frame.groupby(keys, observed=True, dropna=False)
    result = pd.DataFrame(groups[_SUMS].sum())
    # Use a shared origin so a constant nonzero reference remains exactly constant.
    origin = groups.reference_mean.transform("first")
    shift = (frame.reference_mean - origin).fillna(0)
    delta = frame.assign(offset=shift * frame.n_valid).groupby(
        keys, observed=True, dropna=False
    ).offset.transform("sum") / groups.n_valid.transform("sum").clip(lower=1)
    moments = frame.assign(
        reference_mean=origin + delta,
        reference_m2=frame.reference_m2 + frame.n_valid * (shift - delta) ** 2,
    ).groupby(keys, observed=True, dropna=False)
    result["reference_mean"] = moments.reference_mean.first()
    result["reference_m2"] = moments.reference_m2.sum()
    return _scores(result.reset_index())


def _block(batch: HourlyBatch, rows: np.ndarray, cadence: int) -> pd.DataFrame:
    """Channel is the fastest-moving index. Pack each hour and target into one bin."""
    hours = batch.reference.shape[1]
    h = np.arange(hours)
    # Library rollout resets before hours N, 2N, ... regardless of inference chunks.
    slots = np.where(h < cadence, h, cadence + h % cadence)
    codes = (slots[:, None] * _WIDTH + np.arange(_WIDTH)).ravel()
    possible = np.bincount(codes) * len(rows)
    selected = slice(None) if len(rows) == len(batch.cases) else rows
    valid = batch.valid[selected].ravel()
    y = batch.reference[selected].ravel()
    p = batch.prediction[selected].ravel()
    index = np.tile(codes, len(rows))
    if not valid.all():
        y, p, index = y[valid], p[valid], index[valid]

    def total(values=None):
        return np.bincount(index, weights=values, minlength=len(possible))

    n = total()
    error = p - y
    # Shifting by any member of the bin keeps constant references exactly constant.
    origin = np.zeros(len(n))
    origin[index] = y
    mean = origin + total(y - origin[index]) / np.maximum(n, 1)
    m2 = total((y - mean[index]) ** 2)
    return pd.DataFrame(
        dict(
            n_possible=possible,
            n_valid=n,
            reference_mean=np.where(n, mean, np.nan),
            reference_m2=m2,
            absolute_sum=total(np.abs(error)),
            squared_sum=total(error**2),
            signed_sum=total(error),
        )
    )


@dataclass
class ResetAgeAccumulator:
    """Add hourly batches starting at age zero, keeping the true rollout variant.

    For continuous predictions, reset_every_hours is only a comparison clock.
    Each configured clock groups the same unmodified predictions independently.
    Periodic GRUs always use only their own reset cadence.
    """

    control_cadences: tuple[int, ...] = ()
    _cells: dict[tuple, pd.DataFrame] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if len(set(self.control_cadences)) != len(self.control_cadences) or any(
            n <= 0 for n in self.control_cadences
        ):
            raise ValueError("Expected distinct positive control cadences")

    def add(self, batch: HourlyBatch) -> None:
        config = batch.configuration
        if config.variant == "continuous":
            for cadence in self.control_cadences:
                self._add_at_cadence(batch, cadence)
            return
        match = re.fullmatch(r"reset-([1-9][0-9]*)h", config.variant)
        if not match:
            raise ValueError(f"Unknown reset cadence {config.variant}")
        self._add_at_cadence(batch, int(match[1]))

    def _add_at_cadence(self, batch: HourlyBatch, cadence: int) -> None:
        config = batch.configuration
        for cell, rows in batch.cases.groupby(_CELL, observed=True, dropna=False).indices.items():
            assert isinstance(cell, tuple)
            key = (config.short_name, config.variant, cadence, *cell)
            part = _block(batch, rows, cadence)
            previous = self._cells.get(key)
            if previous is not None:
                # Merge the two blocks' centered sums of squares, retaining between-block spread.
                n, m = previous.n_valid, part.n_valid
                size = (n + m).clip(lower=1)
                delta = (part.reference_mean - previous.reference_mean).fillna(0)
                part["reference_m2"] += previous.reference_m2 + delta**2 * n * m / size
                part["reference_mean"] = (
                    previous.reference_mean.fillna(part.reference_mean) + delta * m / size
                )
                part[_SUMS] += previous[_SUMS]
            self._cells[key] = part

    def frame(self) -> pd.DataFrame:
        if not self._cells:
            raise ValueError("Reset-age analysis requires periodic GRUs or control cadences")
        tables = []
        for key, values in sorted(self._cells.items()):
            cadence = key[2]
            slots = np.arange(len(values)) // _WIDTH
            tables.append(
                values.assign(
                    **dict(zip([*_MODEL, *_CELL], key, strict=True)),
                    phase=np.where(slots < cadence, "initial", "subsequent"),
                    age_hours=slots % cadence,
                    target=np.tile(HourlyTargets.names, len(values) // _WIDTH),
                    unit=np.tile(HourlyTargets.units, len(values) // _WIDTH),
                )
            )
        return _scores(pd.concat(tables, ignore_index=True))
