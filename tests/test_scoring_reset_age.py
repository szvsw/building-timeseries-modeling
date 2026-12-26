"""Analytic checks of the annual reset origin, partial cycles and pooled moments."""

import numpy as np
import pandas as pd
import pytest

from building_timeseries_modeling.scoring import Configuration
from building_timeseries_modeling.scoring.hourly.inputs import HourlyBatch
from building_timeseries_modeling.scoring.hourly.reset_age import (
    ResetAgeAccumulator,
    merge_reset_age,
)


def _batch(x, error, variant, zones):
    cases = pd.DataFrame(
        dict(construction_amy_id="site", climate_zone=zones, period="mid", state_kind="baseline")
    )
    cfg = Configuration("h24-gru-encoders-heads", "GRU-EH-24-L", variant)
    return HourlyBatch(cfg, cases, x, x + error, np.isfinite(x))


@pytest.mark.parametrize(("cadence", "partial"), [(25, 10), (101, 74)])
def test_real_cadence_and_partial_year(cadence, partial):
    hour = np.arange(8760)
    y = (hour[:, None] % 24 + np.arange(7))[None, ...].astype(float)
    err = (hour[:, None] % 17 - np.arange(7))[None, ...]
    acc = ResetAgeAccumulator()
    acc.add(_batch(y, err, "continuous", ["7B"]))
    acc.add(_batch(y, err, f"reset-{cadence}h", ["7B"]))
    table = acc.frame()
    assert len(table) == 2 * cadence * 7
    assert table.n_possible.sum() == table.n_valid.sum() == 8760 * 7
    data = table.loc[table.target.eq("indoor_temperature")]
    initial = data.loc[data.phase.eq("initial")]
    np.testing.assert_array_equal(initial.n_valid, 1)
    np.testing.assert_array_equal(initial.bias, err[0, :cadence, 3])
    assert initial.r2.isna().all()

    later = data.loc[data.phase.eq("subsequent")]
    for row in later.itertuples():
        selected = slice(cadence + row.age_hours, None, cadence)
        ref, error = y[0, selected, 3], err[0, selected, 3]
        assert row.n_valid == 8760 // cadence - 1 + (row.age_hours < partial)
        assert row.mae == pytest.approx(np.mean(np.abs(error)))
        assert row.rmse == pytest.approx(np.sqrt(np.mean(error**2)))
        assert row.bias == pytest.approx(np.mean(error))
        assert row.r2 == pytest.approx(1 - np.mean(error**2) / np.var(ref))


def test_masks_and_recombining_constant_references():
    # A constant reference at each site need not be constant after pooling.
    y = np.zeros((2, 8, 7))
    y[1] = 4.0
    y[:, :, 1] = 0.1
    y[0, :, 2] = np.nan
    y[:, 3:, 4] = np.nan
    e = np.array([1.0, -2.0])[:, None, None]
    together, pieces, by_zone = [ResetAgeAccumulator() for _ in range(3)]
    together.add(_batch(y, e, "reset-3h", ["7B", "7B"]))
    for i in range(2):
        pieces.add(_batch(y[i : i + 1], e[i : i + 1], "reset-3h", ["7B"]))
    by_zone.add(_batch(y, e, "reset-3h", ["7B", "4A"]))
    direct = together.frame()
    pd.testing.assert_frame_equal(direct, pieces.frame())
    zonal = by_zone.frame()
    assert zonal.r2.isna().all()
    both = merge_reset_age(zonal)
    key = ["phase", "age_hours", "target"]
    pd.testing.assert_frame_equal(
        both.set_index(key).sort_index(),
        direct[both.columns].set_index(key).sort_index(),
    )
    cell = both.loc[both.phase.eq("subsequent") & both.age_hours.eq(0)].set_index("target")
    assert cell.loc["net_electricity", "r2"] == pytest.approx(1 - 2.5 / 4)
    assert cell.loc["delivered_cooling", "n_valid"] == 2
    assert cell.loc["natural_gas", "n_possible"] == 4
    assert cell.loc["natural_gas", "n_valid"] == 0
    assert np.isnan(cell.loc["natural_gas", "mae"])


def test_continuous_controls_share_clocks_without_pooling_variants():
    # Vary the error with hour to detect a shifted clock, including the last partial cycle.
    y = np.zeros((1, 8760, 7))
    err = np.arange(8760, dtype=float)[None, :, None]
    acc = ResetAgeAccumulator(control_cadences=(25, 101))
    gru = _batch(y, err, "continuous", ["7B"])
    ff = Configuration("h24-ff-encoders-heads", "FF-EH-24-L", "continuous")
    acc.add(gru)
    acc.add(HourlyBatch(ff, gru.cases, y, y - err, gru.valid))
    for cadence in (25, 101):
        acc.add(_batch(y, 2 * err, f"reset-{cadence}h", ["7B"]))

    result = merge_reset_age(acc.frame())
    rows = result.loc[result.target.eq("net_electricity")]
    by = ["short_name", "variant", "reset_every_hours"]
    groups = rows.groupby(by, observed=True)
    assert groups.ngroups == 6
    assert groups.n_valid.sum().eq(8760).all()
    for cadence in (25, 101):
        for model, variant, scale in (
            ("FF-EH-24-L", "continuous", -1),
            ("GRU-EH-24-L", "continuous", 1),
            ("GRU-EH-24-L", f"reset-{cadence}h", 2),
        ):
            panel = groups.get_group((model, variant, cadence))
            for phase, selected in panel.groupby("phase", observed=True):
                hours = np.arange(8760)
                use = (hours < cadence) == (phase == "initial")
                counts = np.bincount(hours[use] % cadence)
                sums = np.bincount(hours[use] % cadence, weights=scale * hours[use])
                np.testing.assert_array_equal(selected.sort_values("age_hours").bias, sums / counts)

    with pytest.raises(ValueError, match="distinct"):
        ResetAgeAccumulator(control_cadences=(25, 25))
