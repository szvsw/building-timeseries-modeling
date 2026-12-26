"""Heat exposure and elapsed windows on the recorded replay clock."""

import numpy as np
import pytest

from building_timeseries_modeling.scoring.heat import (
    Exposure,
    cooling_interruption,
    exposure,
    interruption_onset,
)


def test_strict_exposure_and_contiguous_hours():
    values = [31.5, 30, 30.125, 31, 32, 33]
    assert exposure(values, 30) == Exposure(5, 7.625, 4, 33)
    assert exposure(values, 33) == Exposure(0, 0, 0, 33)
    # Rank-selected dates may arrive out of order. Omitted hours break a run.
    assert exposure(values, 30, hours=[5, 0, 3, 2]) == Exposure(4, 5.625, 2, 33)


def test_missing_and_invalid_hours_do_not_become_zero_exposure():
    values = [32, np.nan, 33]
    assert exposure(values, 30, hours=[0, 2]) == Exposure(2, 5, 1, 33)
    for hours in (None, [], [1], [-1], [3], [2, 2], [1.5]):
        with pytest.raises(ValueError):
            exposure(values, 30, hours=hours)
    with pytest.raises(ValueError):
        exposure([33], np.nan)
    with pytest.raises(ValueError):
        exposure(np.ma.array([33, 29], mask=[False, True]), 30)


def test_interruption_uses_inclusive_civil_dates_for_equipped_homes():
    assert not cooling_interruption("absent", "Jul 1 - Jul 3", True).size
    assert not cooling_interruption("disabled_all_year", "Jan 1 - Dec 31", True).size
    assert not cooling_interruption("equipped", "Never", True).size
    for period, start, length in [
        ("Mar 11 - Mar 11", 69 * 24, 23),
        ("Jul 1 - Jul 3", 181 * 24 - 1, 72),
        # The replay shifts all standard hours of Nov 4, repeating midnight on Nov 5.
        ("Nov 4 - Nov 4", 307 * 24 - 1, 24),
        ("Nov 5 - Nov 5", 308 * 24 - 1, 25),
    ]:
        hours = cooling_interruption("equipped", period, True)
        np.testing.assert_array_equal(hours, start + np.arange(length))
    standard = cooling_interruption("equipped", "Jul 1 - Jul 3", False)
    np.testing.assert_array_equal(standard, 181 * 24 + np.arange(72))


def test_onset_requires_reference_delivery_before_and_none_during_entire_gap():
    gap = cooling_interruption("equipped", "Nov 3 - Nov 5", True)
    cooling = np.zeros(8760)
    cooling[gap[0] - 25] = 1
    assert interruption_onset(gap, cooling).reason == "no_prior_cooling"
    cooling[gap[0] - 24] = 1
    onset = interruption_onset(gap, cooling)
    assert onset.eligible and gap.size == 73
    np.testing.assert_array_equal(onset.hours, gap[:72])
    cooling[gap[-1]] = 0.001
    assert interruption_onset(gap, cooling).reason == "cooling_in_gap"
    cooling[gap[-1]] = np.nan
    assert interruption_onset(gap, cooling).reason == "incomplete_cooling"
    cooling[gap[-1]] = 0
    cooling[gap[0] - 1] = np.nan
    assert interruption_onset(gap, cooling).reason == "incomplete_cooling"


def test_prior_cooling_hours_select_exact_preceding_interval():
    gap = np.arange(36, 108)
    cooling = np.zeros(8760)
    cooling[0] = 1
    assert interruption_onset(gap, cooling).reason == "no_prior_cooling"
    assert interruption_onset(gap, cooling, prior_cooling_hours=36).eligible
    assert interruption_onset(gap, cooling, prior_cooling_hours=37).reason == "year_boundary"


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_reject_invalid_prior_interval(invalid):
    with pytest.raises(ValueError, match="prior_cooling_hours"):
        interruption_onset(np.arange(36, 108), np.zeros(8760), prior_cooling_hours=invalid)


def test_onset_and_runs_never_wrap_the_year():
    gap = cooling_interruption("equipped", "Dec 29 - Jan 2", False)
    np.testing.assert_array_equal(gap, np.arange(8760 - 72, 8760 + 48) % 8760)
    assert exposure(np.full(8760, 32), 30, hours=gap) == Exposure(120, 240, 72, 32)
    cooling = np.zeros(8760)
    cooling[gap[0] - 1] = 1
    np.testing.assert_array_equal(interruption_onset(gap, cooling).hours, gap[:72])
    assert interruption_onset(gap, cooling, 73).reason == "year_boundary"
    assert interruption_onset(np.arange(72), cooling).reason == "year_boundary"
    assert interruption_onset([], cooling).reason == "no_event"
    short = cooling_interruption("equipped", "Mar 9 - Mar 11", True)
    assert interruption_onset(short, cooling).reason == "too_short"
    with pytest.raises(ValueError, match="continuous"):
        interruption_onset(np.sort(gap), cooling)
