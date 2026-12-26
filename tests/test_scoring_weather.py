"""Circular event selection, local clocks and annual support."""

import numpy as np
import pytest

from building_timeseries_modeling.weather import (
    DegreeDays,
    Extreme,
    MeanTemperature,
    Percentile,
    WeatherSeries,
    select,
    shift_clock,
    union_case,
)


def test_hottest_week_and_week_around_hottest_day_differ():
    daily = np.zeros(365)
    daily[0] = 40
    daily[20:27] = 30
    weather = WeatherSeries(np.repeat(daily, 24))
    hottest_week = MeanTemperature(name="week", days=7)
    centered = MeanTemperature(name="day", days=7, rank_by="center_day")
    top = MeanTemperature(name="top", days=1, top_k=3)
    result = select(weather, [hottest_week, centered, top])
    assert [e.start_day for e in result.events] == [20, 362, 0, 20, 21]
    assert result.mask[:96].all() and result.mask[-72:].all()
    assert result.added_hours == (168, 168, 0)
    assert result.mask.sum() == 336
    with pytest.raises(ValueError, match="odd duration"):
        MeanTemperature(name="wrong", days=2, rank_by="center_day")


def test_hourly_positive_degree_days_and_wrap():
    t = np.full(8760, 18.5)
    t[-24:] = np.tile([8.5, 28.5], 12)
    t[:24] = t[-24:]
    selected = select(WeatherSeries(t), [DegreeDays(name="cooling", direction="cooling", days=2)])
    assert selected.events[0].start_day == 364
    assert selected.events[0].score == 10  # Daily-mean method would give zero.
    assert selected.mask[:24].all() and selected.mask[-24:].all()
    assert selected.mask.sum() == 48


def test_extreme_anchors_and_recorded_channels():
    values = np.zeros((1, 8760, 6))
    values[0, 10:12, 0] = 25
    values[0, 77, 1] = 100
    values[0, 102, 2] = 5
    values[0, [0, -1], 0] = 30
    weather = WeatherSeries.from_hourly(values)
    queries = [
        Extreme(name="cold", variable="cold_wind", balance_c=18.5),
        Extreme(name="hot", score_hours=2, top_k=2),
    ]
    events = select(weather, queries).events
    assert events[0].anchor_hour == 102 and events[0].score == 18.5 * 5
    assert events[1].anchor_hour == 0 and events[1].score == 30
    assert events[2].anchor_hour == 72  # First disjoint centered window after the wrap.
    with pytest.raises(ValueError, match="wetbulb_c"):
        select(weather, [Extreme(name="wet", variable="wetbulb_c")])
    with pytest.raises(ValueError, match="finite"):
        select(WeatherSeries(np.ma.masked_array(values[0, :, 0], mask=True)), queries)


def test_percentile_nearest_and_tail_overlap():
    daily = np.zeros(365)
    daily[100:105] = 30
    selected = select(
        WeatherSeries(np.repeat(daily, 24)),
        [
            Percentile(name="tail", selection="tail", tail="upper", exceedance_pct=1.0),
            Percentile(name="representative", exceedance_pct=1.0),
        ],
    )
    assert len(selected.events) == 6 and selected.mask.sum() == 7 * 24
    assert selected.added_hours == (168, 0)
    assert selected.events[-1].anchor_hour == 100 * 24
    assert selected.events[-1].threshold == 30


def test_union_aligns_local_standard_clocks():
    selection = select(WeatherSeries(np.zeros(8760)), [Extreme(name="hot", days=1)])
    common = union_case({"west": selection, "east": selection}, {"west": -7, "east": -5})
    assert common.sum() == 26 and common[:26].all()
    west = shift_clock(common, source_utc=-5, target_utc=-7)
    assert west[-2:].all() and west[:24].all()
