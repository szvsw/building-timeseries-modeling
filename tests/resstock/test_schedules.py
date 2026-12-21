"""Scientific invariants on small synthetic tables, without network/source caches."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from building_timeseries_modeling.resstock.schedules import (
    ScheduleBuilding,
    ScheduleGenerator,
    ScheduleLocation,
    ScheduleWindow,
)
from building_timeseries_modeling.resstock.schedules.models import EQUIPMENT
from building_timeseries_modeling.resstock.schedules.resources import (
    KernelTables,
    ScheduleResources,
)

pytest.importorskip("numba", reason="Joint schedule kernels require the schedules extra")


@pytest.fixture(scope="module")
def resources() -> ScheduleResources:
    cdf = np.cumsum([0.15, 0.05, 0.05, 0.05, 0.05, 0.25, 0.4])
    initial = np.broadcast_to(cdf, (2, 4, 7)).copy()
    transitions = np.broadcast_to(cdf, (2, 4, 95, 7, 7)).copy()
    shape = (2, 4, 4, 3)
    tables = KernelTables(
        initial,
        transitions,
        np.full((*shape, 1), 2, dtype=np.int64),
        np.ones((*shape, 1)),
        np.ones(shape, dtype=np.int64),
        np.ones((3, 1)),
        np.ones(3, dtype=np.int64),
        np.full((3, 1), 2.5),
        np.ones((3, 1)),
        np.ones(3, dtype=np.int64),
        np.ones((4, 1)),
        np.ones(4, dtype=np.int64),
        np.full((4, 1, 1), 2, dtype=np.int64),
        np.ones((4, 1), dtype=np.int64),
        np.ones(4, dtype=np.int64),
        np.broadcast_to(np.linspace(0.1, 1, 24), (3, 2, 24)).copy(),
        np.ones((2, 12)),
        np.ones((4, 12)),
    )
    shifts = np.zeros((2, 2, 12), dtype=np.int64)
    shifts[0, 0] = 17
    shifts[0, 1] = -13
    shifts[1] = -24
    return ScheduleResources(tables, ("MA", "CO"), shifts, np.ones(12))


@pytest.fixture(scope="module")
def building() -> ScheduleBuilding:
    return ScheduleBuilding(
        occupants=3,
        state="MA",
        latitude=42.36,
        longitude=-71.06,
        utc_offset_hours=-5,
        equipment=frozenset(EQUIPMENT),
        ceiling_fan_months=(True,) * 12,
    )


def test_chunking_building_layout_and_realization_identity(resources, building):
    one = ScheduleGenerator(resources, [building])
    many = ScheduleGenerator(resources, [building] * 3)
    a = one.sample(samples_per_building=3, seed=19, realization_ids=[11, 23, 47], batch_size=1)
    b = many.sample(seed=19, realization_ids=[11, 23, 47], batch_size=3)
    assert torch.equal(a.fractions, b.fractions)
    assert torch.equal(a.annual_means, b.annual_means)
    assert torch.equal(a.annual_event_counts, b.annual_event_counts)
    assert a.building_rows.tolist() == [0, 0, 0]
    assert b.building_rows.tolist() == [0, 1, 2]
    assert not torch.equal(a.fractions[0], a.fractions[1])
    reordered = one.sample(samples_per_building=3, seed=19, realization_ids=[47, 11, 23])
    assert torch.equal(a.fractions[[2, 0, 1]], reordered.fractions)


def test_windows_are_exact_annual_selection_with_annual_statistics(resources, building):
    generator = ScheduleGenerator(resources, [building])
    annual = generator.sample(seed=5)
    windows = [
        ScheduleWindow("2018-07-04", "2018-07-06"),
        ScheduleWindow("2018-01-05T08:15", "2018-01-06"),
        ScheduleWindow("2018-07-04", "2018-07-05"),
    ]
    selected = generator.sample(seed=5, windows=windows)
    indices = np.concatenate([w.indices() for w in windows])
    assert torch.equal(annual.fractions[:, indices], selected.fractions)
    assert torch.equal(annual.annual_means, selected.annual_means)
    assert torch.equal(annual.annual_event_counts, selected.annual_event_counts)
    assert torch.equal(annual.rate_coefficients, selected.rate_coefficients)
    assert selected.window_slices[1].start == 192
    assert selected.interval_ends[0] == np.datetime64("2018-07-04T00:15")
    assert annual.interval_ends[-1] == np.datetime64("2019-01-01T00:00")
    assert torch.isfinite(annual.fractions).all()
    assert 0 <= annual.fractions.min() <= annual.fractions.max() <= 1
    integral = annual.annual_normalized_activity.sum(dim=1) * 0.25
    torch.testing.assert_close(integral, torch.ones_like(integral))
    torch.testing.assert_close(annual.fractions[..., :11].double().mean(1), annual.annual_means)
    torch.testing.assert_close(
        annual.rate_coefficients * annual.annual_means * 8760,
        torch.ones_like(annual.annual_means),
    )


def test_absence_and_vacancy_are_not_confirmed_zero_activity(resources, building):
    absent = building.model_copy(update={"equipment": frozenset({"clothes_dryer"})})
    vacant = building.model_copy(update={"occupants": 0})
    generator = ScheduleGenerator(resources, [absent, vacant])
    result = generator.sample(seed=8, realization_ids=[10, 20])
    assert result.available[0].tolist() == [False] * 6 + [True, False, False, False, True, True]
    assert result.available[1].tolist() == [False] * 11 + [True]
    assert not result.fractions[1].any()
    assert torch.isnan(result.annual_means[1]).all()
    assert torch.isnan(result.annual_means[0, :6]).all()
    assert torch.isfinite(result.annual_normalized_activity).all()
    full = ScheduleGenerator(resources, [building]).sample(seed=8, realization_ids=[10])
    assert torch.equal(result.fractions[0, :, [6, 10, 11]], full.fractions[0, :, [6, 10, 11]])


def test_available_zero_event_channels_have_finite_zero_normalization(resources, building):
    # All occupants remain asleep: equipment is present but never triggered.
    tables = resources.tables._replace(
        initial=np.ones_like(resources.tables.initial),
        transition=np.ones_like(resources.tables.transition),
    )
    batch = ScheduleGenerator(replace(resources, tables=tables), [building]).sample(seed=31)
    events = [0, 1, 2, 3, 8, 9, 10]
    assert batch.available.all()
    assert not batch.fractions[..., events].any()
    assert not batch.annual_means[:, events].any()
    assert not batch.annual_normalized_activity[..., events].any()
    assert not batch.normalization_valid[:, events].any()
    assert not batch.annual_event_counts.any()
    assert torch.isfinite(batch.annual_normalized_activity).all()
    assert (batch.occupancy_fraction == 1).all()


@pytest.mark.parametrize("shift", [-29, 0, 29])
def test_arbitrary_minute_and_day_shifts(shift):
    from building_timeseries_modeling.resstock.schedules._engine import (
        _deposit,
        _gather_quarters,
        _union,
    )

    quarters = np.arange(35040, dtype=float) % 79
    minutes = np.repeat(quarters, 15)
    leads = np.arange(365, dtype=np.int64) % 101 - 50
    shifted = np.roll(minutes, -shift).reshape(365, 1440)
    expected = np.stack([np.roll(day, -lead) for day, lead in zip(shifted, leads, strict=True)])
    expected = expected.reshape(35040, 15).sum(axis=1)
    np.testing.assert_array_equal(
        _gather_quarters(quarters, shift, leads, np.arange(35040)), expected / 15
    )
    # Event deposition must split annual/day/quarter boundaries in the same way.
    raw = np.zeros(525600)
    deposited = np.zeros(35040)
    for start, length, flow in [(0, 23, 1.5), (1437, 67, 3.0), (525570, 30, 2.0)]:
        raw[start : start + length] += flow
        _deposit(deposited, start, length, flow, shift, leads)
    shifted = np.roll(raw, -shift).reshape(365, 1440)
    expected = np.stack([np.roll(day, -lead) for day, lead in zip(shifted, leads, strict=True)])
    np.testing.assert_array_equal(deposited, expected.reshape(35040, 15).sum(1))
    # Power pulses overwrite rather than add. Dryer intervals can arrive out of order.
    intervals = np.array([[2000, 6000], [1300, 4000], [5900, 7000], [525570, 525600]])
    raw[:] = 0
    for start, end in intervals:
        raw[start:end] = 3.0
    shifted = np.roll(raw, -shift).reshape(365, 1440)
    expected = np.stack([np.roll(day, -lead) for day, lead in zip(shifted, leads, strict=True)])
    np.testing.assert_array_equal(
        _union(intervals, len(intervals), 3.0, shift, leads), expected.reshape(35040, 15).sum(1)
    )


def test_sampled_facts_use_source_mappings_and_reject_unknowns(resources):
    from building_timeseries_modeling.resstock.encoding import CategorySpec
    from building_timeseries_modeling.resstock.sampling import SampleBatch

    labels = {
        "in.occupants": ("0", "10+"),
        "in.state": ("MA", "CO"),
        "in.clothes_washer_presence": ("None", "Yes"),
        "in.clothes_dryer": ("None", "Electric"),
        "in.dishwasher": ("None", "318 Rated kWh"),
        "in.cooking_range": ("None", "Gas"),
        "in.ceiling_fan": ("Standard Efficiency, No usage", "Standard Efficiency"),
    }
    samples = SampleBatch(
        torch.tensor([[3] * 7, [2] * 7]),
        tuple(CategorySpec(name=name, categories=values) for name, values in labels.items()),
    )
    location = ScheduleLocation(
        latitude=42, longitude=-71, utc_offset_hours=-5, ceiling_fan_months=(False,) * 12
    )
    g = ScheduleGenerator.from_samples(resources, samples, locations=location)
    assert [b.occupants for b in g.buildings] == [11, 0]
    assert [b.state for b in g.buildings] == ["CO", "MA"]
    assert g.buildings[0].equipment == frozenset(EQUIPMENT)
    assert g.buildings[1].equipment == frozenset({"plug_loads_other", "plug_loads_tv"})
    with pytest.raises(ValueError, match="one ScheduleLocation"):
        ScheduleGenerator.from_samples(resources, samples, locations=[location])
    with pytest.raises(ValueError, match="active-month"):
        ScheduleGenerator.from_samples(
            resources,
            samples,
            locations=ScheduleLocation(latitude=42, longitude=-71, utc_offset_hours=-5),
        )
    codes = samples.codes.clone()
    codes[0, 0] = 0
    with pytest.raises(ValueError, match="Unknown/not-applicable"):
        ScheduleGenerator.from_samples(resources, replace(samples, codes=codes), locations=location)
    if torch.cuda.is_available():
        on_gpu = replace(samples, codes=samples.codes.cuda())
        assert ScheduleGenerator.from_samples(resources, on_gpu, locations=location).buildings == (
            g.buildings
        )


def test_invalid_requests_fail_explicitly(resources, building):
    generator = ScheduleGenerator(resources, [building])
    for invalid in (
        lambda: generator.sample(samples_per_building=0),
        lambda: generator.sample(seed=-1),
        lambda: generator.sample(windows=[]),
        lambda: generator.sample(samples_per_building=2, realization_ids=[1, 1]),
        lambda: generator.sample(realization_ids=[1.2]),
    ):
        with pytest.raises(ValueError):
            invalid()
    for window in (
        ScheduleWindow("2018-01-01T00:01", "2018-01-02"),
        ScheduleWindow("2018-01-01T00:00Z", "2018-01-02T00:00Z"),
        ScheduleWindow("2017-12-31", "2018-01-02"),
    ):
        with pytest.raises(ValueError):
            window.indices()
    with pytest.raises(ValueError, match="active-month"):
        ScheduleBuilding(
            occupants=1,
            state="MA",
            latitude=42,
            longitude=-71,
            utc_offset_hours=-5,
            equipment=frozenset({"ceiling_fan"}),
        )
