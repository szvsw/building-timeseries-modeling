"""Paired building scenarios using the checked-in single-dwelling example."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from building_timeseries_modeling.inference.buildings import Buildings
from building_timeseries_modeling.inference.weather import Weather
from building_timeseries_modeling.resstock.encoding import CategorySpec
from building_timeseries_modeling.resstock.physical import WEATHER_CHANNELS
from building_timeseries_modeling.resstock.sampling import SampleBatch
from building_timeseries_modeling.resstock.sizing import WeatherSite

EXAMPLE = Path(__file__).parent / "fixtures/single_building_year"


@pytest.fixture
def house() -> dict:
    return json.loads((EXAMPLE / "features.json").read_text())


@pytest.fixture(scope="module")
def current() -> Weather:
    hours = pd.read_parquet(EXAMPLE / "weather.parquet")
    values = torch.tensor(hours[list(WEATHER_CHANNELS)].to_numpy())
    return Weather(values, WeatherSite(34, -81, 80), -5)


def test_preserve_equipment_and_update_capacity_aliases(house, current):
    cooled = {
        **house,
        "in.hvac_cooling_type": "Room AC",
        "in.hvac_cooling_efficiency": "Room AC, EER 10.7",
        "in.hvac_cooling_partial_space_conditioning": "60% Conditioned",
        "out.capacity.cooling..btu_per_hr": 12000.0,
        "out.params.size_cooling_system_primary..kbtu_per_hr": 12.0,
    }
    rows = pd.DataFrame([cooled, house], index=pd.Index(["a", "b"]))
    homes = Buildings.from_frame(rows, current)
    assert homes.to_frame().index.equals(rows.index)
    enlarged = homes.with_capacities(
        cooling_kw=1.25 * homes.cooling_capacity_kw, backup_kw=4.0, secondary_heating_kw=3.0
    )
    assert enlarged.frame["out.capacity.cooling..btu_per_hr"].tolist() == pytest.approx([15000, 0])
    sizes = enlarged.frame["out.params.size_cooling_system_primary..kbtu_per_hr"]
    assert sizes.tolist() == pytest.approx([15, 0])
    assert homes.frame["out.capacity.cooling..btu_per_hr"].tolist() == [12000.0, 0]
    assert enlarged.frame["in.hvac_cooling_partial_space_conditioning"].iloc[0] == "60% Conditioned"
    assert torch.equal(homes.heating_capacity_kw, enlarged.heating_capacity_kw)
    assert not enlarged.backup_capacity_kw.any()
    edited = homes.with_capacities(cooling_kw=6.0, primary_heating_kw=4.0)
    assert edited.cooling_capacity_kw.tolist() == pytest.approx([6, 0])
    assert edited.heating_capacity_kw.tolist() == pytest.approx([4, 4])
    with pytest.raises(ValueError, match="shape"):
        homes.with_capacities(cooling_kw=torch.ones(2, 1))
    with pytest.raises(ValueError, match="positive"):
        homes.with_capacities(cooling_kw=0)


def test_inventory_sizing_and_schedule_replay(house, current):
    house.update({"in.state": "SC", "in.county": "SC, Richland County"})
    house["in.heating_unavailable_days"] = "1 week"
    del house["in.heating_unavailable_period"]
    categories = tuple(
        CategorySpec(name=name, categories=(str(value),))
        for name, value in house.items()
        if name.startswith("in.")
    )
    samples = SampleBatch(
        torch.full((4, len(categories)), 2), categories, pd.Index(["z", "a"]), trials=2
    )
    homes = samples.prepare(weather=current)
    assert homes.frame["sampled.heating_unavailable_days"].tolist() == ["1 week"] * 4
    assert homes.frame["in.heating_unavailable_days"].tolist() == ["Never"] * 4
    assert homes.to_frame().index.equals(samples.to_frame().index)
    assert homes.heating_capacity_kw.shape == (2, 2)
    ratings = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    edited = homes.with_capacities(primary_heating_kw=ratings)
    torch.testing.assert_close(edited.heating_capacity_kw, ratings.double())
    warming = current.hourly.clone()
    warming[..., 0] += 5
    resized = homes.resize_hvac(weather=Weather(warming, current.site, -5))
    assert resized.weather is current
    assert not torch.equal(homes.heating_capacity_kw, resized.heating_capacity_kw)
    assert not resized.cooling_capacity_kw.any()
    assert homes.frame["out.params.window_area..ft2"].equals(
        resized.frame["out.params.window_area..ft2"]
    )

    schedules = homes.schedules(seed=43, realizations=2)
    assert schedules.draw_ids.loc[(1, "a")].tolist() == [6, 7]
    assert homes.schedules().draw_ids.loc[(1, "a")].tolist() == [3]
    with pytest.raises(ValueError, match="8 nonnegative"):
        homes.schedules(realizations=2, realization_ids=[11, 12, 21, 22])
    schedules.validate_for(resized)
    schedules.validate_for(edited)
    with pytest.raises(ValueError, match="belong"):
        schedules.validate_for(samples.prepare(weather=current))
    pytest.importorskip("numba")
    a = next(schedules.batches(batch_size=3))
    b = next(schedules.batches(batch_size=2))
    assert a.building_rows.tolist() == [0, 0, 1]
    assert a.realization_ids.tolist() == [0, 1, 2]
    assert torch.equal(a.fractions[:2], b.fractions)
    assert not torch.equal(a.fractions[0], a.fractions[1])
    torch.testing.assert_close(a.annual_means[:2], b.annual_means, equal_nan=True)


def test_explicit_schedule_ids_follow_draws_across_reordered_subsets(house, current):
    pytest.importorskip("numba")
    rows = pd.DataFrame([house] * 3, index=pd.Index(["a", "b", "c"]))
    rows["in.state"] = "SC"
    rows["in.occupants"] = ["1", "2", "3"]
    homes = Buildings.from_frame(rows, current)
    ids = np.array([11, 12, 21, 22, 31, 32])
    schedules = homes.schedules(seed=43, realizations=2, realization_ids=ids)
    ids[:] = 0  # The caller can reuse its input buffer before generation.
    batch = next(schedules.batches())
    assert batch.realization_ids.tolist() == [11, 12, 21, 22, 31, 32]
    assert not torch.equal(batch.fractions[0], batch.fractions[1])

    subset = Buildings.from_frame(rows.loc[["c", "a"]], current)
    saved = schedules.draw_ids
    replay = subset.schedules(seed=43, realization_ids=[saved.loc["c", 0], saved.loc["a", 1]])
    saved.iloc[0, 0] = 99
    assert schedules.draw_ids.loc["a", 0] == 11
    fractions = torch.cat([b.fractions for b in replay.batches(batch_size=1)])
    assert torch.equal(fractions, batch.fractions[[4, 1]])
    assert subset.building_ids.tolist() == ["c", "a"]


def test_invalid_schedule_ids_fail_before_generation(house, current):
    homes = Buildings.from_frame(pd.DataFrame([house] * 2), current)
    for ids in ([1], [[1, 2]], [1, 1], [-1, 0], [0, 2**63], [1.5, 2.5]):
        with pytest.raises(ValueError, match=r"(?i)realization IDs"):
            homes.schedules(realization_ids=ids)


def test_outage_policy(house, current):
    rows = pd.DataFrame([house] * 3)
    rows["in.heating_unavailable_days"] = ["1 week", "Year round", "1 week"]
    rows["in.heating_unavailable_period"] = [None, None, "Jan 7 - Jan 13"]
    homes = Buildings.from_frame(rows, current)
    assert homes.frame["in.heating_unavailable_days"].tolist() == ["Never", "Year round", "1 week"]
    assert homes.frame["sampled.heating_unavailable_days"].equals(
        rows["in.heating_unavailable_days"]
    )
    assert homes.frame["in.heating_unavailable_period"].equals(
        rows["in.heating_unavailable_period"]
    )


def test_paper_defaults_only_replace_omitted_columns(house, current):
    columns = ["in.has_pv", "in.electric_vehicle_ownership"]
    rows = pd.DataFrame([house]).drop(columns=columns)
    homes = Buildings.from_frame(rows, current)
    assert homes.frame[columns].iloc[0].tolist() == ["No", "No"]
    assert not set(columns).intersection(rows)
    rows["in.has_pv__status"] = 2
    with pytest.raises(ValueError, match="EVs and PV"):
        Buildings.from_frame(rows, current)
    rows["in.has_pv"] = "No"
    with pytest.raises(ValueError, match="EVs and PV"):
        Buildings.from_frame(rows, current)
    rows["in.has_pv__status"] = 0
    rows["in.electric_vehicle_ownership"] = "Yes"
    with pytest.raises(ValueError, match="electric_vehicle_ownership"):
        Buildings.from_frame(rows, current)


def test_supplied_year_is_already_in_local_standard_time(house, current):
    homes = Buildings.from_frame(pd.DataFrame([house]), current)
    frame = pd.read_parquet(EXAMPLE / "activities.parquet")
    schedules = homes.schedules_from_frame(frame)
    with pytest.raises(ValueError, match="no random draw"):
        _ = schedules.draw_ids
    batch = next(schedules.batches())
    assert batch.clock == schedules.clock == "local_standard"
    assert batch.annual_event_counts.isnan().all()
    values = torch.tensor(frame[list(batch.names)].to_numpy())
    assert torch.equal(values, batch.fractions[0])
    torch.testing.assert_close(batch.annual_means[0], values[:, :-1].double().mean(dim=0))
    with pytest.raises(ValueError, match="complete"):
        homes.schedules_from_frame(frame.iloc[1:])
    frame.loc[4, "occupants"] = float("nan")
    with pytest.raises(ValueError, match="fractions"):
        homes.schedules_from_frame(frame)
