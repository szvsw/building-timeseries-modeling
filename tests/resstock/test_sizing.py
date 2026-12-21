"""Physical sizing preparation: supplied facts, coherent aliases, climate isolation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.resstock.equipment_ratings import water_heater_facts
from building_timeseries_modeling.resstock.expansion import ACTIVITY_NAMES
from building_timeseries_modeling.resstock.rows import option_tables
from building_timeseries_modeling.resstock.sizing import (
    HourlyWeather,
    WeatherSite,
    prepare_buildings,
    prepare_sizing_climate,
    read_weather,
    size_buildings,
    sizing_climate_from_hourly,
)
from building_timeseries_modeling.resstock.sizing.engine import tables
from building_timeseries_modeling.resstock.static import StaticBatch, static_schema


@pytest.fixture
def buildings() -> pd.DataFrame:
    # Synthetic canonical home, independent of local datasets/native executables.
    row = {name: next(iter(options)) for name, options in option_tables()["option_maps"].items()}
    row.update({name: next(iter(options)) for name, options in tables()["options"].items()})
    for field in static_schema()["fields"]:
        if (
            field["kind"] == "raw"
            and field.get("categories")
            and field["source"] in row
            and row[field["source"]] not in field["categories"]
        ):
            row[field["source"]] = field["categories"][0]
    row.update(
        {
            "in.geometry_building_type_recs": "Single-Family Detached",
            "in.geometry_floor_area": "1500-1999",
            "in.geometry_stories": "2",
            "in.geometry_building_level_mf": "None",
            "in.geometry_garage": "None",
            "in.geometry_foundation_type": "Slab",
            "in.geometry_attic_type": "Vented Attic",
            "in.geometry_wall_type": "Wood Frame",
            "in.window_areas": "F9 B9 L9 R9",
            "in.door_area": "20 ft^2",
            "in.insulation_roof": "Unfinished, Uninsulated",
            "in.insulation_ceiling": "R-38",
            "in.eaves": "2 ft",
            "in.ground_thermal_conductivity": "1.0",
            "in.infiltration": "10 ACH50",
            "in.corridor": "Not Applicable",
            "in.refrigerator": "EF 10.2",
            "in.misc_extra_refrigerator": "None",
            "in.misc_freezer": "None",
            "in.hvac_heating_type": "Ducted Heating",
            "in.hvac_heating_type_and_fuel": "Natural Gas Fuel Furnace",
            "in.hvac_heating_efficiency": "Fuel Furnace, 80% AFUE",
            "in.heating_fuel": "Natural Gas",
            "in.hvac_cooling_type": "Central AC",
            "in.hvac_cooling_efficiency": "AC, SEER 13",
            "in.hvac_has_ducts": "Yes",
            "in.hvac_has_shared_system": "None",
            "in.hvac_shared_efficiencies": "None",
            "in.hvac_secondary_heating_type": "None",
            "in.hvac_secondary_heating_efficiency": "None",
            "in.hvac_heating_autosizing_factor": "None",
            "in.hvac_cooling_autosizing_factor": "None",
            "in.duct_location": "Living Space",
            "in.mechanical_ventilation": "None",
            "in.misc_gas_fireplace": "None",
            "in.bedrooms": "3",
            "in.occupants": "2",
            "in.water_heater_efficiency": "Natural Gas Standard",
            "in.heating_unavailable_days": "Never",
            "in.cooling_unavailable_days": "Never",
            "in.heating_setpoint": "68F",
            "in.cooling_setpoint": "78F",
            "out.params.flow_rate_mechanical_ventilation..cfm": 0.0,
        }
    )
    row.update({f"{name}.mean": 0.2 for name in ACTIVITY_NAMES})
    return pd.DataFrame(
        [row, {**row, "in.geometry_floor_area": "2000-2499"}], index=pd.Index([8, 3])
    )


@pytest.fixture
def weather() -> HourlyWeather:
    hours = np.arange(8760)
    temperature = 15 + 15 * np.sin(hours * 2 * np.pi / 8760) + 6 * np.sin(hours * 2 * np.pi / 24)
    return HourlyWeather.from_array(
        np.column_stack((temperature, np.full(8760, 50), np.full(8760, 3))),
        WeatherSite(39.17, -76.68, 45),
    )


def test_supplied_path_requires_no_sizing_inputs() -> None:
    rows = pd.DataFrame(
        {
            "out.capacity.cooling..btu_per_hr": [0, 24000, np.nan],
            "out.capacity.cooling..btu_per_hr__status": [0, 0, 2],
        }
    )
    result = prepare_buildings(rows)
    pd.testing.assert_frame_equal(result, rows)
    result.iloc[0, 0] = 100
    assert rows.iloc[0, 0] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_calculated_facts_compile_consistently(buildings, weather, device) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    climate = prepare_sizing_climate(weather).to(device)
    baseline = buildings.copy(deep=True)
    rows = prepare_buildings(
        buildings, capacities="calculate", descriptors="calculate", sizing_climate=climate
    )
    pd.testing.assert_frame_equal(buildings, baseline)
    assert rows.index.equals(buildings.index)
    sizes = size_buildings(buildings, climate)
    assert sizes.capacities_btuh.dtype == torch.float32
    np.testing.assert_allclose(rows["out.params.window_area..ft2"], sizes.window_area_ft2.cpu())
    np.testing.assert_allclose(
        rows["out.capacity.heating..btu_per_hr"],
        1000
        * (
            rows["out.params.size_heating_system_primary..kbtu_per_hr"]
            + rows["out.params.size_heating_system_secondary..kbtu_per_hr"]
        ),
        rtol=1e-6,
    )
    compiled = StaticLayout.build().compile(rows, torch.full((len(rows), 12), 20.0))
    values = compiled.features._values
    names = compiled.features._names
    np.testing.assert_allclose(
        values[:, names.index("heating_capacity_btu_per_hr")],
        rows["out.capacity.heating..btu_per_hr"],
    )
    np.testing.assert_allclose(
        compiled.numeric[
            :, StaticLayout.build().numeric_names.index("capacity.heating..btu_per_hr")
        ],
        rows["out.capacity.heating..btu_per_hr"],
    )


def test_geometry_only_retains_capacity_and_status(buildings) -> None:
    buildings["out.capacity.cooling..btu_per_hr"] = [0, 24000]
    buildings["out.capacity.cooling..btu_per_hr__status"] = [0, 2]
    result = prepare_buildings(buildings, geometry="calculate")
    assert (result["out.params.window_area..ft2"] > 0).all()
    pd.testing.assert_frame_equal(result[buildings.columns], buildings)


def test_descriptors_and_ratings_resolve_without_replacing_installed_sizes(buildings, weather):
    buildings["out.capacity.heating..btu_per_hr"] = [12345, 0]
    buildings["in.mechanical_ventilation"] = ["Exhaust", "None"]
    buildings["in.water_heater_efficiency"] = ["Natural Gas Standard", "Electric Standard"]
    with pytest.raises(ValueError, match="ventilation descriptors require"):
        prepare_buildings(buildings, descriptors="calculate")
    prepared = prepare_buildings(
        buildings, descriptors="calculate", sizing_climate=prepare_sizing_climate(weather)
    )
    np.testing.assert_array_equal(prepared["out.capacity.heating..btu_per_hr"], [12345, 0])
    np.testing.assert_array_equal(prepared["out.params.size_water_heater..gal"], [40, 50])
    static = StaticBatch.from_rows(prepared).expand(torch.arange(2))
    for i, field in enumerate(static_schema()["fields"]):
        if field["source"].startswith("out.params.") and "size_" not in field["source"]:
            assert not (static.status[:, i] == 2).any(), field["name"]
    for name in (
        "water_heater_efficiency_rating_standard",
        "water_heater_efficiency_rating_value",
        "water_heater_efficiency_tank_volume_gal",
        "air_leakage_to_outside_ach50",
    ):
        assert (static.status[:, static.names.index(name)] == 0).all()
    np.testing.assert_allclose(
        static.values[:, static.names.index("water_heater_efficiency_rating_value")], [0.59, 0.92]
    )


def test_water_heater_unknowns_tankless_and_legacy_vocabulary(buildings, weather):
    buildings = prepare_buildings(
        buildings,
        capacities="calculate",
        geometry="calculate",
        sizing_climate=prepare_sizing_climate(weather),
    )
    buildings["in.water_heater_efficiency"] = [
        "Natural Gas Tankless",
        "Electric Heat Pump, 50 gal, 3.45 UEF",
    ]
    new = StaticLayout.build()
    saved = new.model_dump(mode="json")
    j = next(
        i
        for i, spec in enumerate(new.category_specs)
        if spec.name == "water_heater_efficiency_rating_standard"
    )
    saved["category_specs"][j]["categories"] = ["UEF"]
    old = StaticLayout.model_validate(saved)
    climate = torch.full((2, 12), 20.0)
    a, b = new.compile(buildings, climate), old.compile(buildings, climate)
    assert a.categories[:, j].tolist() == [3, 2]  # EF appended; UEF ID unchanged.
    assert b.categories[:, j].tolist() == [0, 2]  # Old checkpoint never learned EF.
    batch = StaticBatch.from_rows(buildings).expand(torch.arange(2))
    np.testing.assert_array_equal(
        batch.values[:, batch.names.index("water_heater_efficiency_tank_volume_gal")], [0, 50]
    )
    buildings["in.water_heater_efficiency__status"] = [2, 2]
    batch = StaticBatch.from_rows(buildings).expand(torch.arange(2))
    assert (batch.status[:, batch.names.index("water_heater_efficiency_rating_value")] == 2).all()


def test_shared_ratings_preserve_labels_and_separate_cooling(buildings):
    buildings["in.hvac_heating_efficiency"] = "Shared Heating"
    buildings["in.hvac_cooling_efficiency"] = "Shared Cooling"
    buildings["in.hvac_shared_efficiencies"] = "Fan Coil Heating and Cooling, Fuel"
    original = buildings.copy(deep=True)
    batch = StaticBatch.from_rows(buildings).expand(torch.arange(2))
    pd.testing.assert_frame_equal(buildings, original)
    for name, expected in (
        ("hvac_heating_efficiency_rating_value", 78),
        ("hvac_cooling_efficiency_rating_value", 13),
    ):
        i = batch.names.index(name)
        assert (batch.status[:, i] == 0).all()
        assert (batch.values[:, i] == expected).all()
    assert (
        batch.status[:, batch.names.index("hvac_heating_efficiency_cooling_rating_value")] == 1
    ).all()


def test_water_heater_default_volume_table_and_missing_bedrooms():
    rows = pd.DataFrame(
        {
            "in.water_heater_efficiency": ["Electric Standard"] * 7 + ["Natural Gas Standard"] * 7,
            "in.bedrooms": list(map(str, range(7))) * 2,
        }
    )
    facts = water_heater_facts(rows)
    np.testing.assert_array_equal(
        facts.tank_volume_gal, [30, 30, 30, 50, 50, 66, 80, 30, 30, 30, 40, 40, 50, 50]
    )
    rows["in.bedrooms__status"] = 2
    facts = water_heater_facts(rows)
    assert facts.tank_volume_gal.isna().all()
    assert facts.rating_value.notna().all()  # Efficiency does not depend on bedrooms.


def test_installed_water_heater_volume_wins_until_explicit_regeneration(buildings):
    buildings["out.params.size_water_heater..gal"] = [66, 80]
    name = "water_heater_efficiency_tank_volume_gal"
    batch = StaticBatch.from_rows(buildings, fields=[name]).expand(torch.arange(2))
    np.testing.assert_array_equal(batch.values[:, 0], [66, 80])
    fresh = prepare_buildings(buildings, descriptors="calculate")
    np.testing.assert_array_equal(fresh["out.params.size_water_heater..gal"], [40, 40])
    np.testing.assert_array_equal(buildings["out.params.size_water_heater..gal"], [66, 80])


def test_explicit_resizing_and_assignments(buildings, weather) -> None:
    warm = replace(weather, drybulb_c=weather.drybulb_c + 4)
    climate = prepare_sizing_climate([weather, warm])
    with pytest.raises(ValueError, match="explicit climate_rows"):
        size_buildings(buildings, climate)
    for indices in (torch.tensor([-1, 0]), torch.tensor([0, 2])):
        with pytest.raises(ValueError, match="outside climate bank"):
            size_buildings(buildings, climate, indices)
    index = torch.tensor([0, 1])
    mixed = size_buildings(buildings, climate, index)
    reverse = size_buildings(buildings.iloc[::-1], climate, index.flip(0))
    torch.testing.assert_close(mixed.capacities_btuh, reverse.capacities_btuh.flip(0))
    cold = size_buildings(buildings, climate, torch.zeros(2, dtype=torch.long))
    hot = size_buildings(buildings, climate, torch.ones(2, dtype=torch.long))
    assert (hot.cooling_capacity_btuh > cold.cooling_capacity_btuh).all()
    existing = prepare_buildings(
        buildings,
        capacities="calculate",
        sizing_climate=climate,
        sizing_climate_rows=torch.zeros(2, dtype=torch.long),
    )
    pd.testing.assert_frame_equal(prepare_buildings(existing), existing)
    with pytest.raises(ValueError, match="only used"):
        prepare_buildings(existing, sizing_climate=climate)


def test_zero_missing_and_stale_generated_facts(buildings, weather) -> None:
    buildings["in.hvac_cooling_type"] = "None"
    buildings["in.hvac_cooling_efficiency"] = "None"
    buildings["out.capacity.cooling..btu_per_hr"] = 999999
    buildings["out.capacity.cooling..btu_per_hr__status"] = 2
    climate = prepare_sizing_climate(weather)
    result = prepare_buildings(buildings, capacities="calculate", sizing_climate=climate)
    assert (result["out.capacity.cooling..btu_per_hr"] == 0).all()
    assert (result["out.capacity.cooling..btu_per_hr__status"] == 0).all()
    assert (result["out.params.size_cooling_system_primary..kbtu_per_hr"] == 0).all()
    with pytest.raises(ValueError, match="explicit sizing_climate"):
        prepare_buildings(buildings, capacities="calculate")


def test_hourly_array_adapter_and_invalid_rh(weather) -> None:
    values = torch.tensor(
        np.column_stack(
            (
                weather.drybulb_c,
                weather.relative_humidity * 100,
                weather.wind_m_s,
                np.zeros((8760, 3)),
            )
        ),
        dtype=torch.float32,
    )[None]
    expected = prepare_sizing_climate(weather)
    actual = sizing_climate_from_hourly(values, [weather.site])
    torch.testing.assert_close(actual.values, expected.values, atol=0.02, rtol=1e-5)
    values[0, 5, 1] = 114.7
    with pytest.raises(ValueError, match="RH fraction"):
        sizing_climate_from_hourly(values, [weather.site])


def test_file_readers_missing_headers_and_calendar(weather, tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "date_time": pd.date_range("2018-01-01 01:00", periods=8760, freq="h"),
            "Dry Bulb Temperature [°C]": weather.drybulb_c,
            "Relative Humidity [%]": weather.relative_humidity * 100,
            "Wind Speed [m/s]": weather.wind_m_s,
        }
    )
    csv_path = tmp_path / "published.csv"
    frame.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="no location"):
        read_weather(csv_path)
    csv_climate = prepare_sizing_climate(read_weather(csv_path, site=weather.site))
    torch.testing.assert_close(csv_climate.values, prepare_sizing_climate(weather).values)
    calendar = pd.Series(pd.date_range("2018-01-01", periods=8760, freq="h")).dt
    data = np.zeros((8760, 35))
    data[:, 0], data[:, 1], data[:, 2] = 2018, calendar.month, calendar.day
    data[:, 3], data[:, 4] = calendar.hour + 1, 60
    data[:, 6], data[:, 8], data[:, 21] = (
        weather.drybulb_c,
        weather.relative_humidity * 100,
        weather.wind_m_s,
    )
    headers = [
        "LOCATION,broken",
        "DESIGN CONDITIONS,1,99,invalid",
        "TYPICAL/EXTREME PERIODS,0",
        "GROUND TEMPERATURES,0",
        "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
        "COMMENTS 1,test",
        "COMMENTS 2,test",
        "DATA PERIODS,1,1,Data,Monday,1/1,12/31",
    ]
    epw = tmp_path / "future.epw"
    epw.write_text("\n".join(headers) + "\n" + pd.DataFrame(data).to_csv(index=False, header=False))
    with pytest.raises(ValueError, match="explicit WeatherSite"):
        read_weather(epw)
    repaired_site = read_weather(epw, site=weather.site)
    torch.testing.assert_close(prepare_sizing_climate(repaired_site).values, csv_climate.values)
    with pytest.raises(ValueError, match="Invalid EPW design"):
        prepare_sizing_climate(repaired_site, policy="resstock")
    frame.loc[1, "date_time"] = frame.loc[0, "date_time"]
    frame.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="calendar"):
        read_weather(csv_path, site=weather.site)


def test_leap_year_zero_cooling_degree_days(weather) -> None:
    data = np.tile([0.0, 50.0, 3.0], (8784, 1))
    climate = prepare_sizing_climate(HourlyWeather.from_array(data, weather.site))
    assert climate.degree_day_ratio is not None
    assert torch.isposinf(climate.degree_day_ratio).all()
    assert torch.isfinite(climate.values).all()
