"""Resident admission must preserve physical missingness and crop alignment."""

from dataclasses import replace
from typing import Any

import pandas as pd
import pytest
import torch

from building_timeseries_modeling.features import PredictionBatch
from building_timeseries_modeling.resstock import ACTIVITY_NAMES, Activities
from building_timeseries_modeling.resstock.encoding import StaticLayout
from building_timeseries_modeling.resstock.preparation import PreparedObservations, PreparedWeather
from building_timeseries_modeling.resstock.resident import ResidentFeatures
from building_timeseries_modeling.resstock.rows import option_tables
from building_timeseries_modeling.resstock.weather import weather_at_quarters


def canonical_row(**changes: Any) -> dict[str, Any]:
    """Small occupied dwelling with explicit capacities, controls, and annual means.

    Start unspecified release options at a legal value, then fix the equipment
    and physical quantities used by these tests. No simulation files are needed.
    """
    row = {name: next(iter(table)) for name, table in option_tables()["option_maps"].items()}
    row.update(
        {
            "in.occupants": "2",
            "in.bedrooms": "3",
            "in.geometry_floor_area": "1500-1999",
            "in.geometry_building_type_recs": "Single-Family Detached",
            "in.geometry_garage": "1 Car",
            "in.clothes_washer_presence": "Yes",
            "in.clothes_washer": "Standard",
            "in.clothes_dryer": "Propane",
            "in.dishwasher": "318 Rated kWh",
            "in.cooking_range": "Gas",
            "in.clothes_washer_usage_level": "100% Usage",
            "in.clothes_dryer_usage_level": "100% Usage",
            "in.dishwasher_usage_level": "100% Usage",
            "in.cooking_range_usage_level": "100% Usage",
            "in.plug_loads": "100%",
            "in.plug_load_diversity": "100%",
            "in.lighting": "100% LED",
            "in.ceiling_fan": "Standard Efficiency",
            "in.hvac_heating_type": "Ducted Heating",
            "in.hvac_cooling_type": "Central AC",
            "in.heating_setpoint": "68F",
            "in.cooling_setpoint": "78F",
            "in.heating_setpoint_offset_magnitude": "0F",
            "in.cooling_setpoint_offset_magnitude": "0F",
            "in.heating_setpoint_offset_period": "None",
            "in.cooling_setpoint_offset_period": "None",
            "in.heating_unavailable_days": "Never",
            "in.cooling_unavailable_days": "Never",
            "out.capacity.heating..btu_per_hr": 30000.0,
            "out.capacity.cooling..btu_per_hr": 24000.0,
            "out.capacity.heat_pump_backup..btu_per_hr": 0.0,
            "in.lighting_other_use": "100% Usage",
            "in.holiday_lighting": "No Exterior Use",
            "in.misc_pool": "Has Pool",
            "in.misc_pool_pump": "1.0 HP Pump",
            "in.misc_pool_heater": "Electricity",
            "in.misc_hot_tub_spa": "Natural Gas",
            "in.misc_well_pump": "Typical Efficiency",
            "in.bathroom_spot_vent_hour": "Hour7",
            "in.range_spot_vent_hour": "Hour18",
            "in.vacancy_status": "Occupied",
            "in.hot_water_distribution": "Uninsulated",
            "in.hot_water_fixtures": "100% Usage",
            "in.misc_gas_grill": "None",
            "in.misc_gas_lighting": "None",
            "in.misc_gas_fireplace": "None",
            "in.mechanical_ventilation": "None",
            "out.params.flow_rate_mechanical_ventilation..cfm": 0.0,
            "out.params.window_area..ft2": 200.0,
            "in.natural_ventilation": "Cooling Season, 7 days/wk",
            "in.infiltration": "10 ACH50",
            "heating_design_temperature_c": -10.0,
            "dst_start_day": 70,
            "dst_end_day": 308,
        }
    )
    row.update({f"{name}.mean": 0.2 for name in ACTIVITY_NAMES})
    row.update({f"{name}.status": "ok" for name in ACTIVITY_NAMES})
    return row | changes


def resident(rows: list[dict[str, Any]], state_rows: list[int]) -> ResidentFeatures:
    states = StaticLayout.build().compile(pd.DataFrame(rows), torch.full((len(rows), 12), 20.0))
    count, steps = len(state_rows), 21
    values = torch.linspace(0.1, 0.6, count * steps * len(ACTIVITY_NAMES)).reshape(
        count, steps, len(ACTIVITY_NAMES)
    )
    activities = Activities.from_raw(
        values, torch.full((count, steps), 0.5), torch.ones((count, 12), dtype=torch.bool)
    )
    quarters = torch.arange(1000, 1000 + steps).expand(count, -1).clone()
    weather = torch.tensor([20.0, 50.0, 2.0, 100.0, 60.0, 40.0]).expand(1, 8760, -1).clone()
    return ResidentFeatures.from_tensors(
        states,
        activities,
        quarters,
        torch.tensor(state_rows),
        weather_values=weather_at_quarters(
            weather, torch.zeros(count, dtype=torch.int64), quarters
        ),
        control_weather_rows=torch.zeros(len(rows), dtype=torch.int64),
        control_daily_temperature_c=weather[..., 0].reshape(1, 365, 24).mean(-1),
    )


def tensors(batch: PredictionBatch) -> tuple[torch.Tensor, ...]:
    return (
        batch.inputs.static,
        batch.inputs.categorical,
        batch.inputs.dynamic,
        batch.context.prescribed_w,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rebound_annual_means_match_full_recompilation(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layout = StaticLayout.build()
    rows = pd.DataFrame(
        [
            canonical_row(),
            canonical_row(**{"in.occupants": "4", "in.geometry_floor_area": "2000-2499"}),
        ]
    )
    means_columns = [f"{name}.mean" for name in ACTIVITY_NAMES]
    # The reusable state has no behavior statistics at all, just physical facts.
    base = layout.compile(
        rows.drop(columns=[*means_columns, *(f"{n}.status" for n in ACTIVITY_NAMES)]),
        torch.full((2, 12), 20.0),
    ).to(device)
    references = torch.tensor([1, 0, 1], device=device)
    means = torch.full((3, 11), 0.2, dtype=torch.float64, device=device)
    means[:, 1] = means.new_tensor([0.00371, 0.0, float("nan")])
    raw = torch.full((3, 33, 11), 0.4, device=device)
    raw[1:, :, 1] = 0
    available = torch.ones((3, 12), dtype=torch.bool, device=device)
    available[2, 1] = False
    activities = Activities.from_raw(raw, torch.full((3, 33), 0.5, device=device), available)
    quarters = torch.arange(69 * 96 - 3, 69 * 96 + 30, device=device).expand(3, -1)
    daily = torch.full((3, 365), 20.0, device=device)
    rebound = base.features.expand_model(
        activities,
        quarters,
        state_rows=references,
        annual_means=means,
        daily_mean_temperature_c=daily,
    )
    explicit = rows.iloc[references.cpu().numpy()].reset_index(drop=True).copy()
    for i, name in enumerate(ACTIVITY_NAMES):
        explicit[f"{name}.mean"] = means[:, i].cpu().numpy()
        explicit = explicit.drop(columns=f"{name}.status")
    reference = layout.compile(explicit, torch.full((3, 12), 20.0)).to(device)
    expanded = reference.features.expand_model(
        activities,
        quarters,
        state_rows=torch.arange(3, device=device),
        daily_mean_temperature_c=daily,
    )
    torch.testing.assert_close(rebound.values, expanded.values, equal_nan=True)
    torch.testing.assert_close(rebound.prescribed_w, expanded.prescribed_w, equal_nan=True)
    assert base.features._activity_inverse_hours is None
    with pytest.raises(ValueError, match="require raw"):
        base.features.expand_model(
            replace(activities, annual_normalized=True),
            quarters,
            state_rows=references,
            annual_means=means,
        )
    with pytest.raises(ValueError, match=r"\[B,11\]"):
        base.features.expand_model(
            activities, quarters, state_rows=references, annual_means=means[:, :10]
        )


def assert_inputs_equal(actual: PredictionBatch, expected: PredictionBatch) -> None:
    for a, b in zip(tensors(actual), tensors(expected), strict=True):
        torch.testing.assert_close(a, b, equal_nan=True)


def test_admission_keeps_values_and_storage_and_sliding_matches_arbitrary_crops() -> None:
    bank = resident([canonical_row()], [0, 0])
    indices, endpoints = torch.tensor([1, 0, 1]), torch.tensor([17, 20, 19])
    checked = bank.batch(indices, endpoints, history_steps=17)
    screened, report = bank.admit(batch_size=1)
    assert report.accepted_indices.tolist() == [0, 1]
    assert report.rejected_indices.numel() == 0
    assert not report.invalid_channels
    assert screened.activity_values.data_ptr() == bank.activity_values.data_ptr()
    assert_inputs_equal(screened.batch(indices, endpoints, history_steps=17), checked)

    chunks = list(screened.iter_sliding(history_steps=17, batch_size=3))
    all_windows = torch.cat([chunk.window_indices for chunk in chunks])
    all_endpoints = torch.cat([chunk.endpoints for chunk in chunks])
    for row, (window, endpoint) in enumerate(zip(indices, endpoints, strict=True)):
        match = (all_windows == window) & (all_endpoints == endpoint)
        assert int(match.sum()) == 1
        for field, expected in enumerate(tensors(checked)):
            values = torch.cat([tensors(chunk.features)[field] for chunk in chunks])
            torch.testing.assert_close(values[match][0], expected[row], equal_nan=True)


def test_missing_active_activity_is_rejected_but_absent_equipment_needs_no_driver() -> None:
    inactive = canonical_row(
        **{
            "in.clothes_washer_presence": "None",
            "in.clothes_washer": None,
            "in.clothes_washer_usage_level": None,
            "in.clothes_dryer_usage_level": None,
        }
    )
    bank = resident([canonical_row(), inactive], [0, 0, 1])
    expected_inactive = bank.batch(torch.tensor([2]))
    # The buffers are still unscreened; intentionally invalidate one active and
    # one structurally absent washer realization before admission.
    bank.activity_values[1:, :, 0] = torch.nan
    bank.available[1:, 0] = False
    screened, report = bank.admit(batch_size=2)
    assert report.accepted_indices.tolist() == [0, 2]
    assert report.rejected_indices.tolist() == [1]
    assert report.invalid_channels
    assert_inputs_equal(screened.batch(torch.tensor([1])), expected_inactive)
    assert torch.isfinite(screened.batch(torch.tensor([1])).inputs.dynamic).all()


def test_annual_normalized_inputs_match_raw_and_compact_cache_forbids_source_edits() -> None:
    bank = resident([canonical_row()], [0])
    raw = bank.activity_values
    normalized = Activities(
        raw[..., :11] / (8760 * 0.2), raw[..., 11], bank.available, annual_normalized=True
    )
    other = ResidentFeatures.from_tensors(
        bank.states,
        normalized,
        torch.arange(1000, 1021)[None],
        bank.state_rows,
        weather_values=bank.weather_values,
        control_weather_rows=bank.control_weather_rows,
        control_daily_temperature_c=bank.control_daily_temperature_c,
    )
    assert_inputs_equal(other.batch(torch.tensor([0])), bank.batch(torch.tensor([0])))
    compact = bank.states.features.compact()
    assert compact.state_count == bank.states.features.state_count
    with pytest.raises(ValueError, match="discarded"):
        compact.with_updates({"in.occupants": "3"})
    with pytest.raises(ValueError, match="discarded"):
        _ = compact.source_rows


def test_same_state_can_bind_distinct_weather_and_activity_realizations() -> None:
    states = pd.DataFrame([canonical_row()])
    statistics = pd.DataFrame(
        [{f"{name}.mean": mean for name in ACTIVITY_NAMES} for mean in (0.2, 0.4)]
    )
    weather = torch.tensor([20.0, 50.0, 2.0, 100.0, 60.0, 40.0]).expand(2, 8760, -1).clone()
    weather[1, :, 0] = -5
    prepared_weather = PreparedWeather.from_hourly(weather)
    refs = PreparedObservations(torch.tensor([0, 0]), torch.tensor([0, 1]), torch.tensor([0, 1]))
    layout = StaticLayout.build()
    compiled = refs.compile(states, statistics, prepared_weather.climate, layout)
    activities = Activities.from_raw(
        torch.full((2, 21, 11), 0.2),
        torch.full((2, 21), 0.5),
        torch.ones((2, 12), dtype=torch.bool),
    )
    bank = ResidentFeatures.from_tensors(
        compiled,
        activities,
        torch.arange(1000, 1021).expand(2, -1),
        torch.tensor([0, 1]),
        weather_values=weather_at_quarters(
            weather, torch.tensor([0, 1]), torch.arange(1000, 1021).expand(2, -1)
        ),
        control_weather_rows=torch.tensor([0, 1]),
        control_daily_temperature_c=prepared_weather.climate.daily_temperature_c,
    )
    together = bank.batch(torch.tensor([0, 1]))
    for index in (0, 1):
        single = PreparedObservations(
            torch.tensor([0]), torch.tensor([index]), torch.tensor([index])
        )
        cache = single.compile(states, statistics, prepared_weather.climate, layout)
        separate = ResidentFeatures.from_tensors(
            cache,
            Activities.from_raw(
                activities.values[index : index + 1],
                activities.occupancy_fraction[index : index + 1],
                activities.available[index : index + 1],
            ),
            torch.arange(1000, 1021)[None],
            torch.tensor([0]),
            weather_values=weather_at_quarters(
                weather, torch.tensor([index]), torch.arange(1000, 1021)[None]
            ),
            control_weather_rows=torch.tensor([index]),
            control_daily_temperature_c=prepared_weather.climate.daily_temperature_c,
        ).batch(torch.tensor([0]))
        for combined, independent in zip(tensors(together), tensors(separate), strict=True):
            torch.testing.assert_close(combined[index : index + 1], independent, equal_nan=True)
    assert not torch.equal(together.inputs.dynamic[0], together.inputs.dynamic[1])
    assert not torch.equal(together.context.prescribed_w[0], together.context.prescribed_w[1])


def test_operating_weather_changes_do_not_rebind_construction_or_dr_climate() -> None:
    row = canonical_row(
        **{
            "state": "DC",
            "bldg_id": 123,
            "in.demand_flexibility_hvac": (
                "Pre-peak Load Shifting, 2F Offset, 4hr Pre-peak Duration"
            ),
            "in.demand_flexibility_random_shift": "0 minutes",
        }
    )
    original = resident([row], [0])
    # One complete winter day includes every preconditioning/event interval.
    original = replace(
        original,
        activity_values=original.activity_values[:, :1].expand(-1, 96, -1),
        weather_values=original.weather_values[:, :1].expand(-1, 96, -1).clone(),
        anchors=torch.tensor([15 * 96 + 95]),
        control_daily_temperature_c=torch.full((1, 365), 5.0),
    )
    future = replace(original, weather_values=original.weather_values + 10)
    index = torch.tensor([0])
    before, after = original.batch(index, history_steps=96), future.batch(index, history_steps=96)
    torch.testing.assert_close(after.inputs.dynamic[..., :6], before.inputs.dynamic[..., :6] + 10)
    torch.testing.assert_close(
        after.inputs.dynamic[..., 6:], before.inputs.dynamic[..., 6:], rtol=0, atol=0
    )
    torch.testing.assert_close(
        after.context.prescribed_w, before.context.prescribed_w, rtol=0, atol=0
    )
    torch.testing.assert_close(
        after.inputs.static, before.inputs.static, rtol=0, atol=0, equal_nan=True
    )
    # Changing the actual control climate changes DR: the separation is functional.
    warm_control = replace(original, control_daily_temperature_c=torch.full((1, 365), 25.0))
    assert not torch.equal(
        warm_control.batch(index, history_steps=96).inputs.dynamic[..., 6:],
        before.inputs.dynamic[..., 6:],
    )


def test_prealigned_current_weather_matches_reference_and_filters_with_windows() -> None:
    bank = resident([canonical_row()], [0, 0, 0])
    hourly = torch.arange(8760 * 6, dtype=torch.float32).reshape(1, 8760, 6) / 1000
    quarters = torch.stack([torch.arange(1000 + shift, 1021 + shift) for shift in (0, 96, 192)])
    bank = replace(
        bank,
        weather_values=weather_at_quarters(hourly, torch.zeros(3, dtype=torch.long), quarters),
        anchors=quarters[:, -1],
    )
    indices, endpoints = torch.tensor([2, 0, 2]), torch.tensor([18, 20, 16])
    expected_quarters = quarters[indices, :1] + endpoints[:, None] - torch.arange(16, -1, -1)
    expected = weather_at_quarters(hourly, torch.zeros(3, dtype=torch.long), expected_quarters)
    torch.testing.assert_close(
        bank.batch(indices, endpoints).inputs.dynamic[..., :6], expected, rtol=0, atol=0
    )
    bank.weather_values[1, 0, 0] = torch.nan
    admitted, report = bank.admit()
    assert report.accepted_indices.tolist() == [0, 2]
    torch.testing.assert_close(admitted.weather_values, bank.weather_values[[0, 2]])
