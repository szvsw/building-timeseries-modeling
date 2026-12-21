"""Small semantic feature expansion from sampled rows and joint activity histories.

Sampled rows, installed capacities, construction-climate policy and joint behavior
are source data. Constructor parameters, budgets and histories are disposable
results. No old feature schema,
energy-model file, network client or repository package is used here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, cast

import pandas as pd
import torch
from torch import Tensor

from .airflow_features import decode_airflow, expand_airflow
from .controls import controls
from .dr_controls import decode_dr
from .physical import ModelFeatures, activity_weights, expand_model
from .prescribed import decode_prescribed, expand_prescribed
from .rows import CAPACITY_COLUMNS, decode_rows, option_tables
from .rules import BTU_TO_KWH, END_USES, derive_state, validate_parameters

# Garage lighting shares the interior realization in the supported constructor.
# Occupancy is separate; these eleven drivers can be raw or annual-normalized.
ACTIVITY_NAMES = (
    "clothes_washer",
    "clothes_dryer",
    "dishwasher",
    "cooking_range",
    "plug_loads_other",
    "plug_loads_tv",
    "lighting_interior",
    "ceiling_fan",
    "hot_water_clothes_washer",
    "hot_water_dishwasher",
    "hot_water_fixtures",
)
POWER_DRIVERS = (0, 1, 2, 3, 4, 5, 6, 6, 7)
GALLON_TO_LITRE = 3.785411784
HEAT_GAIN_COMPONENTS = ("radiant", "convective", "latent", "visible")


@dataclass(frozen=True)
class Activities:
    """One joint household realization per example, already aligned to model time.

    ``values`` is [B,T,11]. Ordinary construction accepts annual-normalized rates;
    ``from_raw`` accepts published fractions and uses the states' annual means
    during expansion. The default window is 33 steps (eight hours plus current),
    but any aligned time length is supported.
    ``occupancy_fraction`` is [B,T]. ``available`` is [B,12], the eleven activity
    flags followed by occupancy. Missing channels use zero placeholders plus a
    false flag; they are not declared zero activity. Optional prescribed overrides
    are separate from these ordinary behavior channels.
    """

    values: Tensor
    occupancy_fraction: Tensor
    available: Tensor
    annual_normalized: bool = True

    @classmethod
    def from_raw(
        cls, schedule_fraction: Tensor, occupancy_fraction: Tensor, available: Tensor
    ) -> Activities:
        """Supply compact raw windows; FeatureBatch supplies their annual means."""
        return cls(schedule_fraction, occupancy_fraction, available, annual_normalized=False)

    @property
    def rate_per_hour(self) -> Tensor:
        """Compatibility accessor for callers supplying already-normalized rates."""
        if not self.annual_normalized:
            raise ValueError("Raw activities have no rate until expanded with state means")
        return self.values

    def validate(self) -> None:
        """Explicit boundary checks; never called by the repeated expansion path."""
        if self.values.ndim != 3 or not self.values.is_floating_point():
            raise ValueError("Activity values must be a floating [B,T,11] tensor")
        b, t, c = self.values.shape
        if c != len(ACTIVITY_NAMES) or self.occupancy_fraction.shape != (b, t):
            raise ValueError("Expected activity [B,T,11] and occupancy [B,T]")
        if self.available.shape != (b, c + 1) or self.available.dtype != torch.bool:
            raise ValueError("Expected boolean availability [B,12]")
        for value in (self.occupancy_fraction, self.available):
            if value.device != self.values.device:
                raise ValueError("Activity tensors must share a device")
        if not bool(torch.isfinite(self.values).all()) or bool((self.values < 0).any()):
            raise ValueError("Activity values must be finite and nonnegative")
        occupancy = self.occupancy_fraction
        if not bool(torch.isfinite(occupancy).all()) or bool(
            ((occupancy < 0) | (occupancy > 1)).any()
        ):
            raise ValueError("Occupancy fractions must be finite and between zero and one")

    def to(self, device: str | torch.device) -> Activities:
        return replace(
            self,
            values=self.values.to(device),
            occupancy_fraction=self.occupancy_fraction.to(device),
            available=self.available.to(device),
        )

    def take(self, indices: Tensor) -> Activities:
        return replace(
            self,
            values=self.values[indices],
            occupancy_fraction=self.occupancy_fraction[indices],
            available=self.available[indices],
        )


def normalize_annual_activity(annual: Tensor, *, steps_per_hour: int = 4) -> tuple[Tensor, Tensor]:
    """Normalize a full non-leap year, never an isolated training window.

    Supply the realization BEFORE unavailable-period suppression to preserve the
    constructor's annual energy scale, then apply those masks to the resulting
    rates. Published postprocessed annual series may only approximate that source;
    an importer must declare that distinction. Returns rates and hours of activity.
    An all-zero channel stays zero; availability remains a separate caller fact.
    """
    if annual.ndim != 3 or annual.shape[1] != 8760 * steps_per_hour:
        raise ValueError("Normalization requires [B,full_year_steps,C], not a window")
    full_load_hours = annual.sum(dim=1) / steps_per_hour
    safe = torch.where(full_load_hours > 0, full_load_hours, torch.ones_like(full_load_hours))
    return annual / safe[:, None, :], full_load_hours


def _inverse_activity_hours(annual_means: Tensor) -> Tensor:
    inverse = torch.where(annual_means > 0, (8760.0 * annual_means).reciprocal(), 0.0)
    return torch.where(torch.isfinite(annual_means) & (annual_means >= 0), inverse, torch.nan)


@dataclass(frozen=True)
class FeatureBatch:
    """Sampled rows with a replaceable, deterministic numeric decoding cache.

    Mutate source columns through ``with_updates``; it recompiles every dependent
    default/rating. Never independently edit a derived annual budget or gain split.
    The cache is not the persisted representation. Reusing behavior after a state
    mutation is an explicit conditional scenario, not a newly sampled household.
    """

    _rows: pd.DataFrame
    _values: Tensor
    _names: tuple[str, ...]
    _monthly_temperature_c: Tensor
    _activity_inverse_hours: Tensor | None
    _derived: dict[str, Tensor]
    _model_weights: Tensor
    _has_dr: bool

    @classmethod
    def from_rows(
        cls,
        rows: pd.DataFrame,
        *,
        monthly_temperature_c: Tensor,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> FeatureBatch:
        """Decode inputs once, including optional inclusive DST day-of-year dates.

        Supply both ``dst_start_day`` and ``dst_end_day`` as integers 1..365,
        or both zero to disable DST. Omitting both retains the no-DST default.
        Dates control template selection; supplied activities are already aligned.
        """
        if rows.empty:
            raise ValueError("Provide at least one sampled state")
        source = rows.copy(deep=True)
        parameters = decode_rows(source, device=device, dtype=dtype)
        dst_columns = ["dst_start_day", "dst_end_day"]
        if any(name in source for name in dst_columns):
            if not all(name in source for name in dst_columns):
                raise ValueError("Supply both dst_start_day and dst_end_day")
            dates = cast(
                pd.DataFrame,
                source[dst_columns].apply(pd.to_numeric, errors="coerce"),
            )
            disabled = dates.eq(0).fillna(False).all(axis=1)
            valid = dates.ge(1) & dates.le(365) & dates.mod(1).eq(0)
            if not (disabled | valid.fillna(False).all(axis=1)).all():
                raise ValueError("DST dates must both be integers 1..365, or both zero")
            source[dst_columns] = dates
        else:
            source[dst_columns] = 0
        for name in dst_columns:
            parameters[name] = torch.as_tensor(
                source[name].to_numpy(dtype=float), dtype=dtype, device=device
            )
        monthly = torch.as_tensor(monthly_temperature_c, dtype=dtype, device=device).clone()
        if monthly.shape != (len(source), 12) or not bool(torch.isfinite(monthly).all()):
            raise ValueError("Provide twelve finite construction-climate temperatures per state")
        months = monthly > ((63.0 - 32.0) * 5.0 / 9.0)
        parameters["ceiling_fan_months"] = months
        parameters["ceiling_fan_active_month_fraction"] = months.to(dtype).mean(dim=1)
        parameters.update(decode_dr(source, device=device, dtype=dtype))
        parameters.update(
            decode_prescribed(source, base_parameters=parameters, device=device, dtype=dtype)
        )
        parameters.update(
            decode_airflow(
                source,
                base_parameters=parameters,
                monthly_temperature_c=monthly,
                device=device,
                dtype=dtype,
            )
        )
        validate_parameters(parameters)
        if "vacant" in parameters and not torch.equal(
            parameters["vacant"].bool(), parameters["occupants"] == 0
        ):
            raise ValueError("Vacancy and occupant count disagree")
        # One packed gather per example batch, rather than a GPU gather for every
        # field. Statuses unused by these transforms stay in the source rows.
        names = tuple(
            name
            for name, value in parameters.items()
            if value.ndim == 1 and (not name.endswith("__status") or "capacity" in name)
        )
        values = torch.stack([parameters[name].to(dtype) for name in names], dim=1)
        # Annual means are properties of the supplied behavior realization. They
        # are joined to states once, never recalculated from a selected window.
        mean_columns = [f"{name}.mean" for name in ACTIVITY_NAMES]
        inverse_hours = None
        if any(name in source for name in mean_columns):
            means = cast(
                pd.DataFrame,
                source.reindex(columns=mean_columns).apply(pd.to_numeric, errors="coerce"),
            )
            for name in ACTIVITY_NAMES:
                if f"{name}.status" in source:
                    status = source[f"{name}.status"]
                    valid = (status.eq("ok") & means[f"{name}.mean"].gt(0)) | (
                        status.eq("zero") & means[f"{name}.mean"].eq(0)
                    )
                    means.loc[~valid.fillna(False), f"{name}.mean"] = float("nan")
            mean_values = torch.as_tensor(means.to_numpy(dtype=float), dtype=dtype, device=device)
            inverse_hours = _inverse_activity_hours(mean_values)
        derived = derive_state(parameters)
        return cls(
            source,
            values,
            names,
            monthly,
            inverse_hours,
            derived,
            activity_weights(parameters, derived, inverse_hours),
            bool(parameters["dr_enabled"].any()),
        )

    @property
    def state_count(self) -> int:
        return len(self._values)

    @property
    def device(self) -> torch.device:
        return self._values.device

    @property
    def resident_bytes(self) -> int:
        """Tensor payload only; excludes retained source DataFrame and allocator overhead."""
        buffers = [self._values, self._monthly_temperature_c, self._model_weights]
        buffers.extend(self._derived.values())
        if self._activity_inverse_hours is not None:
            buffers.append(self._activity_inverse_hours)
        return sum(value.numel() * value.element_size() for value in buffers)

    @property
    def source_rows(self) -> pd.DataFrame:
        """Copy of authoritative source facts, unavailable after ``compact``."""
        if self._rows.empty:
            raise ValueError("Source rows were discarded; prepare a new batch to change facts")
        return self._rows.copy(deep=True)

    def compact(self) -> FeatureBatch:
        """Drop host source rows without copying tensor buffers; expansion stays available.

        Treat the returned cache as read-only. Source edits require preparing a
        new batch and re-screening its resident activity windows.
        """
        return replace(self, _rows=pd.DataFrame())

    def with_updates(self, changes: dict[str, Any]) -> FeatureBatch:
        """Change sampled choices and rederive this subset's dependent quantities.

        Equipment replacement/sizing choices require an explicit capacity decision.
        Geometry/envelope/household counterfactuals retain installed capacities.
        Updating unavailable duration discards stale dated realizations unless a
        replacement is supplied. Changing occupants also reconciles vacancy.
        """
        if self._rows.empty:
            raise ValueError("Source rows were discarded; prepare a new batch to change facts")
        unknown = set(changes).difference(self._rows.columns)
        if unknown:
            raise ValueError(f"Unknown source columns: {sorted(unknown)}")
        supported = (
            set(option_tables()["option_maps"])
            | set(CAPACITY_COLUMNS.values())
            | {
                "in.geometry_floor_area",
                "in.hvac_heating_type",
                "in.hvac_cooling_type",
                "in.heating_unavailable_period",
                "in.cooling_unavailable_period",
                "in.vacancy_status",
                "upgrade.demand_flexibility_hvac",
                "in.demand_flexibility_hvac",
                "in.demand_flexibility_random_shift",
                "dst_start_day",
                "dst_end_day",
                "in.misc_gas_fireplace",
                "in.misc_gas_grill",
                "in.misc_gas_lighting",
                "in.misc_pool",
                "in.misc_pool_pump",
                "in.misc_pool_heater",
                "in.misc_hot_tub_spa",
                "in.misc_well_pump",
                "in.hot_water_distribution",
                "in.power_outage",
                "in.natural_ventilation",
                "in.mechanical_ventilation",
                "out.params.flow_rate_mechanical_ventilation..cfm",
                "out.params.window_area..ft2",
            }
        )
        if unsupported := set(changes).difference(supported):
            raise ValueError(f"Mutation outside the supported source rules: {sorted(unsupported)}")
        for mode in ("heating", "cooling"):
            equipment_fields = {f"in.hvac_{mode}_type", f"in.hvac_{mode}_autosizing_factor"}
            if mode == "heating":
                equipment_fields.add("in.hvac_secondary_heating_type")
            capacity = f"out.capacity.{mode}..btu_per_hr"
            if equipment_fields.intersection(changes) and capacity not in changes:
                raise ValueError(
                    f"Equipment/sizing mutation requires an explicit {capacity} update"
                )
        rows = self._rows.assign(**changes)
        if "upgrade.demand_flexibility_hvac" in changes:
            rows["in.demand_flexibility_hvac"] = changes["upgrade.demand_flexibility_hvac"]
        elif "in.demand_flexibility_hvac" in changes:
            rows = rows.drop(columns=["upgrade.demand_flexibility_hvac"], errors="ignore")
        backup = "out.capacity.heat_pump_backup..btu_per_hr"
        if "in.hvac_heating_type" in changes and backup not in changes:
            raise ValueError(f"Heating equipment mutation requires an explicit {backup} update")
        # Availability belongs to the supplied value, not its previous value.
        for source in changes:
            status = source + "__status"
            if status in rows:
                rows = rows.drop(columns=status)
        for mode in ("heating", "cooling"):
            dates = f"in.{mode}_unavailable_period"
            if f"in.{mode}_unavailable_days" in changes and dates not in changes and dates in rows:
                rows[dates] = pd.NA
            if f"in.{mode}_setpoint" in changes:
                # These columns are resolved climate-season results. Switching
                # their originating option must not retain a stale result.
                season_columns = [f"{mode}_season_{edge}_day" for edge in ("start", "end")]
                rows = rows.drop(columns=[name for name in season_columns if name in rows])
        if "in.vacancy_status" in rows:
            if "in.occupants" in changes and "in.vacancy_status" not in changes:
                counts = cast(pd.Series, pd.to_numeric(rows["in.occupants"], errors="raise"))
                rows["in.vacancy_status"] = counts.gt(0).map({True: "Occupied", False: "Vacant"})
            elif "in.vacancy_status" in changes and "in.occupants" not in changes:
                rows.loc[rows["in.vacancy_status"].eq("Vacant"), "in.occupants"] = "0"
            counts = cast(pd.Series, pd.to_numeric(rows["in.occupants"], errors="raise"))
            if (rows["in.vacancy_status"].eq("Vacant") != counts.eq(0)).any():
                raise ValueError(
                    "Vacancy and occupant count disagree; supply a coherent household choice"
                )
        reference = self._values
        return self.from_rows(
            rows,
            monthly_temperature_c=self._monthly_temperature_c,
            device=reference.device,
            dtype=reference.dtype,
        )

    def to(self, device: str | torch.device) -> FeatureBatch:
        return replace(
            self,
            _values=self._values.to(device),
            _monthly_temperature_c=self._monthly_temperature_c.to(device),
            _activity_inverse_hours=self._activity_inverse_hours.to(device)
            if self._activity_inverse_hours is not None
            else None,
            _derived={name: value.to(device) for name, value in self._derived.items()},
            _model_weights=self._model_weights.to(device),
        )

    def expand_model(
        self,
        activities: Activities,
        quarter_indices: Tensor,
        *,
        state_rows: Tensor,
        dst: Tensor | None = None,
        setpoint_overrides: dict[str, Tensor] | None = None,
        daily_mean_temperature_c: Tensor | None = None,
        annual_means: Tensor | None = None,
        validated: bool = False,
    ) -> ModelFeatures:
        """Expand on the cache's device, optionally binding fresh raw realizations.

        ``annual_means`` is floating [B,11] in ACTIVITY_NAMES order, on the cache
        device, and describes each full-year realization BEFORE clock playback.
        Supply it with raw activities to reuse one decoded building across many
        realizations. It overrides cached means without changing the cache or
        invoking pandas/source decoding. Zero and unknown means retain their
        existing semantics, including the annual-dependent dryer-flow rounding.
        """
        selected = self._values[state_rows]
        # The activity coefficients already contain appliance budgets/partitions.
        # Only control and deterministic-template scalars are needed at runtime.
        parameters = {
            name: selected[:, i]
            for i, name in enumerate(self._names)
            if name.startswith(
                (
                    "heating_",
                    "cooling_",
                    "ceiling_",
                    "dr_",
                    "dst_",
                    "extra_",
                    "airflow_",
                    "occupants",
                    "thermostat_",
                )
            )
        }
        parameters["ceiling_fan_months"] = self._monthly_temperature_c[state_rows] > (
            (63 - 32) * 5 / 9
        )
        inverse = None
        weights = self._model_weights[state_rows]
        if annual_means is not None:
            if activities.annual_normalized:
                raise ValueError("Explicit annual means require raw activities")
            if (
                annual_means.shape != (len(state_rows), len(ACTIVITY_NAMES))
                or not annual_means.is_floating_point()
                or annual_means.device != self.device
            ):
                raise ValueError("Provide floating annual means [B,11] on the feature-cache device")
            inverse = _inverse_activity_hours(annual_means.to(selected.dtype))
            weights = activity_weights(
                {name: selected[:, i] for i, name in enumerate(self._names)},
                {name: value[state_rows] for name, value in self._derived.items()},
                inverse,
            )
        elif not activities.annual_normalized:
            if self._activity_inverse_hours is None:
                raise ValueError("Raw activities require annual schedule means")
            inverse = self._activity_inverse_hours[state_rows]
        return expand_model(
            parameters,
            weights,
            activities.values,
            activities.occupancy_fraction,
            activities.available,
            quarter_indices,
            inverse_hours=inverse,
            validated=validated,
            dst=dst,
            setpoint_overrides=setpoint_overrides,
            daily_mean_temperature_c=daily_mean_temperature_c,
            apply_dr=self._has_dr,
        )

    def expand(
        self,
        activities: Activities,
        quarter_indices: Tensor,
        *,
        state_rows: Tensor,
        dst: Tensor | None = None,
        setpoint_overrides: dict[str, Tensor] | None = None,
        daily_mean_temperature_c: Tensor | None = None,
        include_end_use_gains: bool = False,
    ) -> dict[str, Tensor]:
        """Gather states and expand a whole batch; no per-building Python work."""
        if not activities.annual_normalized:
            if self._activity_inverse_hours is None:
                raise ValueError("Raw activities require <schedule>.mean columns in the states")
            inverse_hours = self._activity_inverse_hours[state_rows]
            # A zero annual mean is meaningful only for an all-zero window.
            # Missing means remain unavailable; no source-data fetch is attempted.
            valid = torch.isfinite(inverse_hours) & (
                (inverse_hours > 0) | (activities.values == 0).all(dim=1)
            )
            activities = Activities(
                activities.values * torch.nan_to_num(inverse_hours)[:, None, :],
                activities.occupancy_fraction,
                torch.cat(
                    (activities.available[:, :-1] & valid, activities.available[:, -1:]), dim=-1
                ),
            )
        selected = self._values[state_rows]
        parameters = {name: selected[:, i] for i, name in enumerate(self._names)}
        parameters["ceiling_fan_months"] = self._monthly_temperature_c[state_rows] > (
            (63.0 - 32.0) * 5.0 / 9.0
        )
        return expand_features(
            parameters,
            activities,
            quarter_indices,
            dst=dst,
            setpoint_overrides=setpoint_overrides,
            daily_mean_temperature_c=daily_mean_temperature_c,
            include_end_use_gains=include_end_use_gains,
            derived={name: value[state_rows] for name, value in self._derived.items()},
        )


def expand_features(
    parameters: dict[str, Tensor],
    activities: Activities,
    quarter_indices: Tensor,
    *,
    dst: Tensor | None = None,
    setpoint_overrides: dict[str, Tensor] | None = None,
    daily_mean_temperature_c: Tensor | None = None,
    include_end_use_gains: bool = False,
    derived: dict[str, Tensor] | None = None,
) -> dict[str, Tensor]:
    """Optional physical expansion from resolved parameters and compact behavior.

    Numeric parameters are an ephemeral result of decoding the sampled rows.
    NaN/valid flags expose an activated end use without a supplied realization.
    Totals cover this module's declared nine-end-use subset, not whole-building
    electricity/fuel or all internal gains. Unmodeled end uses remain omitted.
    """
    derived = derived if derived is not None else derive_state(parameters)
    rates = activities.rate_per_hour
    if quarter_indices.shape != rates.shape[:2]:
        raise ValueError("Quarter indices and activity batch/time axes differ")
    power_indices = torch.tensor(POWER_DRIVERS, device=rates.device)
    power_rates = rates.index_select(-1, power_indices)
    electric = derived["annual_electric_kwh"]
    fuel = derived["annual_fuel_kwh"]
    driver_available = activities.available[:, power_indices]
    electric_valid = driver_available | (electric == 0)
    fuel_valid = driver_available | (fuel == 0)
    power_valid = electric_valid & fuel_valid
    electric_w = electric[:, None, :] * 1000.0 * power_rates
    fuel_w = fuel[:, None, :] * 1000.0 * power_rates
    electric_w = torch.where(electric_valid[:, None, :], electric_w, torch.nan)
    fuel_w = torch.where(fuel_valid[:, None, :], fuel_w, torch.nan)
    total_power = electric_w + fuel_w
    # Lost energy is excluded from heat gains. Garage remains a separate space.
    component_indices = torch.tensor([0, 1, 2, 4], device=rates.device)
    fractions = derived["gain_fractions"].index_select(-1, component_indices)
    garage = torch.zeros(len(END_USES), dtype=torch.bool, device=rates.device)
    garage[7] = True
    clean_power = torch.nan_to_num(total_power)
    conditioned_valid = ~((~power_valid[:, ~garage, None]) & (fractions[:, ~garage] != 0)).any(
        dim=1
    )
    garage_valid = power_valid[:, 7, None] | (fractions[:, 7] == 0)
    conditioned_equipment = torch.einsum(
        "bte,beg->btg", clean_power[..., ~garage], fractions[:, ~garage]
    )
    conditioned_equipment = torch.where(
        conditioned_valid[:, None, :], conditioned_equipment, torch.nan
    )
    garage_equipment = torch.where(
        garage_valid[:, None, :], clean_power[..., 7, None] * fractions[:, None, 7, :], torch.nan
    )

    count = derived["people_count"]
    people_valid = activities.available[:, -1] | (count == 0)
    present = torch.where(
        people_valid[:, None], activities.occupancy_fraction * count[:, None], torch.nan
    )
    metabolic_w = present * derived["people_activity_w_per_person"][:, None]
    sensible = metabolic_w * derived["people_sensible_fraction"][:, None]
    radiant = sensible * derived["people_radiant_parameter"][:, None]
    people_gains = torch.stack(
        (radiant, sensible - radiant, metabolic_w - sensible, torch.zeros_like(sensible)), dim=-1
    )

    # Per-day water volume -> annual volume -> instantaneous litres/second.
    water_gpd = torch.cat(
        (derived["hot_water_gpd"], derived["fixtures_mixed_water_gpd"][:, None]), dim=-1
    )
    water_valid = activities.available[:, 8:11] | (water_gpd == 0)
    water_l_s = water_gpd[:, None, :] * (365.0 * GALLON_TO_LITRE / 3600.0) * rates[..., 8:11]
    water_l_s = torch.where(water_valid[:, None, :], water_l_s, torch.nan)

    capacity_names = (
        "heating_capacity_btu_per_hr",
        "cooling_capacity_btu_per_hr",
        "heat_pump_backup_capacity_btu_per_hr",
    )
    capacity = torch.stack([parameters[name] for name in capacity_names], dim=-1)
    capacity_status = torch.stack(
        [parameters[name + "__status"] for name in capacity_names], dim=-1
    )
    output = {
        "annual_electric_kwh": electric,
        "annual_fuel_kwh": fuel,
        "gain_fractions": derived["gain_fractions"],
        "equipment_electric_w": electric_w,
        "equipment_fuel_w": fuel_w,
        "equipment_valid": power_valid,
        "equipment_electric_valid": electric_valid,
        "equipment_fuel_valid": fuel_valid,
        "conditioned_equipment_gains_w": conditioned_equipment,
        "garage_equipment_gains_w": garage_equipment,
        "conditioned_equipment_gains_valid": conditioned_valid,
        "garage_equipment_gains_valid": garage_valid,
        "people_present": present,
        "people_gains_w": people_gains,
        "people_valid": people_valid,
        "appliance_hot_water_l_s": water_l_s[..., :2],
        "fixtures_mixed_water_l_s": water_l_s[..., 2],
        "water_valid": water_valid,
        "floor_area_m2": parameters["floor_area_ft2"] * 0.09290304,
        "installed_capacity_kw": capacity * BTU_TO_KWH,
        "installed_capacity_status": capacity_status.to(torch.uint8),
    }
    if include_end_use_gains:
        f = derived["gain_fractions"][:, None, :, :]
        output["end_use_energy_partition_w"] = torch.where(f == 0, 0.0, total_power[..., None] * f)
    for name in ("cd_fuel_code", "cooking_fuel_code"):
        output[name] = parameters[name]
    output.update(
        controls(
            parameters,
            quarter_indices,
            dst=dst,
            setpoint_overrides=setpoint_overrides,
            daily_mean_temperature_c=daily_mean_temperature_c,
        )
    )
    output.update(expand_prescribed(parameters, quarter_indices, dst=dst))
    output.update(expand_airflow(parameters, quarter_indices, dst=dst))
    output["conditioned_equipment_gains_w"] += output["mechanical_ventilation_gains_w"]
    output["conditioned_equipment_gains_valid"] &= output["mechanical_ventilation_gains_valid"].all(
        1
    )
    prescribed = torch.cat(
        (
            electric_w,
            output["extra_equipment_electric_w"],
            output["mechanical_ventilation_electric_w"][..., None],
        ),
        dim=-1,
    )
    # Only available terms enter the additive skip. Unknown terms retain their
    # masks above and remain part of the learned residual, never confirmed zero.
    output["known_prescribed_electric_w"] = torch.where(
        torch.isfinite(prescribed), prescribed, 0
    ).sum(-1)
    output["prescribed_electric_complete"] = torch.isfinite(prescribed).all(-1)
    return output
