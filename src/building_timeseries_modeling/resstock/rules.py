"""Batched prescribed-load rules from ResStock ``2025_Release_1``.

This implementation covers operational calculations with known occupant counts and
the modern (>=2019A) appliance equations. It does not parse energy models or
reconstruct their expanded schedule channels. Inputs are independent resolved
ratings/options, with one tensor of shape [B] per parameter. All arithmetic stays
on the input device. Call ``validate_parameters`` once at the loading boundary;
``derive_state`` performs no tensor-to-Python value conversions.

Sources under resources/hpxml-measures/HPXMLtoOpenStudio/resources/ in
https://github.com/NatLabRockies/resstock/tree/2025_Release_1:
  hotwater_appliances.rb: 563-616, 627-694, 726-809, 844-907, 1195-1231.
  defaults.rb: 4617-4634, 6807-6816, 6826-6880, 7054-7065.
  lighting.rb: 217-250, 305-343; hvac.rb: 1514-1568.
  internal_gains.rb: 14-70; model.rb: 236-249; unit_conversions.rb: 28.

Output annual energies are prescribed normalization budgets, not simulated energy
labels. Fixture volume is mixed water, kept separate from appliance hot water.
Distribution waste, shared-water-heater allocation and solar fractions are not
included. Refrigerator and other extra loads are outside this bounded subset.
"""

from collections.abc import Mapping

import torch
from torch import Tensor

RULE_VERSION = "resstock-2025_Release_1-operational-loads-v0"
END_USES = (
    "clothes_washer",
    "clothes_dryer",
    "dishwasher",
    "cooking_range",
    "plug_loads_other",
    "plug_loads_tv",
    "lighting_interior",
    "lighting_garage",
    "ceiling_fan",
)
GAIN_COMPONENTS = ("radiant", "convective", "latent", "lost", "visible")
HOT_WATER_END_USES = ("clothes_washer", "dishwasher")
DWELLING_TYPES = ("single_family_detached", "single_family_attached", "apartment", "manufactured")
THERM_TO_KWH = 29.307107017222222
BTU_TO_KWH = THERM_TO_KWH / 100000.0

REQUIRED_PARAMETERS = (
    "occupants",
    "bedrooms",
    "floor_area_ft2",
    "garage_area_ft2",
    "dwelling_type",
    "cw_present",
    "cw_rated_annual_kwh",
    "cw_label_electric_rate",
    "cw_label_gas_rate",
    "cw_label_annual_gas_cost",
    "cw_label_usage",
    "cw_capacity",
    "cw_imef",
    "cd_present",
    "cd_cef",
    "cd_is_electric",
    "cd_is_vented",
    "dw_present",
    "dw_rated_annual_kwh",
    "dw_label_electric_rate",
    "dw_label_gas_rate",
    "dw_label_annual_gas_cost",
    "dw_label_usage",
    "dw_place_setting_capacity",
    "cooking_present",
    "cooking_is_electric",
    "cooking_is_induction",
    "cooking_is_convection",
    "lighting_interior_cfl_fraction",
    "lighting_interior_lfl_fraction",
    "lighting_interior_led_fraction",
    "lighting_garage_cfl_fraction",
    "lighting_garage_lfl_fraction",
    "lighting_garage_led_fraction",
    "ceiling_fan_count",
    "ceiling_fan_power_w",
    "ceiling_fan_active_month_fraction",
    "fixtures_low_flow_fraction",
)
# These defaults are constructor constants, not imputations for unknown options.
OPTIONAL_DEFAULTS = {
    "cw_usage_multiplier": 1.0,
    "cd_usage_multiplier": 1.0,
    "dw_usage_multiplier": 1.0,
    "cooking_usage_multiplier": 1.0,
    "plug_other_usage_multiplier": 1.0,
    "plug_tv_usage_multiplier": 1.0,
    "plug_other_sensible_fraction": 0.855,
    "plug_other_latent_fraction": 0.045,
    "plug_tv_sensible_fraction": 1.0,
    "plug_tv_latent_fraction": 0.0,
    "lighting_interior_usage_multiplier": 1.0,
    "lighting_garage_usage_multiplier": 1.0,
    "fixtures_usage_multiplier": 1.0,
    "general_water_use_usage_multiplier": 1.0,
    "cw_in_modeled_space": 1.0,
    "cd_in_modeled_space": 1.0,
    "dw_in_modeled_space": 1.0,
    "cooking_in_modeled_space": 1.0,
}


def _parameters(params: Mapping[str, Tensor]) -> dict[str, Tensor]:
    missing = sorted(set(REQUIRED_PARAMETERS).difference(params))
    if missing:
        raise ValueError(f"Missing canonical constructor parameters: {', '.join(missing)}")
    ref = params["occupants"]
    if ref.ndim != 1 or ref.dtype not in (torch.float32, torch.float64):
        raise ValueError("occupants must be a float32 or float64 tensor of shape [B]")
    names = (*REQUIRED_PARAMETERS, *OPTIONAL_DEFAULTS)
    result = {}
    for name in names:
        if name not in params:
            result[name] = torch.full_like(ref, OPTIONAL_DEFAULTS[name])
            continue
        value = params[name]
        if value.shape != ref.shape or value.device != ref.device:
            raise ValueError(f"{name} must have shape {tuple(ref.shape)} on {ref.device}")
        result[name] = value.to(dtype=ref.dtype)
    return result


def validate_parameters(params: Mapping[str, Tensor]) -> None:
    """Check the supported numeric domain once, outside the repeated GPU path."""
    p = _parameters(params)
    for name, value in p.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} contains missing or non-finite values")
        if bool((value < 0).any()):
            raise ValueError(f"{name} must be nonnegative")
    kind = p["dwelling_type"]
    if bool(((kind > 3) | (kind != kind.floor())).any()):
        raise ValueError("dwelling_type must be 0=SFD, 1=SFA, 2=apartment, or 3=manufactured")
    for name, value in p.items():
        is_flag = name.endswith(("_present", "_in_modeled_space")) or "_is_" in name
        if is_flag and bool(((value != 0) & (value != 1)).any()):
            raise ValueError(f"{name} must contain only 0 or 1")
        if name.endswith("_fraction") and bool((value > 1).any()):
            raise ValueError(f"{name} must be at most one")
    for prefix in ("lighting_interior", "lighting_garage"):
        total = torch.stack([p[f"{prefix}_{lamp}_fraction"] for lamp in ("cfl", "lfl", "led")]).sum(
            0
        )
        if bool((total > 1.000001).any()):
            raise ValueError(f"{prefix} lamp fractions sum to more than one")
    for prefix in ("plug_other", "plug_tv"):
        total = p[f"{prefix}_sensible_fraction"] + p[f"{prefix}_latent_fraction"]
        if bool((total > 1.000001).any()):
            raise ValueError(f"{prefix} sensible/latent fractions sum to more than one")
    occupied = p["occupants"] > 0
    cw_active = occupied & ((p["cw_present"] > 0) | (p["cd_present"] > 0))
    dw_active = occupied & (p["dw_present"] > 0)
    for prefix, active, names in (
        (
            "cw",
            cw_active,
            ("label_electric_rate", "label_gas_rate", "label_usage", "capacity", "imef"),
        ),
        (
            "dw",
            dw_active,
            ("label_electric_rate", "label_gas_rate", "label_usage", "place_setting_capacity"),
        ),
        ("cd", occupied & (p["cd_present"] > 0), ("cef",)),
    ):
        for suffix in names:
            if bool((active & (p[f"{prefix}_{suffix}"] <= 0)).any()):
                raise ValueError(f"{prefix}_{suffix} must be positive for active equipment")
    for prefix, active, gas, electric in (
        ("cw", cw_active, 0.3914, 0.0178),
        ("dw", dw_active, 0.5497, 0.02504),
    ):
        denominator = (
            p[f"{prefix}_label_electric_rate"] * gas - p[f"{prefix}_label_gas_rate"] * electric
        )
        if bool((active & (denominator.abs() <= 1e-10)).any()):
            raise ValueError(f"{prefix} label rates give a singular appliance-energy equation")
    if bool(((p["cd_present"] > 0) & (p["cw_present"] == 0)).any()):
        raise ValueError("The supported constructor requires a clothes washer for a clothes dryer")


def derive_state(params: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Derive semantic magnitudes and gains, vectorized over the whole batch.

    Gain fractions have shape [B,9,5] in ``GAIN_COMPONENTS`` order. They refer
    to the appliance's assigned modeled space, not necessarily conditioned space.
    Location categories must remain in the model's static inputs. People retain
    the constructor's two separately named People-definition parameters because
    their API semantics differ from electric-equipment gain fractions.
    """
    p = _parameters(params)
    n = p["occupants"]
    zero = torch.zeros_like(n)
    one = torch.ones_like(n)
    occupied = n > 0

    def active_value(name: str, active: Tensor, neutral: float = 1.0) -> Tensor:
        return torch.where(active, p[name], torch.full_like(n, neutral))

    def enabled(value: Tensor, present: Tensor) -> Tensor:
        # Upstream appliance functions explicitly clamp negative annual amounts.
        return torch.where(occupied & (present > 0), value.clamp_min(0), zero)

    # Equivalent bedrooms: Defaults.get_equivalent_nbeds, operational branch.
    kind = p["dwelling_type"].to(torch.int64)
    nbeds_eq = (
        n.new_tensor([-2.19, -1.98, -1.36, -1.26])[kind]
        + n.new_tensor([2.08, 1.89, 1.49, 1.61])[kind] * n
    )

    # Washer: label appliance electricity excludes the water-heating component.
    cw_on = occupied & (p["cw_present"] > 0)
    cw_capacity = active_value("cw_capacity", cw_on)
    cw_imef = active_value("cw_imef", cw_on)
    cw_e_rate = active_value("cw_label_electric_rate", cw_on)
    cw_g_rate = active_value("cw_label_gas_rate", cw_on)
    cw_lcy = active_value("cw_label_usage", cw_on) * 52.0
    cw_acy = (123.0 + 61.0 * n) * (3.0 * 2.08 + 1.59) / (cw_capacity * 2.08 + 1.59)
    cw_appliance = (
        p["cw_label_annual_gas_cost"] * 0.3914 / cw_g_rate - p["cw_rated_annual_kwh"] * 0.0178
    ) / (cw_e_rate * 0.3914 / cw_g_rate - 0.0178)
    cw_e = enabled(cw_appliance / cw_lcy * cw_acy * p["cw_usage_multiplier"], p["cw_present"])
    cw_gpd = enabled(
        (p["cw_rated_annual_kwh"] - cw_appliance)
        * 0.0178
        * cw_acy
        / 365.0
        * p["cw_usage_multiplier"],
        p["cw_present"],
    )

    # Dryer: residual moisture and adjusted annual cycles depend on the washer.
    cd_on = occupied & (p["cd_present"] > 0)
    rmc = (0.97 * cw_capacity / cw_imef - p["cw_rated_annual_kwh"] / 312.0) / (
        (2.0104 * cw_capacity + 1.4242) * 0.455
    ) + 0.04
    dryer_base = (rmc - 0.04) * 100.0 / 55.5 * 8.45 / active_value("cd_cef", cd_on) * cw_acy
    cd_electric = p["cd_is_electric"] > 0
    cd_e = enabled(
        torch.where(cd_electric, dryer_base, dryer_base * 0.07 * (3.73 / 3.30))
        * p["cd_usage_multiplier"],
        p["cd_present"],
    )
    cd_f = enabled(
        torch.where(cd_electric, zero, dryer_base * 3412.0 * 0.93 * (3.73 / 3.30) / 100000.0)
        * p["cd_usage_multiplier"]
        * THERM_TO_KWH,
        p["cd_present"],
    )

    # Dishwasher: rated use includes water heating; split using the label rates.
    dw_on = occupied & (p["dw_present"] > 0)
    dw_e_rate = active_value("dw_label_electric_rate", dw_on)
    dw_g_rate = active_value("dw_label_gas_rate", dw_on)
    dw_lcy = active_value("dw_label_usage", dw_on) * 52.0
    dw_kwh_cycle = (
        (p["dw_label_annual_gas_cost"] * 0.5497 / dw_g_rate - p["dw_rated_annual_kwh"] * 0.02504)
        / (dw_e_rate * 0.5497 / dw_g_rate - 0.02504)
        / dw_lcy
    )
    dw_cycles = (91.0 + 30.0 * n) * 12.0 / active_value("dw_place_setting_capacity", dw_on)
    dw_e = enabled(dw_kwh_cycle * dw_cycles * p["dw_usage_multiplier"], p["dw_present"])
    dw_gpd = enabled(
        (p["dw_rated_annual_kwh"] - dw_kwh_cycle * dw_lcy)
        * 0.02504
        * dw_cycles
        / 365.0
        * p["dw_usage_multiplier"],
        p["dw_present"],
    )

    induction_factor = torch.where(p["cooking_is_induction"] > 0, one * 0.91, one)
    convection_factor = torch.where(p["cooking_is_convection"] > 0, one * 0.95, one)
    cook_electric = p["cooking_is_electric"] > 0
    cook_e = enabled(
        torch.where(
            cook_electric,
            induction_factor * convection_factor * (331.0 + 39.0 * nbeds_eq),
            22.6 + 2.7 * nbeds_eq,
        )
        * p["cooking_usage_multiplier"],
        p["cooking_present"],
    )
    cook_f = enabled(
        torch.where(cook_electric, zero, convection_factor * (22.6 + 2.7 * nbeds_eq))
        * p["cooking_usage_multiplier"]
        * THERM_TO_KWH,
        p["cooking_present"],
    )

    cfa = p["floor_area_ft2"]
    other = (
        n.new_tensor([786.9, 654.9, 706.6, 1795.1])[kind]
        + n.new_tensor([241.8, 206.5, 149.3, 0.0])[kind] * n
        + n.new_tensor([0.33, 0.21, 0.10, 0.0])[kind] * cfa
    )
    tv = (
        n.new_tensor([334.0, 283.9, 190.3, 99.9])[kind]
        + n.new_tensor([92.2, 80.1, 81.0, 129.6])[kind] * n
        + n.new_tensor([0.06, 0.07, 0.11, 0.21])[kind] * cfa
    )

    def lighting_adjustment(prefix: str) -> Tensor:
        fluorescent = p[f"{prefix}_cfl_fraction"] + p[f"{prefix}_lfl_fraction"]
        led = p[f"{prefix}_led_fraction"]
        return 1.0 - fluorescent - led + fluorescent * 0.25 + led / 6.0

    interior = (
        (0.9 / 0.925 * lighting_adjustment("lighting_interior") + 0.1)
        * (455.0 + 0.8 * cfa)
        * p["lighting_interior_usage_multiplier"]
    )
    garage = (
        100.0
        * lighting_adjustment("lighting_garage")
        * p["lighting_garage_usage_multiplier"]
        * (p["garage_area_ft2"] > 0)
    )
    ceiling = (
        p["ceiling_fan_count"]
        * p["ceiling_fan_power_w"]
        * 10.5
        * 365.0
        / 1000.0
        * p["ceiling_fan_active_month_fraction"]
    )
    electricity = torch.stack(
        (
            cw_e,
            cd_e,
            dw_e,
            cook_e,
            enabled(other * p["plug_other_usage_multiplier"], one),
            enabled(tv * p["plug_tv_usage_multiplier"], one),
            enabled(interior, one),
            enabled(garage, one),
            enabled(ceiling, one),
        ),
        dim=-1,
    )
    fuel = torch.stack((zero, cd_f, zero, cook_f, zero, zero, zero, zero, zero), dim=-1)

    def equipment_gains(sensible: Tensor, latent: Tensor, in_space: Tensor) -> Tensor:
        sensible = sensible * in_space
        latent = latent * in_space
        return torch.stack(
            (0.6 * sensible, 0.4 * sensible, latent, 1.0 - sensible - latent, zero), dim=-1
        )

    dryer_lost = torch.where(p["cd_is_vented"] > 0, one * 0.85, zero)
    cook_sens = torch.where(cook_electric, one * 0.72, one * 0.64)
    light_gains = torch.stack((one * 0.6, one * 0.2, zero, zero, one * 0.2), dim=-1)
    fractions = torch.stack(
        (
            equipment_gains(one * 0.27, one * 0.03, p["cw_in_modeled_space"]),
            equipment_gains(
                0.9 * (1.0 - dryer_lost), 0.1 * (1.0 - dryer_lost), p["cd_in_modeled_space"]
            ),
            equipment_gains(one * 0.30, one * 0.30, p["dw_in_modeled_space"]),
            equipment_gains(cook_sens, 0.8 - cook_sens, p["cooking_in_modeled_space"]),
            equipment_gains(
                p["plug_other_sensible_fraction"], p["plug_other_latent_fraction"], one
            ),
            equipment_gains(p["plug_tv_sensible_fraction"], p["plug_tv_latent_fraction"], one),
            light_gains,
            light_gains,
            torch.stack((one * 0.558, one * 0.442, zero, zero, zero), dim=-1),
        ),
        dim=1,
    )

    fixtures = (
        (-4.84 + 18.6 * n).clamp_min(0)
        * (1.0 - 0.05 * p["fixtures_low_flow_fraction"])
        * p["fixtures_usage_multiplier"]
    )
    general_water = torch.stack((-1227.0 - 409.0 * nbeds_eq, 1245.0 + 415.0 * nbeds_eq), dim=-1)
    general_water = torch.where(occupied[:, None], general_water, zero[:, None])
    general_water = (
        general_water * (365.0 * BTU_TO_KWH) * p["general_water_use_usage_multiplier"][:, None]
    )
    return {
        "annual_electric_kwh": electricity,
        "annual_fuel_kwh": fuel,
        "hot_water_gpd": torch.stack((cw_gpd, dw_gpd), dim=-1),
        "fixtures_mixed_water_gpd": fixtures,
        "gain_fractions": fractions,
        "people_count": n,
        "people_activity_w_per_person": one * (400.0 * BTU_TO_KWH * 1000.0),
        "people_sensible_fraction": one * (3716.0 / 6600.0),
        "people_radiant_parameter": one * (0.558 * 3716.0 / 6600.0),
        "general_water_sensible_latent_kwh": general_water,
    }
