"""Canonical whole-building fans: ASHRAE 62.2 defaults and Manual J loads.

Pinned defaults.rb/get_mech_vent_flow_rate_for_vent_fan and airflow.rb recovery
calculations. Fan defaults use annual weather shielding, not design infiltration.
"""

import torch
from torch import Tensor

from .equipment import round_half_up
from .psychrometrics import enthalpy_c


def recovery(sensible: Tensor, total: Tensor) -> tuple[Tensor, Tensor]:
    """Apparent sensible and latent effectiveness; source 1 W/cfm fan default."""

    # Work per unit cfm: fan power/flow is exactly 1 for canonical ERV/HRV.
    def mass(t: float, w: float) -> float:
        ratio = 18.02 / 28.97
        density = ratio * 14.692 / (ratio + w) * 0.185 / (1.9858 / 28.97)
        density /= t * 1.8 + 32 + 459.67
        return density * 16.02 / 2118.880003289315

    rise = 1 / (mass(0, 0.0028) * 1006)
    apparent = sensible + (sensible + 1) * rise / 22
    gross = apparent - rise / 22
    out_t = 35 - gross * 11 + 1 / (mass(35, 0.0178) * 1006)
    hin = enthalpy_c(torch.full_like(total, 35), torch.full_like(total, 0.0178))
    hexh = enthalpy_c(torch.full_like(total, 24), torch.full_like(total, 0.0092))
    hout = hin - total * (hin - hexh) - (total + 1) / mass(35, 0.0178)
    wout = (hout / 1000 - 1.006 * out_t) / (2501 + 1.86 * out_t)
    latent = ((wout - 0.0178) / (0.0092 - 0.0178)).clamp_min(0)
    return apparent, torch.where(total > 0, latent, 0)


def fan_flow(p: dict[str, Tensor], wsf: Tensor) -> Tensor:
    """Source default whole-building fan flow in cfm, including infiltration credit."""
    active = p["vent_type"] > 0
    balanced = p["vent_type"] >= 3
    sla = p["ach50"] * 0.283316 * 4**0.65 / (50**0.65 * 60 * 144)
    sla = sla * p["infiltration_volume"] / p["cfa"]
    nl = 1000 * sla * (p["infiltration_height"] / 8.202) ** 0.4
    qinf = nl * wsf * p["cfa"] * 8.202 / 60 * p["a_ext"]
    qtot = (p["bedrooms"] + 1) * 7.5 + 0.03 * p["cfa"]
    unbalanced = ((qtot**2 - 3 * qinf**2 + 2 * qinf * qtot).clamp_min(0).sqrt() + qtot - qinf) / 2
    fan = torch.where(
        balanced, (qtot - qinf).clamp_min(0), torch.where(qinf >= qtot, 0, unbalanced)
    )
    return round_half_up(fan, 1) * active


def airflows(
    p: dict[str, Tensor], wsf: Tensor, heat: Tensor, cool: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Adjusted infiltration heat/cool cfm and effective ventilation H/S/L cfm."""
    fan = fan_flow(p, wsf)
    balanced = p["vent_type"] >= 3
    imb = torch.where(p["vent_type"] == 1, fan, torch.where(p["vent_type"] == 2, -fan, 0))

    def infiltration(q: Tensor) -> Tensor:
        adjusted = (q**1.5 + imb.sign() * imb.abs() ** 1.5).clamp_min(0) ** 0.67
        return torch.where(imb == 0, q, adjusted)

    oa = torch.where(p["vent_type"] == 1, 0, fan)
    sens, lat = recovery(p["vent_sre"], p["vent_tre"])
    sens, lat = torch.where(balanced, sens, 0), torch.where(balanced, lat, 0)
    return infiltration(heat), infiltration(cool), oa * (1 - sens), oa * (1 - sens), oa * (1 - lat)
