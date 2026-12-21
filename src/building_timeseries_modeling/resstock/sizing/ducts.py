"""Batched ASHRAE 152 delivery effectiveness and source duct-load iterations."""

import torch
from torch import Tensor

from .psychrometrics import enthalpy_c


def duct_loads(
    heat: Tensor,
    sensible: Tensor,
    latent: Tensor,
    delta: Tensor,
    acf: Tensor,
    grains: Tensor,
    t_heat: Tensor,
    t_cool: Tensor,
    p: dict[str, Tensor],
    climate: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Added heat/sensible/latent loads; tensors only, 50-iteration source limit.

    Inputs already include system served fractions. Geometry preparation supplies
    area/R-value, leakage fractions and regain. Converged rows retain their states.
    """
    outdoor_w, hin, density = climate.unbind(1)
    cp = 0.2399
    a_s, a_r = 1 - p["duct_leak_s"], 1 - p["duct_leak_r"]
    regain = p["duct_regain"]

    def conduction(flow: Tensor) -> tuple[Tensor, Tensor]:
        return (
            (-p["duct_ua_s"] / (60 * flow * density * cp)).exp(),
            (-p["duct_ua_r"] / (60 * flow * density * cp)).exp(),
        )

    def corrected(de: Tensor, b_r: Tensor, dt_r: Tensor, dt_e: Tensor) -> Tensor:
        return (de + regain * (1 - de) + b_r * regain * (a_r - 1) * dt_r / dt_e).clamp(0.25, 1)

    initial = heat.clamp_min(1e-9)
    load = initial.clone()
    old_de = torch.ones_like(load)
    active = heat > 0
    for i in range(50):
        flow = load / (1.1 * acf * p["heat_supply_delta"])
        b_s, b_r = conduction(flow)
        dt_e = load / (60 * flow * density * cp)
        dt_r = 70 - t_heat
        de = a_s * b_s - a_s * b_s * (1 - a_r * b_r) * dt_r / dt_e - a_s * (1 - b_s) * dt_r / dt_e
        de = corrected(de, b_r, dt_r, dt_e)
        if i:
            de = (de + old_de) / 2
        next_load = initial / de
        change = ((next_load - load) / load).abs()
        load, old_de = torch.where(active, next_load, load), torch.where(active, de, old_de)
        active = active & (change > 0.001)
        if not active.any():
            break
    heat_added = torch.where(heat > 0, load - initial, 0.0)

    initial_total = (sensible + latent).clamp_min(1e-9)
    total = initial_total.clone()
    flow = sensible.clamp_min(1e-9) / (1.1 * acf * delta)
    q_r = p["duct_leak_r"] * flow
    old_de = torch.ones_like(total)
    active = sensible > 0
    hr = enthalpy_c((t_cool - 32) / 1.8, outdoor_w) * (3412.141633127942 / 1000 / 3600) * 0.45359237
    for i in range(50):
        current_lat = latent + (0.68 * acf * q_r * grains).clamp_min(0)
        current_sens = total - current_lat
        flow = current_sens / (1.1 * acf * delta)
        b_s, b_r = conduction(flow)
        q_r_new = p["duct_leak_r"] * flow
        dt_e = current_sens / (60 * flow * density * cp)
        dt_r = 75 - t_cool
        de = (a_s * 60 * flow * density / (-total)) * (
            -total / (60 * flow * density)
            + (1 - a_r) * (hr - hin)
            + a_r * cp * (b_r - 1) * dt_r
            + cp * (b_s - 1) * (75 - delta - t_cool)
        )
        de = corrected(de, b_r, dt_r, -dt_e)
        if i:
            de = (de + old_de) / 2
        next_total = sensible / de + latent / de
        change = ((next_total - total) / total).abs()
        total, old_de, q_r = (
            torch.where(active, n, o)
            for n, o in ((next_total, total), (de, old_de), (q_r_new, q_r))
        )
        active = active & (change > 0.001)
        if not active.any():
            break
    return (
        heat_added,
        torch.where(sensible > 0, sensible / old_de - sensible, 0.0),
        torch.where(sensible > 0, latent / old_de - latent, 0.0),
    )
