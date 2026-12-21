"""Batched central-AC Manual S iteration and installation-quality adjustment.

Source algorithms: hvac_sizing.rb and hvac.rb at the pinned ResStock release.
Every iterative state is a tensor; converged rows freeze independently.
"""

from functools import lru_cache

import torch
from torch import Tensor

from .psychrometrics import coil_ao, coil_shr, humidity, humidity_wetbulb, psat


def round_half_up(x: Tensor, digits: int = 0) -> Tensor:
    scale = 10**digits
    return x.sign() * (x.abs() * scale + 0.5).floor() / scale


def airflow(sensible: Tensor, acf: Tensor, dt: Tensor, capacity: Tensor) -> Tensor:
    return torch.minimum(
        torch.maximum(sensible / (1.1 * acf * dt), capacity * 300 / 12000), capacity * 400 / 12000
    )


def single_curve(wb: Tensor, db: Tensor) -> Tensor:
    return (
        3.68637657
        - 0.098352478 * wb
        + 0.000956357 * wb**2
        + 0.005838141 * db
        - 0.0000127 * db**2
        - 0.000131702 * wb * db
    )


@lru_cache(maxsize=8)
def rated_properties(device: str) -> tuple[Tensor, Tensor]:
    """Source-default nominal cfm/ton and gross SHR for three compressor types."""
    cfm = torch.tensor([394.2, 344.1, 400.0, 400.0], dtype=torch.float32, device=device)
    t, p, q, w = (torch.full_like(cfm, v) for v in (80.0, 14.692, 12000.0, 0.01118470))
    shr = cfm.new_tensor([0.73, 0.73, 0.78, 0.73])
    ao = coil_ao(t, p, q, cfm, shr, w)
    return cfm, coil_shr(t, p, q, cfm, ao, w).clamp_max(0.98)


def central_cooling(
    sensible: Tensor,
    latent: Tensor,
    wb: Tensor,
    db: Tensor,
    pressure: Tensor,
    acf: Tensor,
    delta: Tensor,
    compressor: Tensor,
    charge: Tensor,
    flow_defect: Tensor,
    *,
    apply_faults: bool = True,
    mini_split: Tensor | None = None,
    ground_curve: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Net capacity Btu/h, pre-finalization airflow cfm, and source iteration count.

    Compressor code 0/1/2 means single/two/variable speed. Inputs describe only
    active central systems. Autosizing factors are applied by the caller afterward.
    """
    cfm_table, shr_table = rated_properties(str(sensible.device))
    rating = (
        compressor.long() if mini_split is None else torch.where(mini_split, 3, compressor.long())
    )
    rated_cfm, rated_shr = cfm_table[rating], shr_table[rating]
    curve = single_curve(wb, db)
    two = (
        3.466810106
        - 0.091476056 * wb
        + 0.000901205 * wb**2
        + 0.004163355 * db
        - 0.00000919 * db**2
        - 0.000110829 * wb * db
    )
    variable = (
        curve
        / single_curve(torch.full_like(wb, 67.0), db)
        * (1 + (1 - 1.033) / (95 - 82) * (db - 95))
    )
    curve = torch.where(compressor == 1, two, torch.where(compressor == 2, variable, curve))
    if ground_curve is not None:
        curve = ground_curve
        rated_cfm, rated_shr = torch.full_like(curve, 400), torch.full_like(curve, 0.73)
    total = sensible + latent
    capacity = total / curve
    rated_flow = capacity / 12000 * rated_cfm
    rated_t, rated_p = torch.full_like(total, 80.0), torch.full_like(total, 14.692)
    rated_w = humidity_wetbulb(rated_t, torch.full_like(total, 67.0), rated_p)
    ao = coil_ao(rated_t, rated_p, capacity, rated_flow, rated_shr, rated_w)
    indoor = torch.full_like(total, 75.0)
    # The supplied wetbulb encodes the source's 50%/45% RH choice.
    # Weather helper computes wetbulb with an iterative inversion. The two native
    # design humidity choices are separated by much more than that tolerance.
    w_wb = humidity_wetbulb(indoor, wb, pressure)
    rh_recovered = w_wb * pressure / (0.62198 + w_wb) / psat(indoor)
    # Scalar-only torch.where branches otherwise create FP32, perturbing 0.45
    # before the FP64 coil iteration and occasionally crossing Btu/h rounding.
    rh = torch.where(rh_recovered < 0.475, torch.full_like(wb, 0.45), torch.full_like(wb, 0.5))
    win = humidity(indoor, rh, pressure)
    flow = airflow(sensible, acf, delta, capacity)
    design_capacity = total.clone()
    active = torch.ones_like(total, dtype=torch.bool)
    iterations = torch.zeros_like(total, dtype=torch.int64)
    over = total.new_tensor([1.15, 1.2, 1.3])[compressor.long()]
    for i in range(100):
        shr = coil_shr(indoor, pressure, design_capacity, flow, ao, win)
        design_sens = design_capacity * shr
        design_lat = (design_capacity - design_sens).clamp_min(1.0)
        latent_driven = design_lat < latent
        sensible_driven = ~latent_driven & (design_sens < 0.9 * sensible)
        lat_cap = latent / (1 - shr)
        lat_sens = torch.maximum(lat_cap * shr, 0.9 * sensible)
        lat_cap = lat_sens + latent
        lat_cap = torch.where((lat_cap < 0) | (lat_sens < 0), over * total, lat_cap)
        lat_cap = torch.minimum(lat_cap, over * total)
        sens_cap = torch.minimum(0.9 * sensible / shr, over * total)
        next_design = torch.where(
            latent_driven, lat_cap, torch.where(sensible_driven, sens_cap, design_capacity)
        )
        next_capacity = torch.where(latent_driven | sensible_driven, next_design, total) / curve
        next_flow = airflow(next_capacity * curve * shr, acf, delta, next_capacity)
        change = ((next_flow - flow) / flow).abs()
        design_capacity = torch.where(active, next_design, design_capacity)
        capacity = torch.where(active, next_capacity, capacity)
        flow = torch.where(active, next_flow, flow)
        iterations = torch.where(active, i + 1, iterations)
        active = active & (change > 0.001)
        if not active.any():
            break
    if not apply_faults:
        return capacity, flow, iterations
    scale = cooling_fault_scale(capacity, flow, db, compressor, charge, flow_defect)
    return capacity * scale, flow * scale, iterations


def cooling_fault_scale(
    capacity: Tensor,
    flow: Tensor,
    db: Tensor,
    compressor: Tensor,
    charge: Tensor,
    flow_defect: Tensor,
) -> Tensor:
    rated_cfm = rated_properties(str(capacity.device))[0][compressor.long()]
    f = round_half_up(charge, 3)
    coeff = capacity.new_tensor(
        [[-0.946, 0.0493, -0.00118, -1.15], [-0.163, 0.0114, -0.000210, -0.140]]
    )[(f > 0).long()]
    a, b, c, d = coeff.unbind(1)
    y = 1 + (a + b * ((75 - 32) / 1.8) + c * ((db - 32) / 1.8) + d * f) * f
    ff_charge = round_half_up(1 / (1 + (a + b * 26.67 + c * 35 + d * f) * f), 3)
    ratio = flow / (capacity / 12000 * rated_cfm)
    ff_fault = round_half_up(ratio * (1 + flow_defect), 3)

    def flow_curve(x: Tensor) -> Tensor:
        return 0.718664047 + 0.41797409 * x - 0.136638137 * x * x

    fault_factor = y / flow_curve(ff_charge) * flow_curve(ff_charge * ff_fault)
    scale = flow_curve(round_half_up(ratio, 3)) / fault_factor
    scale = torch.where((charge.abs() < 0.001) & (flow_defect.abs() < 0.001), 1.0, scale)
    return scale
