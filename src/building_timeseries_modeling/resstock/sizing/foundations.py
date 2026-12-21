"""Unconditioned basement/crawlspace Manual J floors and duct-space temperatures.

Source uses a partition-floor rule for room loads and a separate UA heat balance
for duct ambient temperatures. Combining them would change the source algorithm.
The supported walls are canonical full-height insulated, 8-inch solid concrete.
"""

import torch
from torch import Tensor

from .envelope import wall_cltd_base


def conditioned_loads(
    p: dict[str, Tensor], htd: Tensor, ctd: Tensor, cool_f: Tensor, adjustment: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Conditioned foundation wall/rim heating, cooling, and below-grade slab heat."""
    active = (p["foundation"] == 3) | (p["foundation"] == 6)
    r = 8 / 12.5 + 0.68 + p["foundation_insulation_r"]
    u_ag = 1 / (r + 0.197)
    h = p["foundation_height"].clamp_min(1)
    depth = (h - 1).clamp_min(1)
    z = torch.arange(7, dtype=htd.dtype, device=htd.device)[None, :] + 0.5
    u_bg = (
        ((z < depth[:, None]) / (r[:, None] + torch.pi * z / (2 * p["ground_k"][:, None]))).sum(1)
        / depth
        * 0.85
    )
    ag_area = p["foundation_wall_area"] / h
    rim_area = p["foundation_rim_area"]
    heat = (ag_area * (u_ag + u_bg * depth) + rim_area / p["rim_r"]) * htd
    foundation_base = (
        torch.where(
            u_ag >= 0.206,
            22.0,
            torch.where(
                u_ag >= 0.1445,
                21.25,
                torch.where(u_ag >= 0.0915, 20.5, torch.where(u_ag >= 0.071, 19.65, 18.8)),
            ),
        )
        * 0.83
    )
    rim_base = (
        wall_cltd_base(1 / p["rim_r"], torch.zeros_like(htd), p["brick"]) * p["wall_multiplier"]
    )

    def cltd(base: Tensor) -> Tensor:
        return torch.where(
            ctd >= 10, base + cool_f - 95 + adjustment, (base + ctd - 20 - adjustment).clamp_min(0)
        )

    cool = ag_area * u_ag * cltd(foundation_base) + rim_area / p["rim_r"] * cltd(rim_base)
    k, width = p["ground_k"], p["foundation_short_side"]
    a = depth / 2 + k * 1.47 / torch.pi
    slab_u = 0.85 * (2 * k / (torch.pi * width)) * ((width / 2 + a).log() - a.log())
    insulated = ((p["slab_under_width"] > 0) & (p["slab_under_r"] > 0)) | (
        (p["slab_perimeter_depth"] > 0) & (p["slab_perimeter_r"] > 0)
    )
    slab = slab_u * torch.where(insulated, 0.7, 1.0) * p["footprint"] * htd
    return (
        torch.where(active, heat, 0.0),
        torch.where(active, cool, 0.0),
        torch.where(active, slab, 0.0),
    )


def wall_u(p: dict[str, Tensor]) -> Tensor:
    """Area-weighted above/below-grade U, without soil, per source floor rule."""
    r = 8 / 12.5 + 0.68 + p["foundation_insulation_r"]
    h = p["foundation_height"].clamp_min(1)
    return (1 / (r + 0.197) + (h - 1) / r) / h


def partition_floor_loads(p: dict[str, Tensor], htd: Tensor, ctd: Tensor) -> tuple[Tensor, Tensor]:
    u = wall_u(p) + torch.where(p["foundation"] == 4, 0.11, 0.0)
    factor = u / (4 / p["floor_r"] + u)
    ua = p["foundation_floor_area"] / p["floor_r"]
    return ua * factor * htd, ua * factor * ctd


def design_temperatures(
    p: dict[str, Tensor], heat_f: Tensor, cool_f: Tensor, climate: Tensor
) -> tuple[Tensor, Tensor]:
    """Source UA balance; climate [B,4] ground min/max F, density, vented ACH."""
    ground_heat, ground_cool, density, vented_ach = climate.unbind(1)
    basement = p["foundation"] == 2
    wall_ua = wall_u(p) * p["foundation_wall_area"]
    concrete_r = 4 / 12.5
    under_area = p["slab_under_width"] * p["foundation_perimeter"]
    edge_area = p["slab_perimeter_depth"] * p["foundation_perimeter"]
    slab_ua = (
        under_area / (concrete_r + p["slab_under_r"])
        + edge_area / (concrete_r + p["slab_perimeter_r"])
        + (p["foundation_floor_area"] - under_area - edge_area).clamp_min(0) / concrete_r
    )
    # Canonical crawlspaces have a dirt floor; basements have a concrete slab.
    ground_ua = wall_ua + torch.where(basement, slab_ua, 0.1 * p["foundation_floor_area"])
    ach = torch.where(p["foundation"] == 4, vented_ach, 0.1)
    infiltration_ua = ach * p["foundation_floor_area"] * p["foundation_height"] * density * 0.2399
    outside_ua = p["foundation_rim_area"] / p["rim_r"] + infiltration_ua
    # Source assigns crawlspace ground surfaces to outdoor rather than ground temperature.
    outside_ua = outside_ua + torch.where(basement, 0.0, ground_ua)
    ground_ua = torch.where(basement, ground_ua, 0.0)
    inside_ua = p["foundation_floor_area"] / p["floor_r"]
    total = inside_ua + outside_ua + ground_ua
    return (
        (inside_ua * 70 + outside_ua * heat_f + ground_ua * ground_heat) / total,
        (inside_ua * 75 + outside_ua * cool_f + ground_ua * ground_cool) / total,
    )
