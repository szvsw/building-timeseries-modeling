"""Batched Manual J envelope kernels from the pinned hvac_sizing.rb.

All tensors have a leading building dimension; slab quadrature adds 14 fixed
radial paths. Codes describe source constructions, not fitted load classes.
"""

from __future__ import annotations

import torch
from torch import Tensor

WALL_TYPES = {
    "WoodStud": 0,
    "SteelFrame": 1,
    "DoubleWoodStud": 2,
    "StructuralInsulatedPanel": 3,
    "ConcreteMasonryUnit": 4,
    "StructuralBrick": 5,
    "InsulatedConcreteForms": 6,
}


def wall_cltd_base(u: Tensor, kind: Tensor, brick: Tensor) -> Tensor:
    """Table 4A -> Figure A12-12 -> Figure A12-8, all canonical wall types."""

    def lookup(edges: list[float], values: list[float]) -> Tensor:
        return u.new_tensor(values)[torch.bucketize(u.contiguous(), u.new_tensor(edges))]

    stud = [19.65, 20.5, 21.25, 22.0, 24.5, 27.0, 29.45, 31.9, 34.95, 38.0]
    veneer = [18.8, 19.65, 20.5, 21.25, 22.0, 24.5, 27.0]
    wood = torch.where(
        brick > 0,
        lookup([0.070, 0.083, 0.095, 0.100, 0.130, 0.175], veneer),
        lookup([0.048, 0.051, 0.059, 0.063, 0.067, 0.075, 0.086, 0.110, 0.170], stud),
    )
    steel = torch.where(
        brick > 0,
        lookup([0.090, 0.105, 0.118, 0.125, 0.145, 0.200], veneer),
        lookup([0.066, 0.070, 0.075, 0.081, 0.088, 0.100, 0.105, 0.120, 0.200], stud),
    )
    double = torch.where(brick > 0, 18.8, 19.65)
    sip = torch.where(
        u >= 0.061,
        torch.where(brick > 0, 19.65, 22.0),
        torch.where(u >= 0.050, torch.where(brick > 0, 18.8, 20.5), 18.8),
    )
    cmu = lookup([0.0575, 0.067, 0.080, 0.108, 0.148], [19.65, 20.5, 21.25, 22, 24.5, 27])
    masonry = torch.where(
        u >= 0.1985,
        22.0,
        torch.where(
            u >= 0.142, 21.25, torch.where(u >= 0.098, 20.5, torch.where(u >= 0.079, 19.65, 18.8))
        ),
    )
    values = torch.stack([wood, steel, double, sip, cmu, masonry, torch.full_like(u, 18.8)], 1)
    return values.gather(1, kind.long()[:, None]).squeeze(1)


def horizontal_loads(
    p: dict[str, Tensor],
    htd: Tensor,
    ctd: Tensor,
    cool_f: Tensor,
    adjustment: Tensor,
    attic_heat: Tensor | None = None,
    attic_cool: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return heat/cool roof, heat/cool ceiling, heating slab loads [B]."""
    roof_r = p["roof_r"]
    base = roof_r.new_tensor([50.0, 45.0, 38.0, 31.0, 30.0, 27.0])[
        torch.bucketize(roof_r.contiguous(), roof_r.new_tensor([6.0, 13.0, 15.0, 21.0, 30.0]))
    ]
    heat_roof = p["roof_area"] / roof_r * htd
    cool_roof = p["roof_area"] / roof_r * (base * p["roof_multiplier"] + cool_f - 95 + adjustment)
    if attic_cool is None:
        attic_cool = p["attic_temperature"] + cool_f - 95 + adjustment
        attic_cool = torch.where(p["vented_encapsulated"] > 0, cool_f + 40, attic_cool)
    heat_ceiling = (
        p["ceiling_area"] / p["ceiling_r"] * (htd if attic_heat is None else 70 - attic_heat)
    )
    cool_ceiling = p["ceiling_area"] / p["ceiling_r"] * (attic_cool - 75)

    radius = torch.arange(14, dtype=htd.dtype, device=htd.device)[None, :]
    insulation = torch.where(
        radius <= p["slab_under_width"][:, None], p["slab_under_r"][:, None], 0
    )
    insulation += torch.where(
        radius <= p["slab_perimeter_depth"][:, None], p["slab_perimeter_r"][:, None], 0
    )
    edge_r = torch.where(p["slab_perimeter_depth"] > 0, p["slab_perimeter_r"], 0)
    insulation = torch.where(radius == 0, edge_r[:, None], insulation)
    # Default 4-in concrete (k=12.5), 8-in gravel, and Manual J air films.
    material = torch.where(radius == 0, 0.0, 4 / 12.5 + 0.65 * 8)
    soil = (torch.pi * radius - 1).clamp_min(0) / p["ground_k"][:, None]
    effective_u = 1 / (insulation + material + 0.05 + 0.92 + 0.17 + soil)
    # Average sums over radii 0..8, 0..9, ..., 0..13 without a building loop.
    weights = ((14 - radius) / 6).clamp_max(1)
    slab_f = (effective_u * weights).sum(1)
    heat_slab = slab_f * p["slab_perimeter"] * htd
    return heat_roof, cool_roof, heat_ceiling, cool_ceiling, heat_slab


def attic_temperatures(
    p: dict[str, Tensor], heat_f: Tensor, cool_f: Tensor, adjustment: Tensor, density: Tensor | None
) -> tuple[Tensor, Tensor]:
    heat = heat_f
    cool = p["attic_temperature"] + cool_f - 95 + adjustment
    cool = torch.where(p["vented_encapsulated"] > 0, cool_f + 40, cool)
    if (p["unvented_encapsulated"] > 0).any():
        if density is None:
            raise ValueError("Encapsulated attics require prepared outdoor air density")
        inside = p["ceiling_area"] / p["ceiling_r"]
        outside = p["attic_roof_area"] / p["roof_r"] + p["attic_gable_area"] / torch.where(
            p["roof_r"] > 4, p["wall_r"], 4
        )
        volume = (
            p["attic_volume_floor_area"]
            * (0.5 * (0.5 / (1.25**0.5)) * p["attic_volume_floor_area"].sqrt())
            / 3
        )
        outside = outside + 0.1 * volume * density * 0.2399
        total = inside + outside
        heat = torch.where(
            p["unvented_encapsulated"] > 0, (inside * 70 + outside * heat_f) / total, heat
        )
        cool = torch.where(p["unvented_encapsulated"] > 0, 125 - 45 * inside / total, cool)
    return heat, cool
