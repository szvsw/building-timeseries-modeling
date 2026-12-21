"""Three canonical GSHP options, pinned experimental equation-fit model.

Only heating/cooling/backup capacities are requested here. Ground-loop borehole
design is a downstream native calculation and does not feed equipment sizing.
"""

import torch
from torch import Tensor

from .equipment import central_cooling, cooling_fault_scale, rated_properties
from .heat_pumps import heating_fault_scale


def capacities(
    p: dict[str, Tensor],
    heating: Tensor,
    sensible: Tensor,
    latent: Tensor,
    wb: Tensor,
    db: Tensor,
    heat_db: Tensor,
    pressure: Tensor,
    acf: Tensor,
    delta: Tensor,
    water: Tensor,
) -> Tensor:
    kind = p["compressor"].long()
    # Nominal (highest) speed from HVAC.set_curves_gshp; temperature units C.
    cc = heating.new_tensor(
        [
            [0.3926140238, 0.0297981297, 0.0000000582, 0.0123906803, -0.0003014284, -0.0001113698],
            [0.4423161030, 0.0346534683, 0.0000043691, 0.0046060534, -0.0001393465, -0.0002316000],
            [1.2143128834, -0.0459226877, 0.0020331628, 0.0086998093, -0.0002669140, -0.0001763187],
        ]
    )[kind]
    hc = heating.new_tensor(
        [
            [
                0.7353127278,
                -0.0035056759,
                -0.0000439615,
                0.0204411095,
                -0.0000320781,
                -0.0001322685,
            ],
            [0.6668920089, -0.0015817909, 0.0000027692, 0.0189198107, -0.0000372655, -0.0000393615],
            [
                0.6975737864,
                -0.0028810803,
                -0.0000005015,
                0.0206468583,
                -0.0000891526,
                -0.0000733087,
            ],
        ]
    )[kind]

    def curve(x: Tensor, y: Tensor, coeff: Tensor) -> Tensor:
        a, b, c, d, e, f = coeff.unbind(1)
        x, y = (x - 32) / 1.8, (y - 32) / 1.8
        return a + b * x + c * x * x + d * y + e * y * y + f * x * y

    total = sensible + latent
    maximum = torch.maximum(heating, total)
    scale = maximum / total.clamp_min(1e-9)
    cool, _, _ = central_cooling(
        sensible * scale,
        latent * scale,
        wb,
        db,
        pressure,
        acf,
        delta,
        p["compressor"],
        p["hp_charge"],
        p["hp_flow_defect"],
        apply_faults=False,
        ground_curve=curve(wb, water[:, 1], cc),
    )
    heat = maximum / curve(torch.full_like(heating, 70), water[:, 0], hc)
    coupled = torch.maximum(cool, heat)
    # Native GSHP installation adjustment fixes rated airflow ratio to one.
    rated_cfm = rated_properties(str(heating.device))[0][kind]
    cscale = cooling_fault_scale(
        coupled,
        coupled * rated_cfm / 12000,
        db,
        p["compressor"],
        p["hp_charge"],
        p["hp_flow_defect"],
    )
    hscale = heating_fault_scale(
        torch.ones_like(heat), heat_db, p["hp_charge"], p["hp_flow_defect"]
    )
    return torch.stack([coupled * hscale, coupled * cscale, heating * p["hp_backup"]], 1)
