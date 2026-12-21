"""Optional thermal-demand fractions scaled by installed capacity in kW."""

from typing import Literal

import torch
from torch import Tensor, nn

ThermalOutput = Literal["delivered_heating", "delivered_cooling"]
BTUH_TO_KW = 0.0002930710701722222


class CapacitySigmoid(nn.Module):
    """Use raw, unnormalized static capacity values, never imputed neural inputs.

    Heating is aggregate primary/secondary capacity plus separately reported
    heat-pump backup. Cooling uses aggregate cooling capacity. Source values are
    Btu/h; output is thermal kW. Explicit N/A components contribute zero;
    unknown, negative, or infinite capacities raise rather than becoming zero.
    No parameters or persistent buffers are added to the network.
    """

    def __init__(self, numeric_names: tuple[str, ...], outputs: tuple[ThermalOutput, ...]):
        super().__init__()
        if not outputs or len(set(outputs)) != len(outputs):
            raise ValueError("Select distinct thermal outputs for capacity sigmoid")
        self.outputs = outputs
        self.columns = []
        for output in outputs:
            names = (
                ("capacity.heating..btu_per_hr", "capacity.heat_pump_backup..btu_per_hr")
                if output == "delivered_heating"
                else ("capacity.cooling..btu_per_hr",)
            )
            self.columns.append(
                (
                    [numeric_names.index(name) for name in names],
                    [numeric_names.index(name + "__not_applicable") for name in names],
                )
            )

    def capacities(self, static: Tensor) -> Tensor:
        """Return [B, selected thermal outputs] capacities in kW."""
        capacities = []
        for values, flags in self.columns:
            components = torch.where(static[:, flags] == 1, 0, static[:, values])
            if not bool((torch.isfinite(components) & (components >= 0)).all()):
                raise ValueError("Capacity sigmoid requires known, finite, nonnegative capacities")
            capacities.append(components.sum(-1) * BTUH_TO_KW)
        return torch.stack(capacities, -1)

    def forward(self, logits: Tensor, static: Tensor) -> Tensor:
        return torch.sigmoid(logits) * self.capacities(static)
