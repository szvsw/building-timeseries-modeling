"""Shared 2018 schedule-playback clock; DR event boundaries remain in controls.py."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=8)
def _tables(device: torch.device) -> tuple[Tensor, Tensor]:
    q = torch.arange(35040, device=device)
    day = q // 96 + 1
    edges = q.new_tensor([31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365])
    clock = torch.stack((day, q % 96 // 4, (day - 1) % 7, torch.searchsorted(edges, day)), -1)
    days = (q.double() + 1) / 96
    phase = torch.stack(
        (
            torch.sin(2 * math.pi * days),
            torch.cos(2 * math.pi * days),
            torch.sin(2 * math.pi * days / 365),
            torch.cos(2 * math.pi * days / 365),
        ),
        -1,
    ).float()
    return clock, phase


@dataclass(frozen=True)
class Calendar:
    valid: Tensor
    dst: Tensor
    civil_quarters: Tensor
    day: Tensor
    hour: Tensor
    weekday: Tensor
    month: Tensor
    phase: Tensor
    outage: Tensor
    outage_known: Tensor

    @property
    def weekend(self) -> Tensor:
        return self.weekday >= 5


def calendar_context(
    parameters: dict[str, Tensor], quarters: Tensor, dst: Tensor | None = None
) -> Calendar:
    if quarters.ndim != 2 or quarters.dtype not in (torch.int32, torch.int64):
        raise ValueError("quarter_indices must be integer [batch,time]")
    q = quarters.long()
    if dst is None:
        if ("dst_start_day" in parameters) != ("dst_end_day" in parameters):
            raise ValueError("Supply both dst_start_day and dst_end_day")
        if "dst_start_day" in parameters:
            start, end = (parameters[n][:, None] for n in ("dst_start_day", "dst_end_day"))
            day = q // 96 + 1
            inside = torch.where(
                start <= end, (day >= start) & (day <= end), (day >= start) | (day <= end)
            )
            dst = (start != 0) & (end != 0) & inside
        else:
            dst = torch.zeros_like(q, dtype=torch.bool)
    elif dst.shape != q.shape or dst.device != q.device or dst.dtype != torch.bool:
        raise ValueError("dst must be bool with the quarter-index shape/device")
    civil = (q + 4 * dst.long()) % 35040
    table, phase = _tables(q.device)
    selected = table[civil]
    outage = torch.zeros_like(q, dtype=torch.bool)
    outage_known = torch.ones_like(q, dtype=torch.bool)
    if "extra_outage_start_quarter" in parameters:
        start = parameters["extra_outage_start_quarter"][:, None]
        end = parameters["extra_outage_end_quarter"][:, None]
        outage_known = torch.isfinite(start) & torch.isfinite(end)
        outage = (start >= 0) & torch.where(
            start <= end, (civil >= start) & (civil < end), (civil >= start) | (civil < end)
        )
    return Calendar(
        (q >= 0) & (q < 35040),
        dst,
        civil,
        selected[..., 0],
        selected[..., 1],
        selected[..., 2],
        selected[..., 3],
        phase[q % 35040],
        outage,
        outage_known,
    )
