"""Prepare the released thermostat DR policy once, outside tensor expansion.

Rules and peak hours: ResStock commit dfb702d505b9826ce4f0061073464c42ce9bbc5a,
measures/ResStockArgumentsPostHPXML/{measure.rb,resources/common/schedule_modifier.rb}.
The one building-specific random shift uses Ruby's 32-bit MT19937 seed and
masked/rejected integer draw. There is no per-day random event realization.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

POLICIES = {
    "On-peak Load Shedding, 2F Offset": (2.0, 0.0, 0),
    "On-peak Load Shedding, 4F Offset": (4.0, 0.0, 0),
    "Pre-peak Load Shifting, 2F Offset, 1hr Pre-peak Duration": (0.0, 2.0, 4),
    "Pre-peak Load Shifting, 2F Offset, 4hr Pre-peak Duration": (0.0, 2.0, 16),
    "Pre-peak Load Shifting, 4F Offset, 4hr Pre-peak Duration": (0.0, 4.0, 16),
}
SEASONS = ("summer", "winter", "intermediate")
DR_FIELDS = (
    "dr_enabled",
    "dr_peak_offset_f",
    "dr_pre_peak_offset_f",
    "dr_pre_peak_steps",
    "dr_shift_steps",
    *(f"dr_{season}_{edge}_hour" for season in SEASONS for edge in ("start", "end")),
)


@lru_cache(maxsize=600_000)
def building_shift(building_id: int, maximum_steps: int = 2) -> int:
    """Ruby ``Random.new(id).rand(-maximum_steps..maximum_steps)`` for uint32 IDs.

    Ruby random.c uses init_genrand for a one-word seed, followed by limited_rand's
    low-bit mask/rejection. Explicit raw draws avoid depending on NumPy's bounded
    integer implementation. Source: ruby/ruby v3_2_2 random.c and missing/mt19937.c.
    """
    if not 0 <= building_id <= 0xFFFFFFFF or not 0 <= maximum_steps <= 0x7FFFFFFF:
        raise ValueError("DR shift requires a uint32 building ID and bounded nonnegative steps")
    if maximum_steps == 0:
        return 0
    limit = maximum_steps * 2
    mask = (1 << limit.bit_length()) - 1
    rng = np.random.RandomState(building_id)
    while True:
        value = int(rng.randint(0, 1 << 32, dtype=np.uint32)) & mask
        if value <= limit:
            return value - maximum_steps


@lru_cache(maxsize=1)
def _peak_hours() -> dict:
    return json.loads(Path(__file__).with_name("dr_peak_hours.json").read_text())


def _column(rows: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    result = pd.Series(pd.NA, index=rows.index, dtype="object")
    for name in names:
        if name in rows:
            result = result.where(result.notna(), rows[name])
    return result


def decode_dr(
    rows: pd.DataFrame,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Decode canonical selected rows into eleven fixed-layout 1D DR parameters.

    Active policies require state, bldg_id and the selected random-shift option.
    Missing/None policy means no DR. Unknown policies and missing active-policy
    dependencies fail at preparation; they are never silently treated as baseline.
    """
    values = {name: np.zeros(len(rows), dtype=np.float32) for name in DR_FIELDS}
    policies = _column(rows, ("in.demand_flexibility_hvac", "upgrade.demand_flexibility_hvac"))
    states = _column(rows, ("state", "in.state"))
    shifts = _column(
        rows, ("in.demand_flexibility_random_shift", "upgrade.demand_flexibility_random_shift")
    )
    ids = _column(rows, ("bldg_id",))
    for i, (policy, state, shift, building_id) in enumerate(
        zip(policies, states, shifts, ids, strict=True)
    ):
        if pd.isna(policy) or policy in ("None", "No", "0", "False"):
            continue
        if policy not in POLICIES:
            raise ValueError(f"Unsupported thermostat DR policy: {policy}")
        if pd.isna(shift) or shift not in ("None", "0 minutes", "30 minutes"):
            raise ValueError(f"Missing/unsupported thermostat DR random-shift option: {shift}")
        if pd.isna(building_id) or float(building_id) != int(building_id):
            raise ValueError("Thermostat DR requires an integer bldg_id")
        peak, pre, duration = POLICIES[policy]
        table = _peak_hours()["shifting" if duration else "shedding"]
        if pd.isna(state) or str(state).upper() not in table:
            raise ValueError(f"Missing/unsupported thermostat DR state: {state}")
        hours = table[str(state).upper()]
        values["dr_enabled"][i] = 1
        values["dr_peak_offset_f"][i] = peak
        values["dr_pre_peak_offset_f"][i] = pre
        values["dr_pre_peak_steps"][i] = duration
        values["dr_shift_steps"][i] = building_shift(
            int(building_id), 2 if shift == "30 minutes" else 0
        )
        for j, season in enumerate(SEASONS):
            values[f"dr_{season}_start_hour"][i] = hours[2 * j]
            values[f"dr_{season}_end_hour"][i] = hours[2 * j + 1]
    return {
        name: torch.as_tensor(value, device=device, dtype=dtype) for name, value in values.items()
    }
