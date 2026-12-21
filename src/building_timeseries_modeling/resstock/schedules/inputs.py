"""Prepare schedule facts from canonical categorical samples, once per dwelling."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..rows import option_tables
from ..sampling import SampleBatch
from .models import EQUIPMENT, ScheduleBuilding, ScheduleLocation


def buildings_from_samples(
    samples: SampleBatch, locations: ScheduleLocation | Sequence[ScheduleLocation]
) -> tuple[ScheduleBuilding, ...]:
    """Decode release-defined occupant counts and equipment presence by canonical code.

    This is an explicit CPU preparation boundary. Only seven needed columns are
    transferred, with vectorized lookup per feature. The pinned constructor always
    supplies other/TV plug loads; their usage multipliers affect physical budgets,
    not these normalized traces. Unknown/unsupported selected options fail rather
    than becoming absent equipment. ``10+`` occupants maps to the source value 11.
    """
    fields = (
        ("in.occupants", "occupants"),
        ("in.clothes_washer_presence", "cw_present"),
        ("in.clothes_dryer", "cd_present"),
        ("in.dishwasher", "dw_present"),
        ("in.cooking_range", "cooking_present"),
        ("in.ceiling_fan", "ceiling_fan_count"),
    )
    names = (*[name for name, _ in fields], "in.state")
    missing = set(names) - set(samples.names)
    if missing:
        raise ValueError(f"Missing schedule input characteristics: {sorted(missing)}")
    indices = [samples.names.index(name) for name in names]
    codes = samples.codes[:, indices].detach().cpu().numpy()
    count = len(codes)
    contexts = (locations,) * count if isinstance(locations, ScheduleLocation) else tuple(locations)
    if len(contexts) != count:
        raise ValueError("Provide one ScheduleLocation per sampled dwelling, or one shared context")
    tables = option_tables()["option_maps"]
    values = []
    for column, (name, field) in enumerate(fields):
        spec = samples.categories[indices[column]]
        lookup = np.array(
            [np.nan, np.nan]
            + [tables[name].get(label, {}).get(field, np.nan) for label in spec.categories],
            dtype=float,
        )
        selected = codes[:, column]
        if ((selected < 2) | (selected >= len(lookup))).any():
            raise ValueError(f"Unknown/not-applicable or invalid schedule code: {name}")
        decoded = lookup[selected]
        if not np.isfinite(decoded).all():
            raise ValueError(f"Unsupported selected schedule option: {name}")
        values.append(decoded)
    state_spec = samples.categories[indices[-1]]
    if ((codes[:, -1] < 2) | (codes[:, -1] >= state_spec.size)).any():
        raise ValueError("Unknown/not-applicable or invalid schedule code: in.state")
    states = np.asarray(state_spec.categories)[codes[:, -1] - 2]
    occupants, washer, dryer, dishwasher, cooking, fans = values
    equipment = np.column_stack(
        (washer, dryer, dishwasher, cooking, np.ones(count), np.ones(count), fans)
    ).astype(bool)
    return tuple(
        ScheduleBuilding(
            **contexts[i].model_dump(),
            occupants=int(occupants[i]),
            state=str(states[i]),
            equipment=frozenset(
                name for name, present in zip(EQUIPMENT, equipment[i], strict=True) if present
            ),
        )
        for i in range(count)
    )
