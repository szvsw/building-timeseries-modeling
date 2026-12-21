"""Explicit generated facts before static/dynamic feature compilation."""

from typing import Literal

import pandas as pd
import torch
from torch import Tensor

from .descriptors import building_descriptors, geometry_descriptors
from .engine import SizingClimate, SizingInputs, SizingResult


def size_buildings(
    rows: pd.DataFrame, climate: SizingClimate, climate_rows: Tensor | None = None
) -> SizingResult:
    """Fresh source-defined sizes, ignoring supplied capacities and geometry.

    CPU dataframe preparation, then float32 arithmetic on the climate's device.
    A single climate broadcasts; multiple climates require explicit [B] indices
    on that device. Operating weather and construction/control climate are not
    consulted or modified. Unsupported canonical configurations raise.
    """
    if rows.empty:
        raise ValueError("Provide at least one building for sizing")
    if climate_rows is None:
        if len(climate.values) != 1:
            raise ValueError("Multiple sizing climates require explicit climate_rows")
        climate_rows = torch.zeros(len(rows), dtype=torch.int64, device=climate.values.device)
    return SizingInputs.from_rows(rows, device=str(climate.values.device)).calculate(
        climate, climate_rows
    )


def prepare_buildings(
    rows: pd.DataFrame,
    *,
    capacities: Literal["supplied", "calculate"] = "supplied",
    geometry: Literal["supplied", "calculate"] = "supplied",
    descriptors: Literal["supplied", "calculate"] = "supplied",
    sizing_climate: SizingClimate | None = None,
    sizing_climate_rows: Tensor | None = None,
) -> pd.DataFrame:
    """Return rows ready for the existing compiler, without modifying originals.

    Supplied mode preserves values/statuses and performs no geometry or sizing.
    Calculate replaces all seven capacity aliases together; it requires complete
    canonical fresh-system inputs and an explicit sizing climate. Geometry mode
    resolves reported enclosure areas/perimeter. Descriptors mode includes geometry
    plus exterior leakage, duct area, ventilation flow and water-heater volume;
    it needs climate only when whole-building mechanical ventilation is present.

    Use explicit row subsets for mixed supplied/generated populations. Missing
    capacity is not an instruction to autosize, and confirmed zero is not missing.
    This function neither interprets historical upgrades nor applies equipment edits.
    """
    if any(mode not in ("supplied", "calculate") for mode in (capacities, geometry, descriptors)):
        raise ValueError("Choose 'supplied' or 'calculate' for capacities and geometry")
    if capacities == descriptors == "supplied" and (
        sizing_climate is not None or sizing_climate_rows is not None
    ):
        raise ValueError("Sizing climate is only used with calculated capacities or descriptors")
    result = rows.copy(deep=True)
    if capacities == geometry == descriptors == "supplied":
        return result
    if result.empty:
        raise ValueError("Provide at least one building for generated preparation")
    generated = pd.DataFrame(index=rows.index)
    if capacities == "calculate" or descriptors == "calculate":
        if capacities == "calculate" and sizing_climate is None:
            raise ValueError("Calculated capacities require an explicit sizing_climate")
        device = str(sizing_climate.values.device) if sizing_climate is not None else "cpu"
        prepared = SizingInputs.from_rows(rows, device=device)
        if sizing_climate is not None:
            if sizing_climate_rows is None:
                if len(sizing_climate.values) != 1:
                    raise ValueError("Multiple sizing climates require explicit climate_rows")
                sizing_climate_rows = torch.zeros(len(rows), dtype=torch.long, device=device)
            if (
                sizing_climate_rows.shape != (len(rows),)
                or sizing_climate_rows.dtype not in (torch.int32, torch.int64)
                or sizing_climate_rows.device != sizing_climate.values.device
                or bool(
                    (
                        (sizing_climate_rows < 0)
                        | (sizing_climate_rows >= len(sizing_climate.values))
                    ).any()
                )
            ):
                raise ValueError("Invalid sizing climate indices")
        elif sizing_climate_rows is not None:
            raise ValueError("Climate indices require a sizing climate")
        if capacities == "calculate":
            assert sizing_climate is not None and sizing_climate_rows is not None
            generated = prepared.calculate(sizing_climate, sizing_climate_rows).to_source_frame(
                rows.index
            )
        if descriptors == "calculate":
            generated = pd.concat(
                [
                    generated,
                    building_descriptors(rows, prepared, sizing_climate, sizing_climate_rows),
                ],
                axis=1,
            )
    if geometry == "calculate" and descriptors != "calculate":
        generated = pd.concat([generated, geometry_descriptors(rows)], axis=1)
    for name in generated:
        # Positional assignment preserves arbitrary/duplicate source indices.
        result[name] = generated[name].to_numpy()
        result[name + "__status"] = 0
    return result
