"""Load explicit compacted windows onto the feature pipeline's local-standard clock.

These CPU ingestion functions neither discover datasets nor resolve building
states. Supply canonical state rows with their full-year activity means already
joined. Prepared tensor objects can then be moved to the desired device once.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from .expansion import ACTIVITY_NAMES, Activities
from .static_state import _source

STATE_KEYS = ("bldg_id", "upgrade")
WINDOW_KEYS = (*STATE_KEYS, "window_id")
INDEX_COLUMNS = (*WINDOW_KEYS, "timestep", "final_timestep")
ACTIVITY_COLUMNS = tuple(f"out.schedules.{name}" for name in ACTIVITY_NAMES)
OCCUPANCY_COLUMN = "out.schedules.occupants"
CLOCK_COLUMNS = ("utc_offset_hours", "dst_start_day", "dst_end_day")
ExclusionReason = Literal[
    "outside_local_year", "dst_transition_day", "missing_previous_weather_anchor"
]


class WindowConfig(BaseModel):
    """Declare the stored clock explicitly; conversion must happen only once.

    The supported calendar is the non-leap 2018 ResStock publication. Window
    length includes every stored quarter-hour, including the final interval.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_clock: Literal["published_est", "local_standard"]
    window_steps: int = Field(default=33, gt=0, le=35040)
    year: Literal[2018] = 2018


@dataclass(frozen=True)
class ExcludedWindow:
    bldg_id: int
    upgrade: int
    window_id: int
    source_final_timestep: int
    reason: ExclusionReason


@dataclass(frozen=True)
class LoadedWindows:
    """CPU tensors before feature expansion, normalization, or target aggregation.

    States retain caller order, including states with no surviving windows.
    ``state_rows`` maps each window to that order. ``quarter_indices`` is [N,T]
    local-standard quarter-hours; activities have the same alignment. Optional
    ``target_values`` is [N,T,C] in the original published units, retaining NaNs.
    No targets are shifted relative to their paired activities or aggregated.
    ``window_keys`` identifies the N surviving windows in tensor order.
    """

    states: pd.DataFrame
    activities: Activities
    quarter_indices: Tensor
    state_rows: Tensor
    target_values: Tensor | None
    target_columns: tuple[str, ...]
    window_keys: pd.DataFrame
    exclusions: tuple[ExcludedWindow, ...]


def _require_columns(frame: pd.DataFrame, names: Sequence[str], label: str) -> None:
    if missing := set(names).difference(frame.columns):
        raise ValueError(f"Missing {label} columns: {sorted(missing)}")
    if frame.columns.duplicated().any():
        raise ValueError(f"Duplicate {label} column names")


def _integer_values(frame: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    values = frame[list(names)].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not np.equal(values, np.round(values)).all():
        raise ValueError(f"Expected finite integer values in {list(names)}")
    return values.astype(np.int64)


def assemble_windows(
    states: pd.DataFrame,
    frame: pd.DataFrame,
    *,
    config: WindowConfig,
    target_columns: tuple[str, ...] = (),
) -> LoadedWindows:
    """Join and align compacted windows once without changing source values.

    Require one canonical row per building/upgrade, including eleven full-year
    ``<activity>.mean`` columns (unknown means may remain NaN). Clock conversion
    needs explicit state UTC offsets and DST transition days. Missing activity
    traces use zero storage placeholders and false availability, not known-zero
    behavior. Zero residents is authoritative zero occupancy even without a trace.

    Windows outside the local year, on a published-clock DST transition day,
    or requiring the unavailable preceding weather anchor (q < 3) are excluded
    whole. If all windows are excluded, return empty tensors and the exclusions.
    """
    _require_columns(states, (*STATE_KEYS, *(f"{name}.mean" for name in ACTIVITY_NAMES)), "state")
    _require_columns(frame, (*INDEX_COLUMNS, *target_columns), "window")
    if states.empty or frame.empty:
        raise ValueError("Provide nonempty states and windows")
    if (
        states[list(STATE_KEYS)].isna().to_numpy().any()
        or states.duplicated(list(STATE_KEYS)).any()
    ):
        raise ValueError("State keys must be present and unique")
    if len(set(target_columns)) != len(target_columns):
        raise ValueError("Target columns must be unique")
    if "calendar_year" in states and not states.calendar_year.eq(config.year).all():
        raise ValueError("State calendar_year must match the 2018 window calendar")
    source = states.copy(deep=True).reset_index(drop=True)
    columns = list(
        dict.fromkeys((*INDEX_COLUMNS, *ACTIVITY_COLUMNS, OCCUPANCY_COLUMN, *target_columns))
    )
    windows = frame.reindex(columns=columns).copy()
    windows[list(INDEX_COLUMNS)] = _integer_values(windows, INDEX_COLUMNS)
    if windows.duplicated([*WINDOW_KEYS, "timestep"]).any():
        raise ValueError("Duplicate window timesteps")
    lookup = source[list(STATE_KEYS)].assign(_state_row=np.arange(len(source), dtype=np.int64))
    windows = windows.merge(lookup, on=list(STATE_KEYS), how="left", validate="many_to_one")
    if windows._state_row.isna().any():
        raise ValueError("Every window must have a matching canonical state")
    windows = windows.sort_values([*WINDOW_KEYS, "timestep"]).reset_index(drop=True)
    steps = config.window_steps
    if not windows.groupby(list(WINDOW_KEYS), sort=False).size().eq(steps).to_numpy().all():
        raise ValueError(f"Every window must contain exactly {steps} timesteps")
    quarters = windows.timestep.to_numpy(dtype=np.int64).reshape(-1, steps)
    endpoints = windows.final_timestep.to_numpy(dtype=np.int64).reshape(-1, steps)
    expected = endpoints[:, :1] - np.arange(steps - 1, -1, -1)
    if not np.array_equal(quarters, expected) or not (endpoints == endpoints[:, :1]).all():
        raise ValueError("Window timesteps must be contiguous and end at final_timestep")
    if ((quarters < 0) | (quarters >= 35040)).any():
        raise ValueError("Source timestep is outside the 2018 non-leap year")
    examples = windows.iloc[::steps]
    state_rows = examples._state_row.to_numpy(dtype=np.int64)
    transition = np.zeros(len(examples), dtype=bool)
    if config.source_clock == "published_est":
        _require_columns(source, CLOCK_COLUMNS, "clock")
        clock = source[list(CLOCK_COLUMNS)].to_numpy(dtype=np.float64)[state_rows]
        shifts = 4 * (clock[:, 0] + 5)
        dates = clock[:, 1:]
        if not np.isfinite(clock).all() or not np.equal(shifts, np.round(shifts)).all():
            raise ValueError("Clock values must be finite with UTC offsets on quarter-hour steps")
        if not ((dates >= 0) & (dates <= 365) & (dates == np.round(dates))).all():
            raise ValueError("DST transition days must be integers 1..365, or both zero")
        if np.any((dates[:, 0] == 0) != (dates[:, 1] == 0)):
            raise ValueError("No-DST policy requires both transition days to be zero")
        quarters = quarters + shifts.astype(np.int64)[:, None]
        days = quarters // 96 + 1
        transition = (dates[:, 0] != 0) & (
            (days == dates[:, :1]).any(axis=1) | (days == dates[:, 1:]).any(axis=1)
        )
    outside = ((quarters < 0) | (quarters >= 35040)).any(axis=1)
    missing_anchor = (quarters < 3).any(axis=1)
    rejected = outside | transition | missing_anchor
    exclusions = []
    for index in np.flatnonzero(rejected):
        row = examples.iloc[index]
        reason: ExclusionReason = (
            "outside_local_year"
            if outside[index]
            else "dst_transition_day"
            if transition[index]
            else "missing_previous_weather_anchor"
        )
        exclusions.append(
            ExcludedWindow(
                int(row.bldg_id),
                int(row.upgrade),
                int(row.window_id),
                int(row.final_timestep),
                reason,
            )
        )
    keep = ~rejected
    windows = windows.loc[np.repeat(keep, steps)]
    examples = examples.loc[keep]
    state_rows = state_rows[keep]
    raw = windows[list(ACTIVITY_COLUMNS)].to_numpy(dtype=np.float32)
    raw = raw.reshape(len(examples), steps, len(ACTIVITY_NAMES))
    available = (np.isfinite(raw) & (raw >= 0)).all(axis=1)
    raw = np.where(available[:, None, :], raw, np.float32(0))
    occupancy = windows[OCCUPANCY_COLUMN].to_numpy(dtype=np.float32).reshape(len(examples), steps)
    occupancy_available = (np.isfinite(occupancy) & (occupancy >= 0) & (occupancy <= 1)).all(axis=1)
    occupancy = np.where(occupancy_available[:, None], occupancy, np.float32(0))
    if "in.occupants" in source:
        occupants, status = _source(source, "in.occupants")
        zero_residents = (np.asarray(pd.to_numeric(occupants, errors="coerce")) == 0) & status.eq(
            0
        ).to_numpy()
        vacant = zero_residents[state_rows]
        occupancy[vacant] = 0
        occupancy_available |= vacant
    activities = Activities.from_raw(
        torch.from_numpy(raw),
        torch.from_numpy(occupancy),
        torch.from_numpy(np.column_stack((available, occupancy_available))),
    )
    activities.validate()
    targets = (
        torch.from_numpy(
            windows[list(target_columns)]
            .to_numpy(dtype=np.float32)
            .reshape(len(examples), steps, len(target_columns))
            .copy()
        )
        if target_columns
        else None
    )
    return LoadedWindows(
        states=source,
        activities=activities,
        quarter_indices=torch.from_numpy(quarters[keep].copy()),
        state_rows=torch.from_numpy(state_rows.copy()),
        target_values=targets,
        target_columns=target_columns,
        window_keys=examples[list(WINDOW_KEYS)].reset_index(drop=True),
        exclusions=tuple(exclusions),
    )


def read_windows(
    states: pd.DataFrame,
    paths: Path | Sequence[Path],
    *,
    config: WindowConfig,
    target_columns: tuple[str, ...] = (),
) -> LoadedWindows:
    """Read only named local Parquet files, then assemble them on the CPU.

    Directories and recursive discovery are deliberately unsupported. ParquetFile
    prevents parent directory names from being inferred as Hive key columns.
    """
    files = [paths] if isinstance(paths, Path) else list(paths)
    if not files:
        raise ValueError("Provide at least one explicit window Parquet path")
    requested = (*INDEX_COLUMNS, *ACTIVITY_COLUMNS, OCCUPANCY_COLUMN, *target_columns)
    frames = []
    for path in files:
        if not path.is_file():
            raise ValueError(f"Expected an explicit local Parquet file: {path}")
        parquet = pq.ParquetFile(path)
        names = parquet.schema_arrow.names
        missing = set((*INDEX_COLUMNS, *target_columns)).difference(names)
        if missing:
            raise ValueError(f"Missing saved columns in {path}: {sorted(missing)}")
        columns = list(dict.fromkeys(name for name in requested if name in names))
        frames.append(parquet.read(columns=columns).to_pandas())
    return assemble_windows(
        states,
        pd.concat(frames, ignore_index=True),
        config=config,
        target_columns=target_columns,
    )
