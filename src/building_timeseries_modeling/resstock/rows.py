"""Decode selected ResStock options into a disposable numeric parameter cache.

Persist sampled/source rows, installed capacities and stochastic activities; do
not persist this cache as a second authority. Re-run ``decode_rows`` after changing
any row option. There is no model parsing, TSV lookup, annual-energy extraction or
legacy-package import here. Compact release option tables are shipped beside this
module. Row work uses pandas mappings; loops are over feature definitions only.

Scope: release 2025_Release_1, ordinary single-dwelling constructor defaults,
appliance auto/conditioned locations, selected appliance ratings and thermostats.
Floor area is resolved from the sampled bin/type, never stale derived in.sqft.
Garage area uses the option's width*depth. Climate-derived fan months are supplied
separately by the caller. Status codes: 0 available, 1 not applicable, 2 unknown.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor

STATUS_SUFFIX = "__status"
CAPACITY_COLUMNS = {
    "heating_capacity_btu_per_hr": "out.capacity.heating..btu_per_hr",
    "cooling_capacity_btu_per_hr": "out.capacity.cooling..btu_per_hr",
    "heat_pump_backup_capacity_btu_per_hr": "out.capacity.heat_pump_backup..btu_per_hr",
}


@lru_cache(maxsize=1)
def option_tables() -> dict[str, Any]:
    """Read a small pinned, inspectable table once; no source/catalog dependency."""
    return json.loads(Path(__file__).with_name("option_maps.json").read_text(encoding="utf-8"))


def _frame(rows: pd.DataFrame | Mapping[str, Any]) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        return rows.reset_index(drop=True)
    if not isinstance(rows, Mapping):
        raise TypeError("rows must be a DataFrame or a mapping of published column names")
    try:
        return pd.DataFrame(rows).reset_index(drop=True)
    except ValueError as error:
        if "all scalar values" not in str(error):
            raise
        return pd.DataFrame(rows, index=pd.Index([0]))


class _Decoder:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame
        self.tables = option_tables()
        self.values: dict[str, np.ndarray] = {}
        self.statuses: dict[str, np.ndarray] = {}

    def column(self, name: str) -> tuple[pd.Series, np.ndarray]:
        if name not in self.frame:
            raise ValueError(f"Missing required source column: {name}")
        series = cast(pd.Series, self.frame[name])
        status_name = name + STATUS_SUFFIX
        if status_name in self.frame:
            supplied = self.frame[status_name].to_numpy()
            if not np.isin(supplied, [0, 1, 2]).all():
                raise ValueError(f"Invalid status codes: {status_name}")
            status = supplied.astype(np.uint8)
            if np.any((status == 0) & series.isna().to_numpy()):
                raise ValueError(f"Available source value is null: {name}")
        else:
            status = np.where(series.isna(), 2, 0).astype(np.uint8)
        return series, status

    def put(self, name: str, values: Any, status: Any = 0) -> None:
        self.values[name] = np.broadcast_to(np.asarray(values), (len(self.frame),)).copy()
        self.statuses[name] = np.broadcast_to(
            np.asarray(status, dtype=np.uint8), (len(self.frame),)
        ).copy()

    def group(
        self, source: str, *, active: np.ndarray | None = None, inactive_option: str | None = None
    ) -> None:
        series, source_status = self.column(source)
        labels = series.astype("string")
        if source in {"in.occupants", "in.bedrooms"}:
            labels = labels.str.replace(r"\.0$", "", regex=True)
        table = self.tables["option_maps"][source]
        unknown = labels.notna() & ~labels.isin(table)
        if unknown.any():
            bad = sorted(cast(pd.Series, labels[unknown]).unique().tolist())
            raise ValueError(f"Unsupported option in {source}: {bad}")
        active = np.ones(len(series), dtype=bool) if active is None else active
        if np.any(active & (source_status != 0)):
            raise ValueError(f"Unknown/not-applicable value required by active equipment: {source}")
        # Only known absent equipment permits a missing dependent option.
        if inactive_option is not None:
            labels = labels.where(active, inactive_option)
        if labels.isna().any():
            raise ValueError(f"Missing option has no declared inactive interpretation: {source}")
        fields = next(iter(table.values())).keys()
        for field in fields:
            mapping = {label: data[field] for label, data in table.items()}
            values = labels.map(mapping).to_numpy()
            self.put(field, values, np.where(active, source_status, 1))

    def deactivate(self, prefix: str, active: np.ndarray) -> None:
        for name in tuple(self.values):
            if name.startswith(prefix + "_") and name != prefix + "_present":
                self.values[name] = np.where(active, self.values[name], 0)
                self.statuses[name] = np.where(active, self.statuses[name], 1).astype(np.uint8)

    def presence(self, mode: str) -> None:
        source = f"in.hvac_{mode}_type"
        series, status = self.column(source)
        if np.any(status != 0) or not series.isin(self.tables["valid_options"][source]).all():
            raise ValueError(f"Missing or unsupported HVAC type: {source}")
        self.put(mode + "_present", series.ne("None").to_numpy())

    def unavailable(self, mode: str) -> None:
        self.group(f"in.{mode}_unavailable_days")
        days = self.values.pop(mode + "_unavailable_days")
        self.statuses.pop(mode + "_unavailable_days")
        start, end = np.zeros(len(self.frame)), np.zeros(len(self.frame))
        unresolved = (days > 0) & (days < 365)
        start[days == 365], end[days == 365] = 1, 365
        column = f"in.{mode}_unavailable_period"
        if column in self.frame:
            text, status = self.column(column)
            present = (status == 0) & text.notna().to_numpy()
            never = text.eq("Never").fillna(False).to_numpy(dtype=bool)
            dated = present & ~never
            matches = text.astype("string").str.extract(
                r"^([A-Z][a-z]{2} \d{1,2}) - ([A-Z][a-z]{2} \d{1,2})$"
            )
            if matches.loc[dated].isna().any(axis=None):
                raise ValueError(f"Unsupported unavailable period: {column}")
            for i, result in enumerate((start, end)):
                dates = pd.to_datetime(matches.loc[dated, i] + " 2018", format="%b %d %Y")
                result[dated] = dates.dt.dayofyear.to_numpy()
            start[present & never], end[present & never] = 0, 0
            unresolved[present] = False
        self.put(mode + "_unavailable_start_day", start)
        self.put(mode + "_unavailable_end_day", end)
        self.put(mode + "_unavailable_unresolved", unresolved)

    def capacity(self, name: str, source: str) -> None:
        series, status = self.column(source)
        values = cast(pd.Series, pd.to_numeric(series, errors="raise")).to_numpy(dtype=np.float64)
        if np.isinf(values).any() or np.any(values[np.isfinite(values)] < 0):
            raise ValueError(f"Invalid installed capacity: {source}")
        mode = "heating" if name == "heating_capacity_btu_per_hr" else "cooling"
        if not name.startswith("heat_pump_backup"):
            absent = ~self.values[mode + "_present"].astype(bool)
            status = np.where(absent & np.isnan(values), 1, status).astype(np.uint8)
        self.put(name, np.where(status == 0, values, 0), status)


def decode_rows(
    rows: pd.DataFrame | Mapping[str, Any],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Tensor]:
    """Resolve selected upstream options into [B] tensors and explicit statuses.

    Unknown active options fail clearly. Known absent equipment may have null
    dependent ratings/usage; those outputs carry status1. Installed capacity
    columns must exist, with unknown values retained as status2 rather than zero
    facts. Three fuel codes retain electricity0/natural-gas1/propane2. Additional
    published columns are ignored, not misinterpreted as model parameters.

    Optional resolved season columns use ``{mode}_season_start_day/end_day``.
    Building-America season options require these explicit climate-dependent facts.
    Fan climate fraction/months are deliberately not guessed by this row adapter.
    """
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    d = _Decoder(_frame(rows))
    for source in (
        "in.occupants",
        "in.bedrooms",
        "in.geometry_building_type_recs",
        "in.geometry_garage",
    ):
        d.group(source)
    area, status = d.column("in.geometry_floor_area")
    if np.any(status != 0):
        raise ValueError("Missing sampled floor-area option")
    table = d.tables["floor_area_by_bin_and_type"]
    key = area.astype("string") + "|" + pd.Series(d.values["dwelling_type"]).astype(int).astype(str)
    areas = key.map({f"{a}|{kind}": v for a, kinds in table.items() for kind, v in kinds.items()})
    if areas.isna().any():
        raise ValueError("Unsupported sampled floor-area/building-type combination")
    d.put("floor_area_ft2", areas.to_numpy(dtype=np.float64))
    for source in (
        "in.clothes_washer_presence",
        "in.clothes_dryer",
        "in.dishwasher",
        "in.cooking_range",
    ):
        d.group(source)
    # The constructor omits the dryer when its required clothes washer is absent.
    d.put("cd_present", d.values["cd_present"].astype(bool) & d.values["cw_present"].astype(bool))
    d.group("in.clothes_washer", active=d.values["cw_present"].astype(bool), inactive_option="None")
    for source, prefix in (
        ("clothes_washer", "cw"),
        ("clothes_dryer", "cd"),
        ("dishwasher", "dw"),
        ("cooking_range", "cooking"),
    ):
        active = d.values[prefix + "_present"].astype(bool)
        d.group("in." + source + "_usage_level", active=active, inactive_option="100% Usage")
        d.deactivate(prefix, active)
        location = "in." + source + "_location"
        if location in d.frame:
            labels, location_status = d.column(location)
            if np.any(
                active
                & (
                    (location_status != 0)
                    | ~labels.isin(["auto", "conditioned space", "Living Space"]).to_numpy()
                )
            ):
                raise ValueError(f"Unsupported appliance location: {location}")
    for source in (
        "in.plug_loads",
        "in.plug_load_diversity",
        "in.lighting",
        "in.lighting_interior_use",
        "in.lighting_other_use",
        "in.ceiling_fan",
        "in.hot_water_fixtures",
    ):
        d.group(source)
    for prefix in ("plug_other", "plug_tv"):
        base, diversity = prefix + "_base_multiplier", prefix + "_diversity_multiplier"
        d.put(prefix + "_usage_multiplier", d.values.pop(base) * d.values.pop(diversity))
        d.statuses.pop(base)
        d.statuses.pop(diversity)
    d.put("plug_tv_sensible_fraction", 1.0)
    d.put("plug_tv_latent_fraction", 0.0)
    for loc in ("interior", "garage"):
        name = "lighting_" + loc + "_usage_multiplier"
        d.values[name] *= d.values["lighting_present"]
    d.put("ceiling_fan_present", d.values["ceiling_fan_count"] > 0)
    for mode, fallback in (("heating", 68.0), ("cooling", 78.0)):
        d.presence(mode)
        active = d.values[mode + "_present"].astype(bool)
        d.group(f"in.{mode}_setpoint", active=active, inactive_option=f"{int(fallback)}F")
        d.group(f"in.{mode}_setpoint_offset_magnitude", active=active, inactive_option="0F")
        d.group(f"in.{mode}_setpoint_offset_period", active=active, inactive_option="None")
        auto = d.values.pop(mode + "_auto_season").astype(bool)
        d.statuses.pop(mode + "_auto_season")
        for edge, default in (("start", 1), ("end", 365)):
            name = f"{mode}_season_{edge}_day"
            if name in d.frame:
                value = cast(pd.Series, pd.to_numeric(d.frame[name], errors="raise")).to_numpy()
                if not np.isfinite(value).all() or np.any((value < 1) | (value > 365)):
                    raise ValueError(f"Invalid resolved season boundary: {name}")
                d.put(name, value)
            elif auto.any():
                raise ValueError(f"Building-America season requires resolved climate field: {name}")
            else:
                d.put(name, default)
        d.unavailable(mode)
    for name, source in CAPACITY_COLUMNS.items():
        d.capacity(name, source)
    for mode in ("heating", "cooling"):
        flex = "upgrade.demand_flexibility_hvac"
        requires = np.zeros(len(d.frame), dtype=bool)
        if flex in d.frame:
            labels = d.frame[flex].astype("string")
            requires = (labels.notna() & ~labels.isin(["None", "No", "0", "False"])).to_numpy(
                dtype=bool
            )
        d.put(mode + "_requires_setpoint_override", requires)
    if "in.vacancy_status" in d.frame:
        vacancy, status = d.column("in.vacancy_status")
        if np.any(status != 0) or not vacancy.isin(["Occupied", "Vacant"]).all():
            raise ValueError("Unsupported or missing vacancy status")
        d.put("vacant", vacancy.eq("Vacant").to_numpy())
    result = {}
    for name, values in d.values.items():
        if values.dtype == object:
            values = (
                values.astype(bool if isinstance(values[0], (bool, np.bool_)) else float)
                if len(values)
                else values.astype(float)
            )
        target_dtype = (
            torch.bool
            if values.dtype.kind == "b"
            else torch.int64
            if name.endswith(("_code", "_template_code")) or name == "dwelling_type"
            else dtype
        )
        result[name] = torch.as_tensor(values, dtype=target_dtype, device=device)
        result[name + STATUS_SUFFIX] = torch.as_tensor(
            d.statuses[name], dtype=torch.uint8, device=device
        )
    return result
