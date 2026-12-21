"""One local-standard weather year and the ResStock schedule playback clock."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ..resstock.sizing import WeatherSite


@dataclass(frozen=True, eq=False)
class Weather:
    """Hourly weather at one site, in local standard time throughout the year.

    Supply a CPU tensor [8760, 6] or [1, 8760, 6] in January to December order.
    Columns are dry bulb (°C), relative humidity (%), wind speed (m/s), and
    global horizontal, direct normal and diffuse horizontal radiation (W/m²).
    The stored tensor has shape [1, 8760, 6] and dtype float32. Its first
    record covers midnight to 01:00. Only schedule playback uses DST.
    """

    hourly: Tensor = field(repr=False)
    site: WeatherSite
    utc_offset_hours: float

    def __post_init__(self) -> None:
        if not isinstance(self.site, WeatherSite) or not -12 <= self.utc_offset_hours <= 14:
            raise ValueError("Provide a WeatherSite and a valid standard UTC offset in hours")
        x = self.hourly
        if x.device.type != "cpu" or x.shape not in ((8760, 6), (1, 8760, 6)):
            raise ValueError("Expected one non-leap year on CPU, shape [8760, 6] or [1, 8760, 6]")
        x = x.detach().reshape(1, 8760, 6).float()
        # An EPW missing-value code (e.g. 9999 Wh/m²) can be finite.
        values = x[0].numpy()
        invalid = (
            ~np.isfinite(values)
            | (values < [-90, 0, 0, 0, 0, 0])
            | (values > [70, 100, 75, 2000, 2000, 2000])
        )
        if invalid.any():
            hour, channel = np.argwhere(invalid)[0]
            field = ("dry bulb", "RH percent", "wind speed", "GHI", "DNI", "DHI")[channel]
            raise ValueError(f"Invalid or missing {field} at hourly record {hour + 1}")
        object.__setattr__(self, "hourly", x)

    @classmethod
    def from_epw(cls, path: str | Path) -> Self:
        """Read an ordered annual EPW, mapping month, day and hour to the 2018 model year.

        Source year labels may change in a typical year. Dates must form one
        complete non-leap year. Hours are 1 through 24, with minutes uniformly 60 or 0.
        """
        with Path(path).open(encoding="utf-8-sig", errors="replace", newline="") as file:
            site = next(csv.reader([file.readline()]))
            for _ in range(6):
                file.readline()
            periods = next(csv.reader([file.readline()]))
            if len(site) < 10 or site[0].strip().upper() != "LOCATION":
                raise ValueError("Missing EPW LOCATION header")
            try:
                location = WeatherSite(float(site[6]), float(site[7]), float(site[9]), site[5])
                offset = float(site[8])
            except ValueError as error:
                raise ValueError("Invalid EPW coordinates, elevation or UTC offset") from error
            if [s.strip().upper() for s in periods[:3]] != ["DATA PERIODS", "1", "1"]:
                raise ValueError("Expected one hourly EPW data period")
            columns = pd.Index([1, 2, 3, 4, 6, 8, 13, 14, 15, 21])
            data = pd.read_csv(file, header=None, usecols=columns, dtype=np.float64)

        if len(data) != 8760:
            raise ValueError("EPW must contain exactly 8760 hourly records in a non-leap year")
        hours = pd.Series(pd.date_range("2018-01-01", periods=8760, freq="h")).dt
        if not (
            np.array_equal(data[1], hours.month)
            and np.array_equal(data[2], hours.day)
            and np.array_equal(data[3], hours.hour + 1)
            and (bool(data[4].eq(60).all()) or bool(data[4].eq(0).all()))
        ):
            raise ValueError("EPW calendar has missing, repeated, unordered or misaligned hours")
        # EPW radiation is Wh/m² over each one-hour interval, numerically its mean W/m².
        hourly = data[[6, 8, 21, 13, 14, 15]].to_numpy(dtype=np.float32)
        return cls(torch.from_numpy(hourly), location, offset)


@cache
def _county_clocks() -> pd.DataFrame:
    """Index the release's county policy by both sampled label and published GISJOIN."""
    table = pd.read_csv(Path(__file__).with_name("county_clocks.tsv"), sep="\t", comment="#")
    return pd.concat([table.set_index("county"), table.set_index("gisjoin")])


def assign_clocks(frame: pd.DataFrame, weather: Weather) -> pd.DataFrame:
    """Copy dwelling rows and bind their standard UTC offset and DST playback dates.

    The 2018 models use inclusive local-standard days 70 through 308 for counties
    observing DST, or 0/0 otherwise. Supplied clocks must agree with the
    county and weather. Without a county, provide both DST dates explicitly
    or the release's boolean dst_enabled flag.
    """
    rows = frame.copy()
    names = ("dst_start_day", "dst_end_day")
    if (names[0] in rows) != (names[1] in rows):
        raise ValueError("Supply both dst_start_day and dst_end_day")
    key = next((k for k in ("in.county", "county", "County") if k in rows), None)
    if key is not None:
        clocks = _county_clocks().reindex(rows[key]).set_axis(rows.index)
        missing = clocks["utc_offset_hours"].isna()
        if bool(missing.any()):
            raise ValueError(f"Unknown ResStock county {rows.loc[missing, key].iloc[0]!r}")
        mismatch = clocks["utc_offset_hours"].ne(weather.utc_offset_hours)
        if bool(mismatch.any()):
            county = rows.loc[mismatch, key].iloc[0]
            raise ValueError(f"UTC offset for {county!r} differs from the weather")
        enabled = clocks["dst_enabled"].to_numpy(dtype=bool)
    elif "dst_enabled" in rows:
        enabled = rows["dst_enabled"].eq(True).fillna(False).to_numpy(dtype=bool)
    elif "dst_start_day" in rows:
        enabled = rows["dst_start_day"].eq(70).fillna(False).to_numpy(dtype=bool)
    else:
        raise ValueError("Provide in.county, dst_enabled or explicit dst_start_day and dst_end_day")
    for name, expected in (
        ("dst_enabled", enabled),
        ("dst_start_day", enabled * 70),
        ("dst_end_day", enabled * 308),
    ):
        if name in rows:
            agrees = rows[name].eq(expected)
            if not bool(agrees.fillna(False).all()):
                raise ValueError(f"{name} disagrees with the 2018 clock (DST days 70/308 or 0/0)")
        if name != "dst_enabled":
            rows[name] = expected
    if "utc_offset_hours" in rows:
        agrees = rows["utc_offset_hours"].eq(weather.utc_offset_hours)
        if not bool(agrees.fillna(False).all()):
            raise ValueError("Dwelling UTC offset differs from the weather")
    rows["utc_offset_hours"] = weather.utc_offset_hours
    return rows
