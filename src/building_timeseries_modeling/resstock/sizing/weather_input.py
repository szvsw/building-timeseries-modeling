"""Read annual hourly EPW or published ResStock CSV, without native dependencies.

Only sizing-relevant observations are required. Calendars must be complete,
ordered local-standard-time years; no interpolation or missing-value imputation.
EPW historical year labels can vary by month (TMY). CSV timestamps are interval
ending, as in the published AMY2018 files, and must belong to one continuous year.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class WeatherSite:
    latitude: float
    longitude: float
    elevation_m: float
    wmo: str | None = None

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (self.latitude, self.longitude, self.elevation_m)):
            raise ValueError("Site latitude, longitude and elevation must be finite")
        if not -90 <= self.latitude <= 90 or not -180 <= self.longitude <= 180:
            raise ValueError("Site latitude/longitude outside geographic bounds")
        if not -500 <= self.elevation_m <= 9000:
            raise ValueError("Site elevation outside supported terrestrial range [-500, 9000] m")


@dataclass(frozen=True)
class HeaderDesign:
    heating_c: float
    cooling_c: float
    cooling_wetbulb_c: float
    daily_range_c: float


@dataclass(frozen=True)
class HourlyWeather:
    drybulb_c: NDArray[np.float64]  # [H], 8760 or 8784
    relative_humidity: NDArray[np.float64]  # [H], fraction
    wind_m_s: NDArray[np.float64]  # [H]
    month: NDArray[np.int64]  # [H], 1..12
    site: WeatherSite
    header_design: HeaderDesign | None
    header_status: str

    @classmethod
    def from_array(cls, values: NDArray, site: WeatherSite) -> HourlyWeather:
        """Complete ordered Jan-Dec hours [H,3]: C, RH percent, wind m/s."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 3 or len(values) not in (8760, 8784):
            raise ValueError("Provide a complete hourly year [8760 or 8784,3]")
        year = 2000 if len(values) == 8784 else 2001
        month = pd.Series(pd.date_range(f"{year}-01-01", periods=len(values), freq="h")).dt.month
        result = cls(
            values[:, 0],
            values[:, 1] / 100,
            values[:, 2],
            month.to_numpy(dtype=np.int64),
            site,
            None,
            "missing",
        )
        result.validate()
        return result

    def validate(self) -> None:
        count = len(self.drybulb_c)
        if count not in (8760, 8784):
            raise ValueError("Weather requires a complete hourly year")
        for name, values, low, high in (
            ("drybulb C", self.drybulb_c, -90, 70),
            ("RH fraction", self.relative_humidity, 0, 1),
            ("wind m/s", self.wind_m_s, 0, 75),
        ):
            if values.shape != (count,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid/missing {name}")
            if ((values < low) | (values > high)).any():
                raise ValueError(f"Invalid/missing {name}")
        year = 2000 if count == 8784 else 2001
        expected = pd.Series(pd.date_range(f"{year}-01-01", periods=count, freq="h")).dt.month
        if not np.array_equal(self.month, expected):
            raise ValueError("Weather months must cover a complete ordered calendar")


def _header_design(row: list[str]) -> tuple[HeaderDesign | None, str]:
    try:
        if row[0].strip().upper() != "DESIGN CONDITIONS":
            return None, "missing"
        count = int(row[1])
        if count == 0:
            return None, "missing"
        if count < 0:
            raise ValueError
        h, c = row.index("Heating"), row.index("Cooling")
        design = HeaderDesign(
            float(row[h + 3]), float(row[c + 5]), float(row[c + 6]), float(row[c + 2])
        )
        if not (
            -90 <= design.heating_c <= 50
            and design.heating_c < design.cooling_c <= 70
            and -90 <= design.cooling_wetbulb_c <= design.cooling_c
            and 0 <= design.daily_range_c <= 60
        ):
            raise ValueError
        return design, "valid-first-of-multiple" if count > 1 else "valid"
    except (IndexError, ValueError):
        return None, "invalid"


def read_weather(path: Path | str, *, site: WeatherSite | None = None) -> HourlyWeather:
    """Explicit site replaces the entire EPW location; CSV requires one.

    WMO is optional. Omit it in an override if the original station identity is
    untrusted. Coordinates cannot be inferred from temperature observations.
    """
    path = Path(path)
    payload = path.read_bytes()
    # EPW comments can have legacy characters; field names and numeric data are ASCII.
    text = payload.decode("utf-8-sig", errors="replace")
    header: HeaderDesign | None = None
    status = "absent-in-csv"
    if path.suffix.lower() == ".epw":
        headers = list(csv.reader(io.StringIO("\n".join(text.splitlines()[:8]))))
        if len(headers) != 8:
            raise ValueError("EPW requires eight header records")
        if site is None:
            try:
                loc = headers[0]
                if loc[0].strip().upper() != "LOCATION":
                    raise ValueError
                site = WeatherSite(float(loc[6]), float(loc[7]), float(loc[9]), loc[5])
            except (IndexError, ValueError) as error:
                raise ValueError("Invalid EPW location; supply an explicit WeatherSite") from error
        header, status = _header_design(headers[1])
        data = pd.read_csv(
            io.StringIO(text),
            skiprows=8,
            header=None,
            usecols=pd.Index([1, 2, 3, 4, 6, 8, 21]),
            dtype=np.float64,
        )
        dates = None
        db, rh, wind = (data[i].to_numpy(dtype=np.float64) for i in (6, 8, 21))
    elif path.suffix.lower() == ".csv":
        if site is None:
            raise ValueError("Published weather CSV has no location: supply WeatherSite")
        columns = [
            "date_time",
            "Dry Bulb Temperature [°C]",
            "Relative Humidity [%]",
            "Wind Speed [m/s]",
        ]
        data = pd.read_csv(io.StringIO(text), usecols=lambda c: c in columns)
        dates = pd.DatetimeIndex(pd.to_datetime(data[columns[0]], errors="raise"))
        if dates.tz is not None:
            raise ValueError("CSV timestamps must be local standard time without timezone offsets")
        dates = pd.DatetimeIndex(dates.to_numpy(dtype="datetime64[ns]") - np.timedelta64(1, "h"))
        db, rh, wind = (data[c].to_numpy(dtype=np.float64) for c in columns[1:])
    else:
        raise ValueError("Weather input must be .epw or published-format .csv")
    if len(db) not in (8760, 8784):
        raise ValueError(f"Expected a complete hourly year (8760/8784 rows), got {len(db)}")
    year = (
        (2000 if len(db) == 8784 else 2001) if dates is None else cast(pd.Timestamp, dates[0]).year
    )
    expected = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
    calendar = pd.Series(expected).dt
    if dates is not None:
        valid_calendar = dates.equals(expected)
    else:
        valid_calendar = (
            np.array_equal(data[1], calendar.month)
            and np.array_equal(data[2], calendar.day)
            and np.array_equal(data[3], calendar.hour + 1)
            and (bool((data[4] == 60).all()) or bool((data[4] == 0).all()))
        )
    if not valid_calendar:
        raise ValueError("Weather calendar has missing, duplicate, unordered or non-hourly records")
    for name, values, low, high in (
        ("drybulb C", db, -90, 70),
        ("RH percent", rh, 0, 100),
        ("wind m/s", wind, 0, 75),
    ):
        bad = ~np.isfinite(values) | (values < low) | (values > high)
        if bad.any():
            raise ValueError(
                f"Invalid/missing {name} at data rows {np.flatnonzero(bad)[:8].tolist()}"
            )
    assert site is not None
    return HourlyWeather(
        db,
        rh / 100,
        wind,
        calendar.month.to_numpy(dtype=np.int64),
        site,
        header,
        status,
    )
