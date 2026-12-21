"""Clock alignment and six-channel EPW inputs for inference."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from building_timeseries_modeling.inference.weather import Weather, assign_clocks
from building_timeseries_modeling.resstock.sizing import WeatherSite


@pytest.fixture(scope="module")
def epw() -> str:
    headers = [
        "LOCATION,Chicago,IL,USA,Test,725300,41.98,-87.93,-6,231",
        "DESIGN CONDITIONS,0",
        "TYPICAL/EXTREME PERIODS,0",
        "GROUND TEMPERATURES,0",
        "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
        "COMMENTS 1,",
        "COMMENTS 2,",
        "DATA PERIODS,1,1,Data,Tuesday,1/1,12/31",
    ]
    # Vary the source year as in a TMY.
    rows = [
        f"{1990 + t.month},{t.month},{t.day},{t.hour + 1},60,?,"
        "15,0,42,0,0,0,0,90,100,70,0,0,0,0,0,3"
        for t in pd.date_range("2018-01-01", periods=8760, freq="h")
    ]
    return "\n".join(headers + rows)


def test_epw_channels_and_location(tmp_path: Path, epw: str) -> None:
    path = tmp_path / "site.epw"
    path.write_text(epw)
    weather = Weather.from_epw(path)
    assert weather.site == WeatherSite(41.98, -87.93, 231, "725300")
    assert weather.utc_offset_hours == -6
    expected = torch.tensor([15.0, 42, 3, 90, 100, 70]).expand(1, 8760, 6)
    torch.testing.assert_close(weather.hourly, expected)


def test_epw_reject_misalignment_and_missing_solar(tmp_path: Path, epw: str) -> None:
    path = tmp_path / "bad.epw"
    extra_day = "\n" + "\n".join(epw.splitlines()[-24:])
    for invalid, message in (
        (epw + extra_day, "non-leap"),
        (epw.replace("1991,1,1,2,60", "1991,1,1,1,60"), "calendar"),
        (epw.replace("1991,1,1,2,60", "1991,1,1,2,0"), "calendar"),
        (epw.replace("90,100,70", "90,9999,70", 1), "DNI at hourly record 1"),
    ):
        path.write_text(invalid)
        with pytest.raises(ValueError, match=message):
            Weather.from_epw(path)


def test_county_and_explicit_clock_alignment() -> None:
    weather = Weather(torch.zeros(8760, 6), WeatherSite(33.4, -112, 330), -7)
    rows = pd.DataFrame(
        {"in.county": pd.Categorical(["AZ, Maricopa County", "G0400130", "CO, Denver County"])},
        index=pd.Index(["a", "b", "c"]),
    )
    result = assign_clocks(rows, weather)
    assert result.index.equals(rows.index) and "dst_start_day" not in rows
    assert result["utc_offset_hours"].tolist() == [-7, -7, -7]
    assert result["dst_start_day"].tolist() == [0, 0, 70]
    assert result["dst_end_day"].tolist() == [0, 0, 308]
    explicit = result.drop(columns=["in.county", "utc_offset_hours"])
    assert assign_clocks(explicit, weather)["utc_offset_hours"].tolist() == [-7, -7, -7]
    flags = pd.DataFrame({"dst_enabled": [True, False]})
    assert assign_clocks(flags, weather)["dst_start_day"].tolist() == [70, 0]

    with pytest.raises(ValueError, match="dst_enabled"):
        assign_clocks(rows.assign(dst_enabled=True), weather)
    with pytest.raises(ValueError, match="UTC offset"):
        assign_clocks(pd.DataFrame({"in.county": ["IL, Cook County"]}), weather)
    with pytest.raises(ValueError, match="dst_end_day"):
        assign_clocks(result.assign(dst_end_day=308), weather)
    with pytest.raises(ValueError, match="UTC offset"):
        assign_clocks(explicit.assign(utc_offset_hours=-5), weather)
