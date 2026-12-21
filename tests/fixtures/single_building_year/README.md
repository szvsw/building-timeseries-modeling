# Single dwelling test inputs

The tests use simulated South Carolina dwelling 30920 (baseline, upgrade 0) from [ResStock 2025 Release 1 (AMY 2018)](https://doi.org/10.25984/1876417) to check equipment changes, schedule playback and hourly prediction.

- `features.json` contains the resolved dwelling characteristics, installed capacities and clock settings, including daylight saving start and end days 70 and 308.
- `activities.parquet` retains occupancy and eleven activities from the [baseline schedules](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1/timeseries_individual_buildings/by_state/upgrade=0/state=SC/30920-0.parquet) for all 35,040 quarter hours.
- `weather.parquet` retains temperature, relative humidity, wind speed and three solar radiation series from the [hourly weather CSV](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1/weather/state=SC/G4500150_2018.csv) for all 8,760 hours.

The Parquet files use shorter column names and preserve the selected values and interval-ending timestamps. The dwelling's standard UTC offset is −5 hours, so the published fixed-EST schedules already use its local standard clock.

## Data attribution

Data includes information from the ResStock™ dataset developed by the National Renewable Energy Laboratory (NREL) with funding from the U.S. Department of Energy (DOE).

The [OEDI release record](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1/citation.txt) lists the dataset by Parker et al. (2025) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See also Reyna et al. (2025), [ResStock Technical Reference Documentation](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1/ResStockTechnicalReferenceGuide_2025_1.pdf), the [data disclaimer](https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/2025/resstock_amy2018_release_1/README_resstock_2025_1.pdf#page=15) and the separate [ResStock software notice](../../../src/building_timeseries_modeling/resstock/UPSTREAM_LICENSE.md).
