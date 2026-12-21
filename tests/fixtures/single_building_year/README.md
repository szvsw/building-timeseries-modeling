# Single dwelling test inputs

These files represent baseline dwelling 30920 in the [ResStock 2025 Release 1 AMY2018 simulation dataset](https://registry.opendata.aws/nrel-pds-building-stock/). The tests use this dwelling to check equipment changes, schedule playback and the hourly prediction interface.

- `features.json` contains the resolved dwelling characteristics, installed capacities and clock settings, including daylight saving start and end days 70 and 308.
- `activities.parquet` contains 35,040 quarter-hour records from the published baseline schedule for this dwelling, including occupancy and eleven activities.
- `weather.parquet` contains 8,760 hourly records for the corresponding weather site. The source archive member is `amy2018-553e2f3e4a6b5e7709e66e5c08071a16325c144f6804892823cabba04ae653f5.parquet`.

Timestamps label the end of each interval. The dwelling's standard UTC offset is −5 hours, so the published fixed-EST schedules are already on its local standard clock. The [ResStock notice](../../../src/building_timeseries_modeling/resstock/UPSTREAM_LICENSE.md) accompanies these inputs.
