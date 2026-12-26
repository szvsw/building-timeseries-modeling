"""Select named events on the actual operating weather, in local standard time."""

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd

from ...inference.recorded import RecordedInputs
from ...weather import MeanTemperature, Query, WeatherSeries, select
from ...weather.selection import HOURS


@dataclass
class Windows:
    hours: dict[tuple[str, str], np.ndarray]
    events: pd.DataFrame

    @classmethod
    def prepare(cls, inputs: RecordedInputs, cases: pd.DataFrame, queries: list[Query]) -> Self:
        """One selection per distinct source. Use annual positions, never restart the model."""
        hours, rows = {}, []
        for key in sorted(cases.weather_id.unique()):
            row = inputs.weather.loc[key]
            assigned = cases.loc[cases.weather_id.eq(key), "operating_weather_id"]
            if not assigned.eq(row.operating_weather_id).all():
                raise ValueError("Operating weather identity differs from the release")
            values = inputs._read_weather(key)
            weather = WeatherSeries.from_hourly(values)
            for q in queries:
                result = select(weather, [q])
                hours[key, q.name] = np.flatnonzero(result.mask)
                for event in result.events:
                    start = event.start_day * 24
                    stop = start + event.days * 24
                    anchor = event.anchor_hour
                    center = isinstance(q, MeanTemperature) and q.rank_by == "center_day"
                    rows.append(
                        dict(
                            weather_id=key,
                            operating_weather_id=row.operating_weather_id,
                            source_sha256=row.raw_sha256,
                            query=q.name,
                            rank=event.rank,
                            first_hour_end=start + 1,
                            last_hour_end=(stop - 1) % HOURS + 1,
                            wraps_year=stop > HOURS,
                            hours=stop - start,
                            anchor_hour_end=None if anchor is None else anchor + 1,
                            center_day=(event.start_day + event.days // 2) % 365 + 1
                            if center
                            else None,
                            score=event.score,
                            score_unit=event.units,
                            threshold=event.threshold,
                        )
                    )
        return cls(hours, pd.DataFrame(rows).convert_dtypes())
