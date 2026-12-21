"""Port of the pinned Building America lighting profile; see UPSTREAM_LICENSE.md."""

import math

import numpy as np

from .resources import FloatArray


def lighting_profile(
    latitude: float, longitude: float, utc_offset: float, monthly_multiplier: FloatArray
) -> FloatArray:
    """Return [12,24] fractions, normalized by the maximum over the whole year."""
    sunset = np.array(
        [
            16.22214058,
            17.08642353,
            17.98324493,
            19.83547864,
            20.65149672,
            21.20662992,
            21.12124777,
            20.37458274,
            19.25834757,
            18.08155615,
            16.14359164,
            15.75571306,
        ]
    )
    if latitude < 51.49:
        for month in range(12):
            day = (month + 1) * 30 - 15
            declination = 23.45 * math.sin(0.9863 * (284 + day) * 0.01745329)
            b = math.radians((day - 1) * 0.9863)
            equation = 0.01667 * (
                0.01719
                + 0.42815 * math.cos(b)
                - 7.35205 * math.sin(b)
                - 3.34976 * math.cos(2 * b)
                - 9.37199 * math.sin(2 * b)
            )
            angle = math.degrees(
                math.acos(-math.tan(math.radians(latitude)) * math.tan(math.radians(declination)))
            )
            sunset[month] = (
                int(3 <= month <= 9)
                + 12
                + angle / 15
                - equation
                - (-utc_offset * 15 + longitude) / 15
            )
    june = [0.060, 0.040, 0.035, 0.025, 0.020, 0.020, 0.020, 0.020, 0.020, 0.020]
    a1, lag1, sd1 = 0.929707907917098, 2.45016230615269, 1.58679810983444
    a2, lag2, sd2 = 1.1372291802273, 20.1501965859073, 2.36567663279954
    result = np.empty((12, 24))
    for month in range(12):
        half = np.zeros(48)
        half[:10] = june
        for k in range(9, 18):
            hour = (k + 1) * 0.5
            half[k] = (
                half[8]
                - 0.15 / (2 * math.pi) * math.sin(2 * math.pi * (hour - 4.5) / 3.5)
                + 0.15 / 3.5 * (hour - 4.5)
            ) * monthly_multiplier[month]
        for k in range(17, 30):
            hour = (k + 1) * 0.5
            half[k] = (
                half[16]
                + 0.02 / (2 * math.pi) * math.sin(2 * math.pi * (hour - 8.5) / 5.5)
                - 0.02 / 5.5 * (hour - 8.5)
            ) * monthly_multiplier[month]
        spread = 25.5 / (abs(6.5 - (month + 1)) + 20) * sd1
        for k in range(29, 46):
            hour = (k + 1) * 0.5
            half[k] = half[28] + a1 * math.exp(
                -((hour - (sunset[month] + lag1)) ** 2) / (2 * spread**2)
            ) / (spread * math.sqrt(2 * math.pi))
        for k in range(45, 47):
            hour = (k + 1) * 0.5
            first = half[44] + a1 * math.exp(
                -((hour - (sunset[month] + lag1)) ** 2) / (2 * spread**2)
            ) / (spread * math.sqrt(2 * math.pi))
            second = 0.04 + a2 * math.exp(-((hour - lag2) ** 2) / (2 * sd2**2)) / (
                sd2 * math.sqrt(2 * math.pi)
            )
            half[k] = min(first, second) if lag2 < sunset[month] + lag1 else max(first, second)
        for k in range(46, 48):
            half[k] = 0.04 + a2 * math.exp(-(((k + 1) * 0.5 - lag2) ** 2) / (2 * sd2**2)) / (
                sd2 * math.sqrt(2 * math.pi)
            )
        result[month] = half.reshape(24, 2).sum(axis=1)
    # The source's intervening monthly/annual factors reduce to a common scalar,
    # which cancels in initialize_interior_lighting_schedule's maximum normalization.
    return result / result.max()
