"""Smoke checks for the installed distribution and its importable package."""

from importlib import import_module
from importlib.metadata import distribution


def test_installed_package() -> None:
    package = import_module("building_timeseries_modeling")
    metadata = distribution("building-timeseries-modeling").metadata

    assert package.__file__ is not None
    assert metadata["Name"] == "building-timeseries-modeling"
    assert metadata["Version"]
