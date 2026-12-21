"""Deterministic whole-building assignments and explicit weather reservations."""

from dataclasses import dataclass
from typing import Self, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class WeatherHoldoutSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    validation_groups: tuple[str, ...] = ()
    test_groups: tuple[str, ...] = ()
    excluded_fit_weather_ids: tuple[str, ...] = ()
    require_unseen_weather: bool = True

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if set(self.validation_groups) & set(self.test_groups):
            raise ValueError("Validation/test weather groups must be disjoint")
        return self


class SplitSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int = 20261101
    validation_fraction: float = Field(default=0.1, ge=0, lt=1)
    test_fraction: float = Field(default=0.1, ge=0, lt=1)
    weather_holdout: WeatherHoldoutSpec = WeatherHoldoutSpec()
    excluded_building_ids: tuple[int, ...] = ()

    @model_validator(mode="after")
    def fractions(self) -> Self:
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("Reserve a positive fitting fraction")
        return self


@dataclass(frozen=True)
class SplitPlan:
    buildings: pd.DataFrame  # building_id, role
    reserved_weather: frozenset[str]  # numerical content identities
    spec: SplitSpec

    def apply(self, observations: pd.DataFrame) -> pd.DataFrame:
        """Join building roles; filter forbidden fitting weather, never reassign buildings."""
        rows = observations.merge(
            self.buildings, on="building_id", how="left", validate="many_to_one"
        )
        if rows.role.isna().any():
            raise ValueError("Observation contains an unassigned building")
        blocked = rows.role.eq("train") & rows.weather_content_id.isin(self.reserved_weather)
        rows["eligible"] = ~rows.role.eq("excluded") & ~blocked
        rows["exclusion_reason"] = np.where(
            blocked, "reserved_weather", np.where(rows.role.eq("excluded"), "building", "")
        )
        return rows


def make_splits(observations: pd.DataFrame, spec: SplitSpec) -> SplitPlan:
    """Input includes building_id, weather_site_id and numerical weather_content_id.

    A site's reservation follows the building across all its observed weather.
    Exact content exclusions additionally remove fitting observations using the
    same bytes elsewhere. They never silently move buildings between roles.
    """
    required = {"building_id", "weather_site_id", "weather_content_id"}
    if not required.issubset(observations) or observations[list(required)].isna().to_numpy().any():
        raise ValueError("Provide complete building/site/content identities")
    if observations.groupby("building_id").weather_site_id.nunique().gt(1).any():
        raise ValueError("Each building must have one geographic weather-site identity")
    buildings = (
        cast(pd.DataFrame, observations[["building_id", "weather_site_id"]])
        .drop_duplicates()
        .sort_values("building_id")
        .reset_index(drop=True)
    )
    buildings["role"] = "train"
    weather = spec.weather_holdout
    buildings.loc[buildings.weather_site_id.isin(weather.validation_groups), "role"] = (
        "validation_unseen_weather"
    )
    buildings.loc[buildings.weather_site_id.isin(weather.test_groups), "role"] = (
        "test_unseen_weather"
    )
    buildings.loc[buildings.building_id.isin(spec.excluded_building_ids), "role"] = "excluded"
    rng = np.random.default_rng(spec.seed)
    for _, group in buildings.loc[buildings.role.eq("train")].groupby("weather_site_id", sort=True):
        order = rng.permutation(group.index.to_numpy())
        n = len(order)
        val = min(max(n - 1, 0), round(n * spec.validation_fraction))
        test = min(max(n - val - 1, 0), round(n * spec.test_fraction))
        buildings.loc[order[:val], "role"] = "validation_seen_weather"
        buildings.loc[order[val : val + test], "role"] = "test_seen_weather"
    reserved = set(weather.excluded_fit_weather_ids)
    if weather.require_unseen_weather:
        held = buildings.loc[
            buildings.role.isin(("validation_unseen_weather", "test_unseen_weather")), "building_id"
        ]
        reserved.update(observations.loc[observations.building_id.isin(held), "weather_content_id"])
    return SplitPlan(
        cast(pd.DataFrame, buildings[["building_id", "role"]]), frozenset(reserved), spec
    )
