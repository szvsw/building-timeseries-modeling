"""Geographic inventory evidence should update ancestors and propagate through each trial."""

import pandas as pd
import pytest
import torch

from building_timeseries_modeling import Categorical, Sampler
from building_timeseries_modeling.resstock.sampling import ProbabilityTable


def stock():
    # PUMA 1 spans two counties with a 3:1 population ratio. PUMA 2 is entirely in B.
    location = ProbabilityTable.independent("County and PUMA", {"A1": 3, "B1": 1, "B2": 4})
    places = {"County and PUMA": location.options}
    tables = [
        location,
        ProbabilityTable("PUMA", ("1", "2"), torch.tensor([[1, 0], [1, 0], [0, 1]]), places),
        ProbabilityTable("County", ("A", "B"), torch.tensor([[1, 0], [0, 1], [0, 1]]), places),
        ProbabilityTable.independent("Vintage", {"old": 1, "new": 1}),
        ProbabilityTable(
            "Heating Fuel",
            ("gas", "electric"),
            torch.tensor([[9, 1], [1, 9], [3, 7], [7, 3]]),
            {"County": ("A", "A", "B", "B"), "Vintage": ("old", "new", "old", "new")},
        ),
        ProbabilityTable(
            "Has PV", ("No", "Yes"), torch.tensor([[1, 0], [1, 1]]), {"Vintage": ("old", "new")}
        ),
        ProbabilityTable(
            "Insulation",
            ("poor", "good"),
            torch.tensor([[1, 0], [0, 1]]),
            {"Vintage": ("old", "new")},
        ),
    ]
    return Sampler(tables, vocabularies={t.name: t.options for t in tables})


@pytest.mark.parametrize("scenario", ["default", "custom_prior", "shared_county", "no_joint"])
def test_inventory_propagates_observed_fuel_back_to_vintage_and_on_to_insulation(
    scenario, monkeypatch
):
    sampler = stock()
    if scenario == "no_joint":
        # Force the same path as a nationwide floor-area observation.
        monkeypatch.setattr(
            "building_timeseries_modeling.resstock.sampling.plan._MAX_JOINT_ENTRIES", 1
        )
    if scenario == "custom_prior":
        sampler = sampler.with_priors({"Vintage": Categorical({"old": 1, "new": 2})})
    if scenario == "shared_county":
        sampler = sampler.condition({"County": "B"})
    observations = pd.DataFrame(
        {"PUMA": ["1", "2", "1", "1"], "Heating Fuel": ["gas", "gas", None, "electric"]},
        index=pd.Index([12, 4, 19, 8]),
    )
    inventory = sampler.condition(observations)
    batch = inventory.sample(trials=5000, seed=37)
    assert torch.equal(batch.codes, inventory.sample(trials=5000, seed=37).codes)
    assert batch.building_ids is not None and batch.building_ids.equals(observations.index)
    frame = batch.to_frame()
    assert frame["in.has_pv"].eq("No").to_numpy().all()
    if scenario == "shared_county":
        assert frame["in.county"].eq("B").to_numpy().all()
    for field, name in [("PUMA", "in.puma"), ("Heating Fuel", "in.heating_fuel")]:
        for position, value in enumerate(observations[field]):
            if value is not None:
                assert (frame[name].to_numpy().reshape(-1, 4)[:, position] == value).all()

    # No PV doubles the prior odds of old. In PUMA 1, averaging the gas table over
    # counties gives 0.75 for old and 0.25 for new. In B these are 0.30 and 0.70.
    old_odds = 1 if scenario == "custom_prior" else 2
    gas = 0.30 if scenario == "shared_county" else 0.75
    expected = []
    for likelihood in (gas, 0.30, 0.50, 1 - gas):
        mass = old_odds * likelihood
        expected.append(mass / (mass + 1 - likelihood))

    old = frame["in.vintage"].eq("old").to_numpy()
    assert old.reshape(-1, 4).mean(axis=0).tolist() == pytest.approx(expected, abs=0.03)
    assert (frame["in.insulation"].eq("poor").to_numpy() == old).all()


def test_rare_observations_use_exact_fallback_without_filling_impossible_rows():
    # A tiny joint budget fits Area but cannot combine it with Vintage.
    # Observing the very rare signal forces a known vintage in that row.
    tables = [
        ProbabilityTable.independent("Area", {"A": 1, "B": 1}),
        ProbabilityTable.independent("Vintage", {"old": 1, "new": 1}),
        ProbabilityTable(
            "Signal",
            ("rare", "common", "impossible"),
            torch.tensor([[1e-25, 1, 0], [0, 1, 0]], dtype=torch.float64),
            {"Vintage": ("old", "new")},
        ),
    ]
    sampler = Sampler(tables, vocabularies={t.name: t.options for t in tables})
    rows = pd.DataFrame(
        {"Area": ["A", "B", "B", "A"], "Signal": ["rare", "common", "rare", "rare"]},
        index=pd.Index(["east", "south", "west", "north"]),
    )
    inventory = sampler.condition(rows, max_factor_entries=2)
    sampled = inventory.sample(trials=100, seed=42).to_frame()
    for name in rows.columns:
        assert sampled["in." + name.lower()].tolist() == rows[name].tolist() * 100
    assert sampled.loc[sampled["in.signal"] == "rare", "in.vintage"].unique().tolist() == ["old"]
    assert sampled.loc[sampled["in.signal"] == "common", "in.vintage"].nunique() == 2

    rows.loc["west", "Signal"] = "impossible"
    with pytest.raises(ValueError, match=r"west.*zero probability"):
        sampler.condition(rows, max_factor_entries=2).sample(trials=10, seed=0)


def test_inventory_across_batches_with_compiled_and_unobserved_rows():
    rows = pd.DataFrame({"PUMA": ["1", None, "2", "1"]}, index=pd.Index([21, 54, 20, 0]))
    inventory = stock().condition(rows).compile()
    draws = inventory.sample(trials=22_000, seed=37)
    puma = draws.column("PUMA").reshape(22_000, 4)
    assert (puma[:, 0] == 2).all() and (puma[:, 3] == 2).all()
    assert (puma[:, 2] == 3).all() and puma[:, 1].unique().numel() == 2
    assert (draws.column("Has PV") == 2).all()
