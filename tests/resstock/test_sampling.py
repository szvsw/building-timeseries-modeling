"""Probability semantics, canonical indices, and invalid graph/table failures."""

import itertools

import pandas as pd
import pytest
import torch

from building_timeseries_modeling import Sampler as InferenceSampler
from building_timeseries_modeling.resstock.sampling import (
    Categorical,
    ConditioningSizeExceeded,
    ProbabilityTable,
    Sampler,
    SamplingBudgetExceeded,
)


def model(device="cpu"):
    # Deliberately different TSV/canonical ordering and a vocabulary-only label.
    return Sampler(
        [
            ProbabilityTable.independent("Vintage", {"old": 0.2, "new": 0.8}),
            ProbabilityTable(
                "Infiltration",
                ("high", "low"),
                torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float64),
                {"Vintage": ("old", "new")},
            ),
            ProbabilityTable(
                "Child",
                ("yes", "no"),
                torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64),
                {"Infiltration": ("high", "low")},
            ),
        ],
        vocabularies={
            "Vintage": ("new", "old", "unused"),
            "Infiltration": ("low", "high"),
            "Child": ("no", "yes"),
        },
        device=device,
    )


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_prior_posterior_and_canonical_indices(device):
    sampler = model(device)
    generator = torch.Generator(device=device).manual_seed(19)
    prior = sampler.sample(20_000, generator=generator)
    assert abs((prior.column("Vintage") == 3).double().mean().item() - 0.2) < 0.015
    assert prior.column("Vintage").max() == 3  # never the unused option
    assert torch.equal(prior.column("Child"), prior.column("Infiltration"))
    result = sampler.rejection_sample(
        10_000,
        {"Infiltration": "high"},
        generator=generator,
        max_candidates=100_000,
        batch_size=10_000,
    )
    # P(old | high) = .2*.9 / (.2*.9 + .8*.1), not the prior .2.
    posterior_old = (result.samples.column("Vintage") == 3).double().mean().item()
    assert abs(posterior_old - 9 / 13) < 0.025
    assert (result.samples.column("Infiltration") == 3).all()
    assert (result.samples.column("Child") == 3).all()
    assert result.report.shortfall == 0
    frame = result.samples.to_frame()
    assert set(frame["in.infiltration"].astype(str)) == {"high"}
    assert frame["in.vintage"].cat.categories.tolist() == ["new", "old", "unused"]
    assert result.report.evidence_nodes == ("in.vintage", "in.infiltration")


def test_seed_uses_an_independent_generator():
    sampler = model().condition({"Vintage": ["new", "old"]})
    before = torch.get_rng_state()
    a = sampler.sample(200, seed=123)
    b = sampler.sample(200, generator=torch.Generator().manual_seed(123))
    assert torch.equal(a.codes, b.codes)
    assert torch.equal(before, torch.get_rng_state())
    with pytest.raises(ValueError, match="either seed or generator"):
        sampler.sample(1, generator=torch.Generator(), seed=123)


def test_independent_prior_replaces_parent_effect_before_conditioning(tmp_path):
    path = tmp_path / "sampler.pt"
    model().save(path)
    sampler = Sampler.load(path)
    # With infiltration now independent, observing its child cannot update vintage.
    changed = sampler.with_priors({"Infiltration": Categorical({"high": 3, "low": 1})})
    posterior = changed.condition({"Child": "yes"})
    assert posterior.conditioning is not None
    assert posterior.conditioning.evidence_probability == pytest.approx(0.75)
    draws = posterior.sample(10_000, seed=28)
    assert (draws.column("Infiltration") == 3).all()
    assert (draws.column("Vintage") == 3).double().mean().item() == pytest.approx(0.2, abs=0.02)
    original = sampler.condition({"Child": "yes"})
    assert original.conditioning is not None
    assert original.conditioning.evidence_probability == pytest.approx(0.26)
    with pytest.raises(ValueError, match="before conditioning"):
        original.with_priors({"Child": Categorical({"yes": 10})})
    with pytest.raises(ValueError, match="positive probability"):
        sampler.with_priors({"Child": Categorical({"yes": 0})})


def test_inference_defaults_are_joint_evidence_on_draw_and_reload(tmp_path):
    tables = [
        ProbabilityTable.independent("Vintage", {"old": 1, "new": 1}),
        ProbabilityTable(
            "Has PV",
            ("No", "Yes"),
            torch.tensor([[9, 1], [1, 9]]),
            {"Vintage": ("old", "new")},
        ),
        ProbabilityTable.independent("Electric Vehicle Ownership", {"No": 1, "Yes": 1}),
    ]
    raw = Sampler(tables, vocabularies={t.name: t.options for t in tables})
    path = tmp_path / "stock.pt"
    raw.save(path)
    public = InferenceSampler.load(path)
    restricted = raw.condition({"Has PV": "No", "Electric Vehicle Ownership": "No"})
    assert torch.equal(
        public.condition({}).sample(50, seed=11).codes, restricted.sample(50, seed=11).codes
    )
    # National draws and narrow-budget fallbacks must update Vintage as well.
    for model in (public, public.condition({}, max_factor_entries=1)):
        draws = model.sample(4000, seed=32, batch_size=1024).to_frame()
        assert draws["in.has_pv"].eq("No").to_numpy().all()
        assert draws["in.electric_vehicle_ownership"].eq("No").to_numpy().all()
        assert draws["in.vintage"].eq("old").to_numpy().mean() == pytest.approx(0.90, abs=0.025)
    assert raw.sample(200, seed=32).column("Has PV").unique().numel() == 2
    with pytest.raises(ValueError, match=r"in\.has_pv"):
        public.condition({"Has PV": "Yes"})
    with pytest.raises(ValueError, match="building 12"):
        public.condition(pd.DataFrame({"Has PV": ["Yes"]}, index=pd.Index([12])))
    with pytest.raises(ValueError, match="duplicate"):
        public.condition(pd.DataFrame({"Has PV": ["No"], "in.has_pv": [None]}))
    rows = pd.DataFrame({"Vintage": ["old", None], "Has PV": [None, "No"]})
    stock = public.condition(rows).compile()
    assert stock.sample(trials=20, seed=4).to_frame()["in.has_pv"].eq("No").to_numpy().all()


def test_inventory_compile_reuses_distributions_and_draws_fresh_samples(monkeypatch):
    sampler = model()
    inventory = sampler.condition(pd.DataFrame({"Vintage": ["old", "new", "old", None]}))
    expected = inventory.sample(trials=30, seed=17)
    assert inventory.compile() is inventory

    def unexpected_compile(*args, **kwargs):
        pytest.fail("Recompiled an existing distribution")

    monkeypatch.setattr(sampler, "condition", unexpected_compile)
    assert torch.equal(inventory.compile().sample(trials=30, seed=17).codes, expected.codes)
    assert not torch.equal(inventory.sample(trials=30, seed=18).codes, expected.codes)


def test_inventory_independent_trials_preserve_order_and_observed_evidence():
    frame = pd.DataFrame(
        {
            "Vintage": [pd.NA, "new", None, None, None],
            "in.infiltration": ["high", None, None, "high", "low"],
        },
        index=pd.Index(["b", "a", "c", "e", "d"]),
    )
    inventory = model().condition(frame)
    batch = inventory.sample(trials=5000, seed=7)
    assert batch.trials == 5000
    assert batch.building_ids is not None and batch.building_ids.equals(frame.index)
    assert torch.equal(batch.codes, inventory.sample(trials=5000, seed=7).codes)
    result = batch.to_frame()
    expected = pd.MultiIndex.from_product([range(5000), frame.index], names=["trial", "building"])
    assert result.index.equals(expected)
    old = (batch.column("Vintage") == 3).reshape(5000, 5)
    assert not torch.equal(old[:, 0], old[:, 3])
    assert old.double().mean(0).tolist() == pytest.approx(
        [9 / 13, 0, 0.2, 9 / 13, 1 / 37], abs=0.025
    )
    assert (result["in.child"].xs("b", level="building").to_numpy() == "yes").all()
    assert (result["in.child"].xs("d", level="building").to_numpy() == "no").all()


def test_inventory_preserves_shared_conditions_and_identifies_failures():
    population = model().condition({"Child": "yes"})
    empty = pd.DataFrame(index=pd.Index([46, 388]))
    assert (population.condition(empty).sample(seed=0).column("Child") == 3).all()
    frame = pd.DataFrame({"Infiltration": [None, "low"]}, index=empty.index)
    with pytest.raises(ValueError, match=r"388.*zero probability"):
        population.condition(frame).sample()
    with pytest.raises(ConditioningSizeExceeded, match="388"):
        model().condition(frame, max_factor_entries=1).sample()
    with pytest.raises(ValueError, match="unique"):
        model().condition(pd.DataFrame(index=pd.Index([1, 1])))
    with pytest.raises(ValueError, match="duplicate"):
        model().condition(pd.DataFrame({"Vintage": ["old"], "in.vintage": ["old"]}))


def test_inventory_distinguishes_option_strings_from_missing_cells_and_codes():
    sampler = Sampler(
        [ProbabilityTable.independent("Count", {"None": 1, "3": 1})],
        vocabularies={"Count": ("3", "None")},
    )
    frame = pd.DataFrame({"Count": ["None", pd.NA, "3", float("nan")]})
    samples = sampler.condition(frame).sample(trials=100, seed=0)
    counts = samples.column("Count").reshape(100, 4)
    assert (counts[:, 0] == 3).all() and (counts[:, 2] == 2).all()
    assert counts[:, 1].unique().numel() == counts[:, 3].unique().numel() == 2
    for invalid in (3, "typo"):
        with pytest.raises(ValueError, match=r"Count.*home"):
            sampler.condition(pd.DataFrame({"Count": [invalid]}, index=pd.Index(["home"])))


def test_seed_sets_codes_and_explicit_impossible_evidence_budget():
    sampler = model()
    a = sampler.sample(100, generator=torch.Generator().manual_seed(5), batch_size=17)
    b = sampler.sample(100, generator=torch.Generator().manual_seed(5), batch_size=17)
    assert torch.equal(a.codes, b.codes)
    result = sampler.rejection_sample(
        20,
        {"Vintage": [2, "old"], "Child": "yes"},
        generator=torch.Generator().manual_seed(2),
        max_candidates=2000,
    )
    assert (result.samples.column("Child") == 3).all()
    with pytest.raises(SamplingBudgetExceeded) as error:
        sampler.rejection_sample(10, {"Vintage": "unused"}, max_candidates=120, batch_size=25)
    assert error.value.result.report.proposed == 120
    assert error.value.result.report.shortfall == 10
    assert error.value.result.samples.codes.shape == (0, 3)
    for evidence in ({"Vintage": 0}, {"Vintage": []}, {"Vintage": "bad"}, {"bad": "old"}):
        with pytest.raises(ValueError):
            sampler.rejection_sample(10, evidence)
    iterator = sampler.batches(2, batch_size=1)
    assert not next(iterator).codes.is_inference()
    assert not torch.is_inference_mode_enabled()


def test_multiple_parents_collider_evidence_updates_both():
    tables = [ProbabilityTable.independent(name, {"0": 1, "1": 1}) for name in ("A", "B")]
    pairs = list(itertools.product(("0", "1"), repeat=2))
    tables.append(
        ProbabilityTable(
            "C",
            ("no", "yes"),
            torch.tensor([[0.0, 1.0] if a == b else [1.0, 0.0] for a, b in pairs]),
            {"B": tuple(b for _, b in pairs), "A": tuple(a for a, _ in pairs)},
        )
    )
    sampler = Sampler(tables, vocabularies={"A": ("0", "1"), "B": ("0", "1"), "C": ("no", "yes")})
    result = sampler.rejection_sample(
        1000, {"C": "yes"}, max_candidates=10_000, generator=torch.Generator().manual_seed(8)
    )
    assert torch.equal(result.samples.column("A"), result.samples.column("B"))
    assert abs((result.samples.column("A") == 2).float().mean().item() - 0.5) < 0.06


def test_directory_override_replaces_dependencies_and_preserves_codes(tmp_path):
    options = tmp_path / "options_lookup.tsv"
    options.write_text("Parameter Name\tOption Name\nA\ty\nA\tx\nB\ty\nB\tx\n")
    directory = tmp_path / "housing_characteristics"
    directory.mkdir()
    (directory / "A.tsv").write_text("Option=x\tOption=y\n1\t0\n")
    (directory / "B.tsv").write_text("Dependency=A\tOption=y\tOption=x\nx\t0\t1\ny\t1\t0\n")
    baseline = Sampler.from_directory(directory, options=options).sample(20)
    assert (baseline.codes == 2).all()
    changed = Sampler.from_directory(
        directory, options=options, overrides=[ProbabilityTable.independent("B", {"y": 1})]
    )
    assert (changed.sample(20).column("B") == 3).all()
    assert changed.categories == baseline.categories


@pytest.mark.parametrize(
    "weights", [[[0.0, 0.0]], [[-1.0, 2.0]], [[float("nan"), 1.0]], [[float("inf"), 1.0]]]
)
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        Sampler(
            [ProbabilityTable("A", ("x", "y"), torch.tensor(weights))],
            vocabularies={"A": ("x", "y")},
        )


def test_missing_rows_cycles_duplicate_rows_and_noncanonical_labels():
    root = ProbabilityTable.independent("A", {"x": 1})
    vocabularies = {"A": ("x", "y"), "B": ("x", "y")}
    for table in (
        ProbabilityTable("B", ("x",), torch.ones(1, 1), {"B": ("x",)}),
        ProbabilityTable("B", ("x",), torch.ones(2, 1), {"A": ("x", "x")}),
        ProbabilityTable.independent("B", {"z": 1}),
    ):
        with pytest.raises(ValueError):
            Sampler([root, table], vocabularies=vocabularies)
    missing = Sampler(
        [root, ProbabilityTable("B", ("x",), torch.ones(1, 1), {"A": ("y",)})],
        vocabularies=vocabularies,
    )
    with pytest.raises(ValueError, match="absent dependency"):
        missing.sample(2)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_compiled_posterior_matches_bayes_and_draws_directly(device):
    sampler = model(device)
    posterior = sampler.condition({"Infiltration": "high"})
    assert posterior.conditioning is not None
    assert posterior.conditioning.evidence_probability == pytest.approx(0.26)
    samples = posterior.sample(20_000, generator=torch.Generator(device=device).manual_seed(4))
    assert (samples.column("Infiltration") == 3).all()
    assert (samples.column("Child") == 3).all()
    assert abs((samples.column("Vintage") == 3).double().mean().item() - 9 / 13) < 0.02
    assert posterior.categories == sampler.categories
    assert posterior.to("cpu").conditioning == posterior.conditioning
    repeated = posterior.condition({"Vintage": "old"})
    assert repeated.conditioning is not None
    assert repeated.conditioning.evidence_probability == pytest.approx(9 / 13)
    assert (repeated.sample(10).column("Vintage") == 3).all()
    with pytest.raises(ValueError, match="zero probability"):
        sampler.condition({"Vintage": "unused"})
    with pytest.raises(ValueError, match="zero probability"):
        sampler.condition({"Infiltration": "high", "Child": "no"})
    with pytest.raises(ConditioningSizeExceeded):
        sampler.condition({"Infiltration": "high"}, max_factor_entries=1)


def test_sparse_geography_and_joint_evidence_against_enumeration():
    tables = [
        ProbabilityTable.independent("Climate", {"cold": 0.6, "hot": 0.4}),
        ProbabilityTable(
            "Location",
            ("a", "b", "c"),
            torch.tensor([[0.1, 0.3, 0.6], [0.5, 0.4, 0.1]], dtype=torch.float64),
            {"Climate": ("cold", "hot")},
        ),
        ProbabilityTable(
            "State",
            ("MA", "NY"),
            torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            {"Location": ("a", "b", "c")},
        ),
        ProbabilityTable(
            "Type",
            ("house", "flat"),
            torch.tensor([[0.8, 0.2], [0.2, 0.8], [0.5, 0.5]], dtype=torch.float64),
            {"Location": ("a", "b", "c")},
        ),
    ]
    sampler = Sampler(tables, vocabularies={t.name: t.options for t in tables})
    # Enumerate the independent reference joint, outside the conditioning engine.
    expected = torch.zeros(2, 3, dtype=torch.float64)
    for climate, location in itertools.product(range(2), range(3)):
        expected[climate, location] = (
            tables[0].probabilities[0, climate]
            * tables[1].probabilities[climate, location]
            * tables[2].probabilities[location, 0]
            * tables[3].probabilities[location, 0]
        )
    posterior = sampler.condition({"State": "MA", "Type": "house"})
    assert posterior.conditioning is not None
    assert posterior.conditioning.evidence_probability == pytest.approx(expected.sum().item())
    drawn = posterior.sample(20_000, generator=torch.Generator().manual_seed(28))
    encoded = (drawn.column("Climate") - 2) * 3 + drawn.column("Location") - 2
    actual = torch.bincount(encoded, minlength=6).double().reshape(2, 3) / len(encoded)
    assert torch.allclose(actual, expected / expected.sum(), atol=0.012)
    assert (drawn.column("State") == 2).all()
    assert (drawn.column("Type") == 2).all()
    # Allowed sets and disconnected evidence must also retain joint mass.
    unrestricted = sampler.condition({"State": ["MA", "NY"]})
    assert unrestricted.conditioning is not None
    assert unrestricted.conditioning.evidence_probability == pytest.approx(1.0)


def test_known_county_prunes_income_factor_before_size_limit():
    places = ("a", "b", "c")
    tables = [
        ProbabilityTable.independent("Place", {"a": 1, "b": 2, "c": 3}),
        ProbabilityTable(
            "County",
            ("east", "west"),
            torch.tensor([[1, 0], [1, 0], [0, 1]]),
            {"Place": places},
        ),
        ProbabilityTable(
            "Income",
            ("low", "medium", "high"),
            torch.tensor([[1, 2, 1], [3, 1, 1], [1, 3, 1]]),
            {"Place": places},
        ),
    ]
    sampler = Sampler(tables, vocabularies={t.name: t.options for t in tables})
    # Six candidate income entries narrow to four within the requested county.
    result = sampler.condition({"County": "east", "Income": ["low", "high"]}, max_factor_entries=4)
    expected = 1 / 6 * 2 / 4 + 2 / 6 * 4 / 5
    assert result.conditioning is not None
    assert result.conditioning.evidence_probability == pytest.approx(expected)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_compiled_artifact_preserves_exact_draws_and_conditioning(tmp_path, device):
    original = model(device)
    for sampler in (original, original.condition({"Infiltration": "high"})):
        path = tmp_path / "compiled.pt"
        sampler.save(path)
        # Exercise memory mapping and independent storage; no source files exist.
        for mmap in (True, False):
            loaded = Sampler.load(path, device=device, mmap=mmap)
            assert loaded.categories == sampler.categories
            assert loaded.conditioning == sampler.conditioning
            assert loaded.resident_bytes == sampler.resident_bytes
            assert loaded.provenance == sampler.provenance
            a = sampler.sample(200, generator=torch.Generator(device=device).manual_seed(13))
            b = loaded.sample(200, generator=torch.Generator(device=device).manual_seed(13))
            assert torch.equal(a.codes, b.codes)
            after = loaded.condition({"Vintage": "old"})
            before = sampler.condition({"Vintage": "old"})
            a = before.sample(100, generator=torch.Generator(device=device).manual_seed(8))
            b = after.sample(100, generator=torch.Generator(device=device).manual_seed(8))
            assert torch.equal(a.codes, b.codes)
            # Release mapped buffers before replacing the file on Windows.
            del loaded, after, before


def test_artifact_retains_source_identity_and_overrides_without_source_files(tmp_path):
    import hashlib

    directory = tmp_path / "housing_characteristics"
    directory.mkdir()
    tsv = directory / "A.tsv"
    tsv.write_text("Option=x\tOption=y\n1\t0\n")
    options = tmp_path / "options_lookup.tsv"
    options.write_text("A\tx\nA\ty\n")
    sampler = Sampler.from_directory(
        directory, options=options, overrides=[ProbabilityTable.independent("A", {"y": 1})]
    )
    assert sampler.provenance is not None
    assert sampler.provenance.source_sha256["housing_characteristics/A.tsv"] == (
        hashlib.sha256(tsv.read_bytes()).hexdigest()
    )
    assert sampler.provenance.overrides == ("in.a",)
    path = tmp_path / "compiled.pt"
    sampler.save(path)
    tsv.unlink()
    options.unlink()
    loaded = Sampler.load(path)
    assert loaded.provenance == sampler.provenance
    assert loaded.to("cpu").provenance == sampler.provenance
    assert loaded.condition({"A": "y"}).provenance == sampler.provenance
    assert (loaded.sample(10).column("A") == 3).all()


@pytest.mark.parametrize(
    "damage",
    ["version", "missing_version", "vocabulary", "graph", "dtype", "offsets", "cdf", "options"],
)
def test_invalid_compiled_artifacts_fail_explicitly(tmp_path, damage):
    path = tmp_path / "compiled.pt"
    model().save(path)
    payload = torch.load(path, weights_only=True)
    if damage == "version":
        payload["spec"]["version"] = 999
    elif damage == "missing_version":
        del payload["spec"]["version"]
    elif damage == "vocabulary":
        payload["spec"]["categories"].pop()
    elif damage == "graph":
        payload["spec"]["tables"][0]["parents"] = ["in.child"]
    elif damage == "dtype":
        payload["tables"]["in.vintage"]["cdf"] = torch.ones(2, dtype=torch.float32)
    elif damage == "offsets":
        payload["tables"]["in.vintage"]["offsets"][0] = -1
    elif damage == "cdf":
        payload["tables"]["in.vintage"]["cdf"][0] = float("nan")
    elif damage == "options":
        payload["tables"]["in.vintage"]["options"][0] = 999
    torch.save(payload, path)
    with pytest.raises(ValueError):
        Sampler.load(path)
