"""Mixed sampling correctness: distributions, no fallback, and independent RNGs."""

import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from building_timeseries_modeling.training.selection import (
    SelectionPolicy,
    UpgradeFamily,
    draw_windows,
    example_quotas,
    plan_assignments,
    stable_seed,
)


def test_policy_and_50_rotation_distribution() -> None:
    policy = SelectionPolicy()
    leaves = policy.leaves()
    assert len(leaves) == 36
    assert sum(leaf.probability for leaf in leaves) == pytest.approx(1)
    assert sum(leaf.probability for leaf in leaves if leaf.source == "future") == 0.5
    expected = {leaf.leaf_id: leaf.probability for leaf in leaves}
    assert expected["current/upgrade=0"] == 0.25
    assert expected["current/upgrade=11"] == pytest.approx(1 / (24 * 9))
    pumas = [f"PUMA{i:04}" for i in range(2336)]
    counts = dict.fromkeys(expected, 0)
    quota_totals = dict.fromkeys(expected, 0)
    for residency in range(50):
        rows = plan_assignments(pumas, policy, seed=20261103, residency=residency).rows
        for key, count in rows.leaf_id.value_counts().items():
            counts[str(key)] += int(count)
        quotas = example_quotas(policy, 123457, seed=stable_seed(20261103, "test", residency))
        assert sum(quotas.values()) == 123457
        for leaf in leaves:
            assert abs(quotas[leaf.leaf_id] - 123457 * leaf.probability) < 1.000001
            quota_totals[leaf.leaf_id] += quotas[leaf.leaf_id]
    for leaf, p in expected.items():
        assert abs(counts[leaf] - 116800 * p) < 6 * math.sqrt(116800 * p * (1 - p))
        assert abs(quota_totals[leaf] - 50 * 123457 * p) < 50


def test_puma_choices_survive_reordering_subsets_and_family_order(tmp_path) -> None:
    policy = SelectionPolicy()
    pumas = [f"P{i}" for i in range(200)]
    first = plan_assignments(pumas, policy, seed=5, residency=9)
    reordered = SelectionPolicy(families=tuple(reversed(policy.families)))
    second = plan_assignments(reversed(pumas), reordered, seed=5, residency=9)
    pd.testing.assert_frame_equal(first.rows, second.rows)
    subset = plan_assignments(pumas[::2], policy, seed=5, residency=9)
    pd.testing.assert_frame_equal(
        first.rows.loc[first.rows.puma.isin(pumas[::2])].reset_index(drop=True), subset.rows
    )
    first.save(tmp_path / "assignments.parquet")
    table = pq.ParquetFile(tmp_path / "assignments.parquet").read()
    pd.testing.assert_frame_equal(table.to_pandas(), first.rows)
    assert SelectionPolicy.model_validate_json(table.schema.metadata[b"policy"]) == policy
    with pytest.raises(FileExistsError):
        first.save(tmp_path / "assignments.parquet")


def test_tensor_sampling_is_reproducible_without_global_rng_and_accounts_reuse() -> None:
    policy = SelectionPolicy()
    pools = {
        leaf.leaf_id: torch.arange(i * 8, (i + 1) * 8) for i, leaf in enumerate(policy.leaves())
    }
    torch.manual_seed(44)
    before = torch.random.get_rng_state().clone()
    first = draw_windows(pools, policy, count=10001, seed=5, residency=3, epoch=4)
    assert torch.equal(before, torch.random.get_rng_state())
    torch.rand(200)
    np.random.seed(200)
    draw_windows(pools, policy, count=130, seed=5, residency=3, epoch=4, stream="normalization")
    second = draw_windows(
        dict(reversed(list(pools.items()))), policy, count=10001, seed=5, residency=3, epoch=4
    )
    assert torch.equal(first.indices, second.indices)
    assert first.quotas == second.quotas
    assert len(first.indices) == 10001
    # Two windows per observation; small pools deliberately incur repeated draws.
    report = first.exposure(torch.arange(36 * 8) // 2)
    assert report.presentations.sum() == 10001
    assert (report.unique_observations <= 4).all()
    assert (report.repeated_window_draws > 0).all()
    for leaf, draw in first.by_leaf.items():
        assert torch.isin(draw, pools[leaf]).all()
        assert len(draw) == first.quotas[leaf]


def test_missing_leaf_never_redistributes_even_with_zero_rounded_quota() -> None:
    policy = SelectionPolicy()
    pools = {leaf.leaf_id: torch.tensor([i]) for i, leaf in enumerate(policy.leaves())}
    del pools["current/upgrade=11"]
    with pytest.raises(ValueError, match="current/upgrade=11"):
        draw_windows(pools, policy, count=1, seed=5, residency=0, epoch=0)
    # A reduced tree is an explicit fixture policy, not an availability fallback.
    baseline = SelectionPolicy(current_fraction=1, current_baseline_fraction=1)
    assert (
        draw_windows(
            {"current/upgrade=0": torch.tensor([3])},
            baseline,
            count=7,
            seed=5,
            residency=0,
            epoch=0,
        ).indices.tolist()
        == [3] * 7
    )


def test_invalid_probabilities_and_upgrade_membership_fail() -> None:
    for families in (
        (UpgradeFamily(name="bad", upgrades=(19,), probability=1),),
        (UpgradeFamily(name="bad", upgrades=(1, 1), probability=1),),
        (UpgradeFamily(name="bad", upgrades=(1,), probability=0.5),),
    ):
        with pytest.raises(ValueError):
            SelectionPolicy(families=families)
    with pytest.raises(ValueError):
        SelectionPolicy(current_fraction=float("nan"))
    with pytest.raises(ValueError):
        plan_assignments(["P", "P"], SelectionPolicy(), seed=0, residency=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_sampling_stays_on_device_and_preserves_global_rng() -> None:
    policy = SelectionPolicy()
    pools = {
        leaf.leaf_id: torch.arange(i * 4, i * 4 + 4, device="cuda")
        for i, leaf in enumerate(policy.leaves())
    }
    before = torch.cuda.get_rng_state().clone()
    first = draw_windows(pools, policy, count=4096, seed=8, residency=0, epoch=0)
    assert first.indices.device.type == "cuda"
    assert torch.equal(before, torch.cuda.get_rng_state())
    second = draw_windows(pools, policy, count=4096, seed=8, residency=0, epoch=0)
    assert torch.equal(first.indices, second.indices)
