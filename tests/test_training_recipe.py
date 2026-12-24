"""Guards against unintended fitting populations and device-dependent sampling."""

import json
from pathlib import Path

import pytest
import torch

from building_timeseries_modeling.resstock.sources import digest
from building_timeseries_modeling.training.recipe import MATRICES, TrainingSchedule, train
from building_timeseries_modeling.training.selection import SelectionPolicy, draw_windows


def test_schedule_counts_rotations_without_shortening_learning_rate_schedule(tmp_path: Path):
    config = tmp_path / "pilot.toml"
    config.write_text("refresh_every_epochs = 10\nstop_after = 21\n")
    pilot = TrainingSchedule.load(config)
    assert (pilot.epochs, pilot.run_epochs, pilot.rotations) == (300, 21, 3)
    assert TrainingSchedule(stop_after=50).rotations == 2
    assert TrainingSchedule(stop_after=51).rotations == 3
    assert TrainingSchedule().rotations == 12
    assert TrainingSchedule(epochs=600).rotations == 24
    with pytest.raises(ValueError, match="default schedule"):
        train(MATRICES["full"][9], tmp_path, smoke=True, schedule=pilot)


def test_invalid_schedule_fails_before_acquisition(tmp_path: Path):
    config = tmp_path / "invalid.toml"
    for content in (
        "stop_after = 301",
        "refresh_every_epochs = 0",
        "epochs = true",
        "seed = -1",
        "stop_aftr = 21",
    ):
        config.write_text(content)
        with pytest.raises(ValueError):
            TrainingSchedule.load(config)


def test_training_checks_normalization_and_development_lineage_before_loading(tmp_path: Path):
    cell = MATRICES["full"][9]
    controls = tmp_path / "controls"
    (controls / "split").mkdir(parents=True)
    transforms = controls / "transforms.pt"
    torch.save({}, transforms)
    with pytest.raises(ValueError, match="split-bound"):
        train(cell, tmp_path, dry_run=True)

    split = controls / "split/split.json"
    split.write_text(json.dumps({"contract": "mixed-building-split-v1", "status": "complete"}))
    torch.save({"split_sha256": "0" * 64}, transforms)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="different split hashes"):
        train(cell, tmp_path, output, device="cpu", smoke=True)
    assert json.loads((output / "status.json").read_text())["state"] == "failed"
    with pytest.raises(FileExistsError):
        train(cell, tmp_path, output, device="cpu", smoke=True)

    torch.save({"split_sha256": digest(split)}, transforms)
    with pytest.raises(ValueError, match="station-disjoint"):
        train(cell, tmp_path, tmp_path / "legacy", device="cpu")

    split.write_text(json.dumps({"contract": "mixed-building-split-v2", "status": "complete"}))
    torch.save({"split_sha256": digest(split)}, transforms)
    panel = tmp_path / "panels/split/split.json"
    panel.parent.mkdir(parents=True)
    panel.write_text(json.dumps({"provenance": {"parent_split_sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="different parent splits"):
        train(cell, tmp_path, tmp_path / "other", device="cpu")


def test_recipe_window_draw_tracks_cpu_reference_and_preserves_pool_device():
    policy = SelectionPolicy()
    pools = {leaf.leaf_id: torch.arange(i, i + 17) for i, leaf in enumerate(policy.leaves())}
    expected = draw_windows(pools, policy, count=1011, seed=7, residency=2, epoch=56)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    draw = draw_windows(
        {name: pool.to(device) for name, pool in pools.items()},
        policy,
        count=1011,
        seed=7,
        residency=2,
        epoch=56,
        cpu_sampling=True,
    )
    assert draw.indices.device.type == device
    assert torch.equal(draw.indices.cpu(), expected.indices)
    assert draw.quotas == expected.quotas
