"""The input selection for a scheduled fit must match the actual run."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from building_timeseries_modeling import cli
from building_timeseries_modeling.training import recipe
from building_timeseries_modeling.training.schedule import TrainingSchedule


def test_short_names_and_model_ids_select_the_same_architectures(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["btm", "train", "list"])
    cli.main()
    rows = [line.split()[:2] for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == len({short for _, short in rows}) == 24
    assert ["h24-ff-encoders-heads", "FF-EH-24-L"] in rows
    assert ["h08-gru-backbone-quarter", "GRU-JH-08-S"] in rows

    fit = Mock(return_value={})
    monkeypatch.setattr(recipe, "train", fit)
    for name, short in rows:
        for label in (name, short):
            args = ["btm", "train", "fit", "--model", label, "--dry-run", "--data-root", "."]
            monkeypatch.setattr(sys, "argv", args)
            cli.main()
            cell = fit.call_args.args[0]
            assert (cell.name, cell.short_name) == (name, short)


def test_config_drives_inspection_fetch_and_fit(tmp_path: Path, monkeypatch):
    config = tmp_path / "pilot.toml"
    config.write_text("epochs = 300\nrefresh_every_epochs = 10\nstop_after = 21\n")
    release = Mock(sha256="a" * 64)
    selection = release.training.return_value
    selection.files = ["pilot"]
    selection.size = 1
    selection.fetch.return_value = tmp_path / "inputs"
    monkeypatch.setattr(cli, "open_release", Mock(return_value=release))
    fit = Mock(return_value={})
    monkeypatch.setattr(recipe, "train", fit)

    expected = TrainingSchedule(epochs=300, refresh_every_epochs=10, stop_after=21)
    for action in ("inspect", "fetch"):
        monkeypatch.setattr(
            sys, "argv", ["btm", "data", action, "release", "--config", str(config)]
        )
        cli.main()
        release.training.assert_called_with(schedule=expected, smoke=False)
        assert selection.fetch.call_count == int(action == "fetch")

    args = [
        "btm",
        "train",
        "fit",
        "--model",
        "h24-ff-encoders-heads",
        "--config",
        str(config),
        "--output",
        str(tmp_path / "run"),
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--release", "release"])
    cli.main()
    planned = release.training.call_args.kwargs["schedule"]
    assert planned == expected and planned is fit.call_args.kwargs["schedule"]
    assert fit.call_args.kwargs["data_root"] == selection.fetch.return_value
    assert fit.call_args.kwargs["manifest_sha256"] == release.sha256

    monkeypatch.setattr(sys, "argv", [*args, "--data-root", str(tmp_path)])
    cli.main()
    assert fit.call_args.kwargs["schedule"] == expected
    assert fit.call_args.kwargs["data_root"] == tmp_path
    assert fit.call_args.kwargs["manifest_sha256"] is None
    release.select.assert_not_called()


def test_invalid_schedule_prevents_download(tmp_path: Path, monkeypatch):
    config = tmp_path / "typo.toml"
    config.write_text("epochss = 600\n")
    acquire = Mock()
    monkeypatch.setattr(cli, "open_release", acquire)
    args = ["btm", "data", "fetch", "release", "--config", str(config)]
    for extra in ([], ["--all"], ["--training"]):
        monkeypatch.setattr(sys, "argv", args + extra)
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code != 0
    acquire.assert_not_called()
