"""Score a terminal predictor on the shared 24-hour paper panel."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from building_timeseries_modeling.features import ModelInputs, PredictionBatch, PredictionContext
from building_timeseries_modeling.ml.artifacts import load_predictor
from building_timeseries_modeling.ml.autoregressive import AutoregressivePredictor, predict_sequence
from building_timeseries_modeling.ml.prediction import Predictor, seven_targets
from building_timeseries_modeling.resstock.physical import MODEL_CHANNELS
from building_timeseries_modeling.resstock.sources import digest
from building_timeseries_modeling.training.panel import metric_record
from building_timeseries_modeling.training.records import write_json

NAMES = [target.name for target in seven_targets().outputs]


@lru_cache(maxsize=512)
def _verify(path: Path, size: int, mtime: int, ctime: int, expected: str) -> None:
    """A changed local file identity requires another complete content check."""
    if digest(path) != expected:
        raise ValueError(f"Panel checksum mismatch: {path}")


def verify(path: Path, expected: str) -> None:
    stat = path.stat()
    _verify(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, expected)


def moments(truth: np.ndarray, prediction: np.ndarray, valid: np.ndarray) -> np.ndarray:
    actual = np.where(valid, truth, 0).astype(np.float64)
    error = np.where(valid, prediction.astype(np.float64) - actual, 0)
    return np.stack((valid, actual, actual**2, abs(actual), error, abs(error), error**2), axis=-1)


def score(values: np.ndarray, scales: np.ndarray, counts: np.ndarray) -> dict:
    targets = {}
    for index, name in enumerate(NAMES):
        record = metric_record(values[index].tolist(), float(scales[index]))
        record["valid_queries"] = int(counts[index])
        targets[name] = record
    norm = [r["standardized_mse"] for r in targets.values() if r["available"]]
    return {
        "normalized_mse": float(np.mean(norm)) if len(norm) == len(NAMES) else None,
        "supported_target_normalized_mse": float(np.mean(norm)) if norm else None,
        "supported_targets": len(norm),
        "targets": targets,
    }


def breakdown(totals: np.ndarray, scales: np.ndarray, counts: np.ndarray) -> dict:
    return {
        "full_day": score(totals.sum(0), scales, counts.sum(0)),
        "first_five": score(totals[:5].sum(0), scales, counts[:5].sum(0)),
        "last_five": score(totals[-5:].sum(0), scales, counts[-5:].sum(0)),
        "by_hour": [score(t, scales, c) for t, c in zip(totals, counts, strict=True)],
    }


@torch.inference_mode()
def assess_model(
    model: Predictor,
    panel: Path,
    *,
    batch_size: int = 256,
    device: str = "cpu",
    save_directory: Path | None = None,
    reset: bool = False,
    max_windows: int | None = None,
    pilot: bool = False,
) -> dict:
    """Compare all eligible window-hours, preserving their per-target climate/case weights.

    For a GRU the optional second pass resets immediately before hour 20 and
    predicts hours 20-24 with exactly the original input history. A bounded
    development smoke run may have zero support for some outputs.
    """
    tick = perf_counter()
    manifest_path = panel / "panel.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete" or manifest["version"] != 1:
        raise ValueError("Incomplete or unsupported paper panel")
    if manifest["role"] not in ("development", "test") or batch_size < 1:
        raise ValueError("Invalid panel role or batch size")
    if max_windows is not None and (max_windows < 1 or manifest["role"] != "development"):
        raise ValueError("Only development smoke assessments may limit the number of windows")
    if pilot and (manifest["role"] != "development" or max_windows is not None):
        raise ValueError("The sizing pilot requires full development assessment")
    if (
        manifest["dynamic_names"] != list(MODEL_CHANNELS)
        or manifest["targets"] != model.outputs.spec.model_dump(mode="json")
        or manifest["endpoints_in_48h_window"] != list(range(99, 192, 4))
    ):
        raise ValueError("Different panel and predictor contracts")
    for name, expected in manifest["files"].items():
        verify(panel / name, expected)
    with np.load(panel / "weights.npz") as data:
        weights = data["composite"]
        unseen = data["unseen"]
    observations = pd.read_parquet(panel / "observations.parquet")
    np.testing.assert_array_equal(observations.observation_row, np.arange(len(observations)))
    bands = observations.period.astype(str) + "/" + observations.state_kind.astype(str)
    labels = sorted(bands.unique())
    strata = bands.map({label: i for i, label in enumerate(labels)}).to_numpy(dtype=np.int64)
    groups = np.zeros((len(labels), 7, 7), dtype=np.float64)
    group_counts = np.zeros((len(labels), 7), dtype=np.int64)
    scales = model.outputs.scale.detach().cpu().numpy()
    if len(scales) != 7 or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid fitting-only output scales")
    size = min(max_windows or manifest["windows"], manifest["windows"])
    if size < 1:
        raise ValueError("Empty panel")
    recurrent = isinstance(model, AutoregressivePredictor)
    restart = reset and recurrent
    total = np.zeros((24, 7, 7), dtype=np.float64)
    unseen_total = np.zeros_like(total)
    counts = np.zeros((24, 7), dtype=np.int64)
    unseen_counts = np.zeros_like(counts)
    restart_total = np.zeros((5, 7, 7), dtype=np.float64)
    seen_rows = np.zeros(len(observations), dtype=bool)
    was_training = model.training
    predictions = reset_predictions = None
    if save_directory is not None:
        save_directory.mkdir(parents=True, exist_ok=False)
        predictions = np.lib.format.open_memmap(
            save_directory / "predictions.npy.tmp", mode="w+", dtype=np.float32, shape=(size, 24, 7)
        )
        if restart:
            reset_predictions = np.lib.format.open_memmap(
                save_directory / "reset-last-five.npy.tmp",
                mode="w+",
                dtype=np.float32,
                shape=(size, 5, 7),
            )
    completed = 0
    model.eval()
    try:
        for block in manifest["blocks"]:
            if completed == size:
                break
            path = panel / block["name"]
            verify(path, block["sha256"])
            item = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if item["truth"].shape != (block["windows"], 24, 7):
                raise ValueError("Panel block dimensions differ from its manifest")
            length = min(block["windows"], size - completed)
            for start in range(0, length, batch_size):
                select = slice(start, min(start + batch_size, length))
                state = item["state_row"][select]
                row = item["observation_row"][state].numpy()
                seen_rows[row] = True
                batch = PredictionBatch(
                    ModelInputs(
                        item["static"][state].to(device),
                        item["categorical"][state].to(device),
                        item["dynamic"][select].to(device),
                    ),
                    PredictionContext(item["prescribed_w"][select].to(device)),
                )
                forecast = predict_sequence(model, batch, steps=24)
                if not bool(torch.isfinite(forecast).all()):
                    raise ValueError("Nonfinite window forecast")
                y = forecast.float().cpu().numpy()
                truth = item["truth"][select].numpy()
                valid = item["valid"][select].numpy()
                per_hour = moments(truth, y, valid)
                w = weights[row, None, :, None]
                u = unseen[row, None, :, None]
                weighted = per_hour * w
                total += weighted.sum(0)
                counts += valid.sum(0)
                unseen_total += (per_hour * u).sum(0)
                unseen_counts += (valid & (u[..., 0] > 0)).sum(0)
                # Published groups retain the same climate/case weighting, conditional on group.
                np.add.at(groups, strata[row], weighted.sum(1))
                np.add.at(group_counts, strata[row], valid.sum(1))
                dest = slice(completed + select.start, completed + select.stop)
                if predictions is not None:
                    predictions[dest] = y
                if restart:
                    fresh = predict_sequence(model, batch, steps=5)
                    if not bool(torch.isfinite(fresh).all()):
                        raise ValueError("Nonfinite paired restart forecast")
                    fresh_array = fresh.float().cpu().numpy()
                    restart_total += (moments(truth[:, -5:], fresh_array, valid[:, -5:]) * w).sum(0)
                    if reset_predictions is not None:
                        reset_predictions[dest] = fresh_array
                elif reset and completed == 0 and start == 0:
                    # FF outputs are independent and must agree under the same forcing histories.
                    check = predict_sequence(model, batch, steps=5)
                    torch.testing.assert_close(check, forecast[:, -5:], rtol=3e-5, atol=3e-4)
            completed += length
    finally:
        model.train(was_training)
    if completed != size:
        raise ValueError("Incomplete panel block inventory")
    composite = breakdown(total, scales, counts)
    if max_windows is None and composite["full_day"]["normalized_mse"] is None:
        raise ValueError("Complete evaluation must have valid support for all seven outputs")
    result = {
        "role": manifest["role"],
        "pilot": pilot,
        "bounded_smoke": max_windows is not None,
        "panel_sha256": digest(manifest_path),
        "split_sha256": manifest["split_sha256"],
        "windows": completed,
        "buildings": int(np.count_nonzero(seen_rows)),
        "anchors": completed * 24,
        "normalized_mse": composite["full_day"]["supported_target_normalized_mse"]
        if max_windows is not None
        else composite["full_day"]["normalized_mse"],
        "climate_case_composite": composite,
        "current_unseen_amy": score(unseen_total.sum(0), scales, unseen_counts.sum(0)),
        "period_state_kind": {
            label: score(groups[i], scales, group_counts[i]) for i, label in enumerate(labels)
        },
        "seconds": perf_counter() - tick,
    }
    if restart:
        cold = score(restart_total.sum(0), scales, counts[-5:].sum(0))
        warm = composite["last_five"]
        result["restart_last_five"] = {
            "hour_positions": list(range(20, 25)),
            "continuous": warm,
            "cold": cold,
            "normalized_mse_change": cold["normalized_mse"] - warm["normalized_mse"]
            if cold["normalized_mse"] is not None and warm["normalized_mse"] is not None
            else None,
        }
    if save_directory is not None:
        del predictions, reset_predictions
        files = ["predictions.npy"] + (["reset-last-five.npy"] if restart else [])
        for name in files:
            (save_directory / f"{name}.tmp").replace(save_directory / name)
        result["predictions"] = {
            "files": {name: digest(save_directory / name) for name in files},
            "window_keys": "rows in public panel windows.parquet, in order, with observation_row "
            "joined to observations.parquet; trailing axes are rollout hour and target",
            "windows_table_sha256": manifest["files"]["windows.parquet"],
            "targets": NAMES,
        }
        write_json(save_directory / "assessment.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Score the complete development panel")
    args = parser.parse_args()
    torch.set_num_threads(2)
    predictor, spec = load_predictor(args.predictor, device=args.device)
    metadata = json.loads((args.panel / "panel.json").read_text())
    if metadata["layout"] != spec.layout.model_dump(mode="json"):
        raise ValueError("Panel and predictor static feature layouts differ")
    summary = assess_model(
        predictor,
        args.panel,
        batch_size=args.batch_size,
        device=args.device,
        save_directory=args.output,
        reset=args.reset,
        max_windows=args.max_windows,
        pilot=args.pilot,
    )
    write_json(
        args.output / "completion.json",
        {
            "status": "complete",
            "predictor_sha256": digest(args.predictor),
            "assessment_sha256": digest(args.output / "assessment.json"),
            "role": summary["role"],
            "bounded_smoke": summary["bounded_smoke"],
            "pilot": summary["pilot"],
            "buildings": summary["buildings"],
            "windows": summary["windows"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if torch.device(args.device).type == "cuda"
            else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()
            if torch.device(args.device).type == "cuda"
            else None,
        },
    )
