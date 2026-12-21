"""Independent fixed evaluation panels, frozen target support and weighted moments."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ..ml.prediction import Predictor, TargetSpec
from ..resstock.sources import FileBindings, ResStockSources, digest
from .bank import ResidentBank


def metric_record(values: list[float], scale: float) -> dict:
    """Ratios use combined moments; RMSE is the root of combined MSE."""
    mass, truth, square, absolute, bias, ae, se = values
    if mass <= 0:
        return {"available": False, "reason": "no_valid_support"}
    variance = max(0.0, square / mass - (truth / mass) ** 2)
    if variance <= 1e-12 * max(1.0, square / mass):
        variance = 0.0
    return {
        "available": True,
        "weight": mass,
        "mse": se / mass,
        "rmse": math.sqrt(max(0, se / mass)),
        "mae": ae / mass,
        "bias": bias / mass,
        "standardized_mse": se / mass / scale**2,
        "wape": ae / absolute if absolute else None,
        "r2": 1 - se / mass / variance if variance else None,
        "wape_unavailable_reason": None if absolute else "zero_weighted_absolute_truth",
        "r2_unavailable_reason": None if variance else "zero_weighted_truth_variance",
        "moments": {
            "mass": mass,
            "truth": truth,
            "truth_square": square,
            "absolute_truth": absolute,
            "error": bias,
            "absolute_error": ae,
            "squared_error": se,
        },
    }


@dataclass(frozen=True)
class PanelWeights:
    composite: np.ndarray
    unseen: np.ndarray
    building: np.ndarray
    support: dict


def panel_weights(
    observations: pd.DataFrame, anchors: pd.DataFrame, targets: TargetSpec
) -> PanelWeights:
    """Freeze requested mass and conditional-support normalization before fitting."""
    rows = anchors.merge(
        observations[
            [
                "observation_row",
                "building_id",
                "climate_zone",
                "source",
                "period",
                "state_kind",
                "construction_amy_id",
                "held_amy",
            ]
        ],
        on="observation_row",
        how="left",
        validate="many_to_one",
    )
    climates = sorted(observations.climate_zone.unique())
    rows["cell"] = rows.climate_zone + "/" + rows.source + "/" + rows.period + "/" + rows.state_kind
    requested = {}
    for climate in climates:
        for source, period, kind, probability in (
            ("current", "current", "baseline", 0.25),
            ("current", "current", "upgraded", 0.25),
            ("future", "mid", "baseline", 0.125),
            ("future", "mid", "upgraded", 0.125),
            ("future", "late", "baseline", 0.125),
            ("future", "late", "upgraded", 0.125),
        ):
            requested[f"{climate}/{source}/{period}/{kind}"] = probability / len(climates)
    held = observations.loc[observations.held_amy & observations.source.eq("current")]
    amy_requested = {}
    for climate, group in held.groupby("climate_zone", sort=True):
        amys = sorted(group.construction_amy_id.unique())
        for amy in amys:
            amy_requested[f"{climate}/{amy}"] = 1 / held.climate_zone.nunique() / len(amys)
    rows["amy_cell"] = rows.climate_zone + "/" + rows.construction_amy_id
    shape = (len(rows), len(targets.outputs))
    composite, unseen, building = (np.zeros(shape, dtype=np.float64) for _ in range(3))
    support = {}
    for column, target in enumerate(targets.outputs):
        valid = rows[f"valid_{target.name}"].to_numpy(dtype=bool)
        selected = rows.loc[valid]
        counts = selected.groupby("observation_row").size()
        per_anchor = 1 / selected.observation_row.map(counts).to_numpy(dtype=float)
        building[valid, column] = per_anchor
        cell_counts = selected.groupby("cell").building_id.nunique()
        mass = sum(value for key, value in requested.items() if cell_counts.get(key, 0))
        if mass:
            composite[valid, column] = (
                selected.cell.map(requested).to_numpy()
                * per_anchor
                / selected.cell.map(cell_counts).to_numpy()
                / mass
            )
        records = [
            {
                "cell": key,
                "requested_weight": value,
                "valid_buildings": int(cell_counts.get(key, 0)),
                "effective_weight": value / mass if mass and cell_counts.get(key, 0) else 0,
            }
            for key, value in requested.items()
        ]
        use = valid & rows.source.eq("current").to_numpy() & rows.held_amy.to_numpy(dtype=bool)
        subset = rows.loc[use]
        amy_counts = subset.groupby("amy_cell").building_id.nunique()
        amy_mass = sum(value for key, value in amy_requested.items() if amy_counts.get(key, 0))
        if amy_mass:
            unseen[use, column] = (
                subset.amy_cell.map(amy_requested).to_numpy()
                * building[use, column]
                / subset.amy_cell.map(amy_counts).to_numpy()
                / amy_mass
            )
        support[target.name] = {
            "valid_anchors": int(valid.sum()),
            "valid_buildings": int(selected.building_id.nunique()),
            "supported_requested_mass": mass,
            "cells": records,
            "unseen_supported_requested_mass": amy_mass,
            "unseen_amys": [
                {
                    "cell": key,
                    "requested_weight": value,
                    "valid_buildings": int(amy_counts.get(key, 0)),
                    "effective_weight": value / amy_mass
                    if amy_mass and amy_counts.get(key, 0)
                    else 0,
                }
                for key, value in amy_requested.items()
            ],
        }
    return PanelWeights(
        composite,
        unseen,
        building,
        {
            "policy": (
                "Condition on declared supported cells; freeze before fitting; "
                "report excluded requested mass"
            ),
            "targets": support,
        },
    )


@dataclass
class EvaluationPanel:
    bank: ResidentBank
    anchors: pd.DataFrame
    weights: PanelWeights
    endpoints: Tensor
    window_rows: Tensor
    preserve_window_queries: bool = False

    def tensor_signature(self) -> str:
        """Chunked full-buffer digest for rotation/reconstruction verification."""
        state = self.bank.features.states
        feature = state.features
        tensors = [
            self.bank.raw,
            self.bank.features.weather_values,
            self.bank.features.available,
            self.bank.features.anchors,
            self.bank.observation_rows,
            self.bank.window_ids,
            self.bank.features.control_weather_rows,
            self.bank.features.control_daily_temperature_c,
            state.numeric,
            state.categories,
            state.zero_occupants,
            feature._values,
            feature._monthly_temperature_c,
            feature._model_weights,
            self.endpoints,
            self.window_rows,
            *(feature._derived[key] for key in sorted(feature._derived)),
        ]
        if feature._activity_inverse_hours is not None:
            tensors.append(feature._activity_inverse_hours)
        signature = hashlib.sha256()
        for tensor in tensors:
            signature.update(str((tensor.shape, tensor.dtype)).encode())
            for chunk in tensor.split(8192):
                signature.update(chunk.detach().cpu().contiguous().numpy().tobytes())
        for weights in (self.weights.composite, self.weights.unseen, self.weights.building):
            signature.update(weights.tobytes())
        return signature.hexdigest()

    @classmethod
    def build(
        cls,
        sources: ResStockSources,
        observations: pd.DataFrame,
        targets: TargetSpec,
        *,
        device: str,
        steps: int = 33,
        history_steps: int = 17,
        stride: int = 4,
        seed: int = 20261103,
        first_endpoint: int | None = None,
        preserve_window_queries: bool = False,
    ) -> EvaluationPanel:
        """Build fixed queries, optionally keeping complete grids in every window.

        The default scores each observation/timestep once. Autoregressive panels
        preserve each window/endpoint query, including repeated physical times
        with distinct contexts and hours whose target masks are all false.
        """
        if not isinstance(preserve_window_queries, bool):
            raise ValueError("preserve_window_queries must be a boolean")
        first = history_steps - 1 if first_endpoint is None else first_endpoint
        if not history_steps - 1 <= first < steps:
            raise ValueError("First evaluation endpoint must contain a full history")
        bank = ResidentBank.load(
            sources,
            observations,
            targets,
            steps=steps,
            history_steps=history_steps,
            seed=seed,
            fixed=True,
            device=device,
        )
        ends = np.arange(first, steps, stride)
        windows = np.repeat(np.arange(bank.count), len(ends))
        endpoints = np.tile(ends, bank.count)
        observation_rows = bank.observation_rows.cpu().numpy()[windows]
        q = bank.features.anchors.cpu().numpy()[windows] - (steps - 1) + endpoints
        anchors = pd.DataFrame(
            {
                "observation_row": observation_rows.astype(np.int64),
                "window_row": windows,
                "window_id": bank.window_ids.cpu().numpy()[windows].astype(np.int64),
                "crop_start": bank.features.anchors.cpu().numpy()[windows] - steps + 1,
                "endpoint": endpoints,
                "timestep": q,
            }
        )
        if not preserve_window_queries:
            anchors = anchors.drop_duplicates(["observation_row", "timestep"]).reset_index(
                drop=True
            )
        windows_gpu = torch.tensor(anchors.window_row.to_numpy(), device=device)
        ends_gpu = torch.tensor(anchors.endpoint.to_numpy(), device=device)
        valid = []
        for start in range(0, len(anchors), 65536):
            selected, ends_chunk = (
                windows_gpu[start : start + 65536],
                ends_gpu[start : start + 65536],
            )
            offsets = ends_chunk[:, None] - torch.arange(
                targets.mean_steps - 1, -1, -1, device=device
            )
            _, mask = targets.aggregate(bank.raw[selected[:, None], offsets, 12:])
            valid.append(mask.cpu().numpy())
        mask = np.concatenate(valid)
        for index, target in enumerate(targets.outputs):
            anchors[f"valid_{target.name}"] = mask[:, index]
        weights = panel_weights(observations, anchors, targets)
        return cls(bank, anchors, weights, ends_gpu, windows_gpu, preserve_window_queries)

    def save(
        self,
        root: Path,
        sources: ResStockSources,
        *,
        seed: int = 20261103,
        stride: int = 4,
        split_hash: str,
    ) -> None:
        root.mkdir(parents=True, exist_ok=False)
        self.bank.observations.to_parquet(root / "evaluation-observations.parquet", index=False)
        self.anchors.to_parquet(root / "evaluation-anchors.parquet", index=False)
        (root / "support.json").write_text(json.dumps(self.weights.support, indent=2) + "\n")
        report = {
            "status": "complete",
            "contract": "mixed-evaluation-panel-v1",
            "feature_contract": "resstock_physical_v2",
            "steps": self.bank.raw.shape[1],
            "history_steps": self.bank.history_steps,
            "stride": stride,
            "first_endpoint": int(self.anchors.endpoint.min()),
            "preserve_window_queries": self.preserve_window_queries,
            "seed": seed,
            "targets": self.bank.targets.model_dump(mode="json"),
            "layout": sources.layout.model_dump(mode="json"),
            "source_bindings": sources.bindings.hashes,
            "split_sha256": split_hash,
            "files": {
                name: digest(root / name)
                for name in (
                    "evaluation-observations.parquet",
                    "evaluation-anchors.parquet",
                    "support.json",
                )
            },
            "preparation": self.bank.report,
            "scored_anchors": len(self.anchors),
            "weather_claim": (
                "Current held construction AMYs; future held-location results only; "
                "full numerical weather equivalence not assessed"
            ),
        }
        (root / "panel.json").write_text(json.dumps(report, indent=2) + "\n")

    @classmethod
    def open(cls, root: Path, sources: ResStockSources, *, device: str) -> EvaluationPanel:
        report = json.loads((root / "panel.json").read_text())
        preserve_window_queries = report.get("preserve_window_queries", False)
        if not isinstance(preserve_window_queries, bool):
            raise ValueError("Panel preserve_window_queries contract must be a boolean")
        if report["feature_contract"] != "resstock_physical_v2" or report[
            "layout"
        ] != sources.layout.model_dump(mode="json"):
            raise ValueError("Panel feature/layout contract mismatch")
        files = FileBindings()
        for name, expected in report["files"].items():
            files.verify(root / name, expected)
        for path, expected in report["source_bindings"].items():
            if path in sources.bindings.hashes and sources.bindings.hashes[path] != expected:
                raise ValueError(f"Panel/source binding mismatch: {path}")
            sources.bindings.hashes[path] = expected
        observations = pd.read_parquet(root / "evaluation-observations.parquet")
        panel = cls.build(
            sources,
            observations,
            TargetSpec.model_validate(report["targets"]),
            device=device,
            steps=report["steps"],
            history_steps=report["history_steps"],
            stride=report["stride"],
            seed=report["seed"],
            first_endpoint=report.get("first_endpoint"),
            preserve_window_queries=preserve_window_queries,
        )
        pd.testing.assert_frame_equal(
            panel.anchors, pd.read_parquet(root / "evaluation-anchors.parquet")
        )
        if panel.weights.support != json.loads((root / "support.json").read_text()):
            raise ValueError("Reloaded target support differs from frozen panel")
        return panel

    @torch.inference_mode()
    def assess(self, predictor: Predictor, batch_size: int) -> dict:
        predictor.eval()
        bank = self.bank
        width = len(bank.targets.outputs)
        composite, unseen, building = (
            torch.tensor(value, device=bank.device)
            for value in (self.weights.composite, self.weights.unseen, self.weights.building)
        )
        sums = torch.zeros((3, width, 7), dtype=torch.float64, device=bank.device)
        # Group mappings are per observation, not repeated per anchor in storage.
        group_values, group_keys = [], []
        for dimension in (
            "source",
            "period",
            "state_kind",
            "family",
            "upgrade",
            "climate_zone",
            "construction_amy_id",
        ):
            labels = pd.Series(bank.observations[dimension].astype(str))
            if dimension == "construction_amy_id":
                labels = bank.observations.source + ":" + labels
            keys = sorted(labels.unique())
            mapping = {key: len(group_keys) + i for i, key in enumerate(keys)}
            group_values.append(torch.tensor(labels.map(mapping).to_numpy(), device=bank.device))
            group_keys.extend(f"{dimension}={key}" for key in keys)
        groups = torch.zeros((len(group_keys), width, 7), dtype=torch.float64, device=bank.device)
        group_counts = torch.zeros((len(group_keys), width), dtype=torch.int64, device=bank.device)
        for start in range(0, len(self.anchors), batch_size):
            stop = start + batch_size
            batch = bank.batch(self.window_rows[start:stop], self.endpoints[start:stop])
            prediction = predictor(batch.features)
            if not torch.isfinite(prediction).all():
                raise ValueError("Nonfinite panel prediction")
            truth = torch.where(batch.target_valid, batch.targets, 0).double()
            error = torch.where(batch.target_valid, prediction.double() - truth, 0)
            moments = torch.stack(
                (
                    batch.target_valid.double(),
                    truth,
                    truth.square(),
                    truth.abs(),
                    error,
                    error.abs(),
                    error.square(),
                ),
                -1,
            )
            sums[0] += moments.sum(0)
            sums[1] += (moments * composite[start:stop, :, None]).sum(0)
            sums[2] += (moments * unseen[start:stop, :, None]).sum(0)
            weighted = moments * building[start:stop, :, None]
            for mapping in group_values:
                groups.index_add_(0, mapping[batch.indices.observation_rows], weighted)
                group_counts.index_add_(
                    0, mapping[batch.indices.observation_rows], batch.target_valid.long()
                )
        scales = predictor.outputs.scale.cpu().tolist()
        names = [target.name for target in bank.targets.outputs]
        results = {
            label: {
                name: metric_record(value, scale)
                for name, value, scale in zip(names, table, scales, strict=True)
            }
            for label, table in zip(
                ("unweighted", "climate_case_composite", "current_unseen_amy_composite"),
                sums.cpu().tolist(),
                strict=True,
            )
        }
        results["subgroups_equal_building"] = {
            key: {
                name: metric_record(value, scale)
                for name, value, scale in zip(names, table, scales, strict=True)
            }
            for key, table in zip(group_keys, groups.cpu().tolist(), strict=True)
        }
        for key, counts in zip(group_keys, group_counts.cpu().tolist(), strict=True):
            for name, count in zip(names, counts, strict=True):
                record = results["subgroups_equal_building"][key][name]
                record["valid_anchors"] = count
                record["valid_buildings"] = round(record.get("weight", 0))
        losses = [
            value["standardized_mse"]
            for value in results["climate_case_composite"].values()
            if value["available"]
        ]
        if len(losses) != width:
            raise ValueError("Panel composite lacks a supported target")
        return {
            "normalized_mse": sum(losses) / len(losses),
            "metrics": results,
            "support": self.weights.support,
            "buildings": len(bank.observations),
            "windows": bank.count,
            "anchors": len(self.anchors),
        }
