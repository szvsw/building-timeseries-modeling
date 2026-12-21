"""Canonical epoch loop over structured batches; no source-file or PUMA logic."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor

from ..features import TrainingBatch
from ..ml.artifacts import PredictorSpec, load_predictor, save_predictor
from ..ml.prediction import Predictor
from .loss import ThermalLoss, training_mse
from .records import append_json, replace_file, status, write_json


class BatchPresentation(Protocol):
    panels: dict[str, Tensor]
    panel_weights: dict[str, float]

    def batches(self, epoch: int) -> Iterable[TrainingBatch]: ...
    def evaluation_batches(self, panel: str, batch_size: int) -> Iterable[TrainingBatch]: ...


class OptimizerConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["adam", "adamw"] = "adamw"
    learning_rate: float = Field(default=1e-3, gt=0)
    minimum_learning_rate: float = Field(default=1e-5, ge=0)
    weight_decay: float = Field(default=0.01, ge=0)
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = Field(default=1e-8, gt=0)
    gradient_clip_norm: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.minimum_learning_rate > self.learning_rate or any(
            not 0 <= b < 1 for b in self.betas
        ):
            raise ValueError("Invalid Adam/schedule parameters")
        return self


class TrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    epochs: int = Field(default=30, gt=0)
    schedule_epochs: int = Field(default=600, gt=0)
    checkpoint_every: int = Field(default=10, gt=0)
    validation_batch_size: int = Field(default=4096, gt=0)
    evaluate_every: int = Field(default=1, gt=0)
    optimizer: OptimizerConfig = OptimizerConfig()
    thermal_loss: ThermalLoss = "power"


@dataclass(frozen=True)
class FitResult:
    predictor: Predictor
    selected_epoch: int
    validation_score: float


@torch.inference_mode()
def evaluate(predictor: Predictor, batches: Iterable[TrainingBatch]) -> dict:
    predictor.eval()
    names = [o.name for o in predictor.outputs.spec.outputs]
    device = predictor.outputs.scale.device
    sums = torch.zeros((len(names), 6), dtype=torch.float64, device=device)
    for batch in batches:
        prediction = predictor(batch.features)
        if not bool(torch.isfinite(prediction).all()):
            raise ValueError("Nonfinite evaluation prediction")
        valid = batch.target_valid
        truth = torch.where(valid, batch.targets, 0).double()
        error = torch.where(valid, prediction - truth, 0).double()
        sums += torch.stack(
            (
                valid.sum(0),
                truth.sum(0),
                truth.square().sum(0),
                truth.abs().sum(0),
                error.abs().sum(0),
                error.square().sum(0),
            ),
            1,
        )
    metrics = {}
    losses = []
    scales = predictor.outputs.scale.cpu().tolist()
    for name, scale, (n, total, square, absolute, ae, se) in zip(
        names, scales, sums.cpu().tolist(), strict=True
    ):
        variance = max(0, square - total * total / max(n, 1))
        metrics[name] = {
            "n": int(n),
            "rmse": math.sqrt(se / n) if n else None,
            "mae": ae / n if n else None,
            "r2": 1 - se / variance if variance else None,
            "wape": ae / absolute if absolute else None,
        }
        if n:
            losses.append(se / n / scale**2)
    return {"normalized_mse": sum(losses) / len(losses) if losses else None, "targets": metrics}


def selection_score(results: dict[str, dict], weights: dict[str, float]) -> float:
    """Average strata within each weather role, then average weather roles equally."""
    roles: dict[str, list[tuple[float, float]]] = {}
    for panel, result in results.items():
        if not panel.startswith("validation_"):
            continue
        score = result["normalized_mse"]
        if score is None or not math.isfinite(score):
            raise ValueError(f"Empty or nonfinite selection panel: {panel}")
        weight = weights[panel]
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid selection weight: {panel}")
        roles.setdefault(panel.split("/")[0], []).append((score, weight))
    if not roles:
        raise ValueError("No nonempty validation panels for checkpoint selection")
    return sum(
        sum(s * w for s, w in values) / sum(w for _, w in values) for values in roles.values()
    ) / len(roles)


def fit(
    predictor: Predictor,
    spec: PredictorSpec,
    presentation: BatchPresentation,
    config: TrainingConfig,
    output: Path,
    *,
    assessment: Callable[[Predictor, int], dict] | None = None,
) -> FitResult:
    """Select on validation only; evaluate reserved tests once with the selected model.

    Checkpoints record epoch-boundary model/optimizer/RNG state. A continuation
    loader is intentionally not implemented; they do not promise mid-epoch resume.
    """
    if (output / "history.jsonl").exists():
        raise FileExistsError("Choose a fresh training output")
    if config.thermal_loss == "capacity_fraction" and predictor.capacity_sigmoid is None:
        raise ValueError("Fraction loss requires capacity-scaled sigmoid outputs")
    output.mkdir(parents=True, exist_ok=True)
    optimizer_config = config.optimizer
    device = predictor.outputs.scale.device
    optimizer_type = torch.optim.AdamW if optimizer_config.kind == "adamw" else torch.optim.Adam
    optimizer = optimizer_type(
        predictor.parameters(),
        lr=optimizer_config.learning_rate,
        betas=optimizer_config.betas,
        eps=optimizer_config.epsilon,
        weight_decay=optimizer_config.weight_decay,
        fused=device.type == "cuda",
    )
    best, selected = float("inf"), 0
    optimizer_steps = presentations = 0
    started = perf_counter()
    try:
        for epoch in range(1, config.epochs + 1):
            status(output, "training", epoch=epoch)
            tick = perf_counter()
            lr = (
                optimizer_config.minimum_learning_rate
                + (optimizer_config.learning_rate - optimizer_config.minimum_learning_rate)
                * (
                    1
                    + math.cos(
                        math.pi
                        * min(epoch - 1, config.schedule_epochs - 1)
                        / max(1, config.schedule_epochs - 1)
                    )
                )
                / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            predictor.train()
            total = torch.zeros((), device=device)
            count = 0
            for batch in presentation.batches(epoch):
                optimizer.zero_grad(set_to_none=True)
                prediction = predictor(batch.features)
                loss = training_mse(predictor, prediction, batch, config.thermal_loss)
                loss.backward()
                if optimizer_config.gradient_clip_norm:
                    torch.nn.utils.clip_grad_norm_(
                        predictor.parameters(), optimizer_config.gradient_clip_norm
                    )
                optimizer.step()
                optimizer_steps += 1
                total += loss.detach() * len(batch.targets)
                count += len(batch.targets)
            if not count or not math.isfinite(float(total)):
                raise ValueError("Empty training epoch or nonfinite loss")
            presentations += count
            record = {
                "epoch": epoch,
                "lr": lr,
                "train_normalized_mse": float(total / count),
                "thermal_loss": config.thermal_loss,
                "presentations": count,
                "cumulative_presentations": presentations,
                "cumulative_optimizer_steps": optimizer_steps,
                "train_and_loading_seconds": perf_counter() - tick,
            }
            score = None
            evaluation_start = perf_counter()
            if epoch == 1 or epoch == config.epochs or epoch % config.evaluate_every == 0:
                if assessment is not None:
                    result = assessment(predictor, config.validation_batch_size)
                    record["validation"] = result
                    score = result["normalized_mse"]
                else:
                    validation_results = {}
                    for panel in presentation.panels:
                        if not panel.startswith("validation_"):
                            continue
                        result = evaluate(
                            predictor,
                            presentation.evaluation_batches(panel, config.validation_batch_size),
                        )
                        record[panel] = result
                        validation_results[panel] = result
                    score = selection_score(validation_results, presentation.panel_weights)
                    record["validation_role_scores"] = {
                        role: selection_score(
                            {
                                key: value
                                for key, value in validation_results.items()
                                if key.split("/")[0] == role
                            },
                            presentation.panel_weights,
                        )
                        for role in sorted({key.split("/")[0] for key in validation_results})
                    }
                if score is None or not math.isfinite(score):
                    raise ValueError("Unavailable or nonfinite validation selection score")
            record["evaluation_seconds"] = perf_counter() - evaluation_start
            record["selection_score"] = score
            record["epoch_seconds"] = perf_counter() - tick
            append_json(output / "history.jsonl", record)
            print(
                f"Epoch {epoch}: train={record['train_normalized_mse']:.6f} validation={score}",
                flush=True,
            )
            if score is not None and score < best:
                best, selected = score, epoch
                save_predictor(output / "best-predictor.tmp", predictor, spec)
                replace_file(output / "best-predictor.tmp", output / "best-predictor.pt")
                write_json(output / "selection.json", {"epoch": selected, "validation_score": best})
            if epoch % config.checkpoint_every == 0 or epoch == config.epochs:
                save_predictor(output / "predictor.tmp", predictor, spec)
                replace_file(output / "predictor.tmp", output / "predictor.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "cumulative_optimizer_steps": optimizer_steps,
                        "cumulative_presentations": presentations,
                        "predictor_spec": spec.model_dump(mode="json"),
                        "predictor": predictor.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "training_config": config.model_dump(mode="json"),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    },
                    output / "checkpoint.tmp",
                )
                replace_file(output / "checkpoint.tmp", output / f"checkpoint-{epoch:04d}.pt")
            status(output, "running", completed_epoch=epoch, selected_epoch=selected)
        chosen, _ = load_predictor(output / "best-predictor.pt", device=str(device))
        tests = {
            panel: evaluate(
                chosen, presentation.evaluation_batches(panel, config.validation_batch_size)
            )
            for panel in presentation.panels
            if panel.startswith("test_")
        }
        if tests:
            write_json(
                output / "test-assessment.json", {"selected_epoch": selected, "panels": tests}
            )
        status(
            output,
            "complete",
            completed_epoch=config.epochs,
            selected_epoch=selected,
            seconds=perf_counter() - started,
        )
        return FitResult(chosen, selected, best)
    except BaseException as error:
        status(output, "failed", error_type=type(error).__name__, error=str(error))
        raise
