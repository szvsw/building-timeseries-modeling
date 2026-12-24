"""Free-running sequence presentation, fitting, and frozen-panel assessment.

Stored windows remain independent. Labels are gathered alongside features and
never supplied to the predictor; the first cold prediction participates in loss.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from ..features import (
    ExampleIndices,
    ModelInputs,
    PredictionBatch,
    PredictionContext,
    TrainingBatch,
)
from ..ml.artifacts import PredictorSpec, load_predictor, save_predictor
from ..ml.autoregressive import AutoregressivePredictor, predict_sequence
from ..ml.prediction import Predictor, standardized_mse
from .bank import ResidentBank
from .loop import FitResult, TrainingConfig
from .mixed import MixedPresentation
from .panel import EvaluationPanel, PanelWeights, metric_record, panel_weights
from .records import append_json, replace_file, status, write_json
from .selection import draw_windows, stable_seed


class SequenceConfig(BaseModel):
    """Hourly outputs per independent sequence; input history belongs to the bank."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    steps: int = Field(default=24, gt=0)
    stride: Literal[4] = 4


@dataclass(frozen=True)
class SequenceTrainingBatch:
    """Physical targets/masks [B,L,O], separate from exogenous prediction inputs.

    Inputs contain H + stride*(L-1) quarter-hours, with static features once per
    sequence. Indices hold observation_rows [B] and source timesteps [B,L].
    Missing labels stay NaN with a false mask; they never replace model feedback.
    """

    features: PredictionBatch
    targets: Tensor
    target_valid: Tensor
    indices: ExampleIndices


def sequence_batch(
    bank: ResidentBank, windows: Tensor, first_endpoints: Tensor, config: SequenceConfig
) -> SequenceTrainingBatch:
    """Gather independent sequences on the bank device, without crossing windows.

    Callers validate bounds when constructing their sampler or fixed panel; this
    vectorized batch path avoids synchronizing GPU indices on every update.
    """
    if bank.targets.mean_steps != config.stride:
        raise ValueError("Sequence targets must be nonoverlapping hourly means")
    span = bank.history_steps + config.stride * (config.steps - 1)
    endpoints = (
        first_endpoints[:, None] + torch.arange(config.steps, device=bank.device) * config.stride
    )
    features = bank.features.batch(windows, endpoints[:, -1], history_steps=span)
    positions = endpoints[:, :, None] - torch.arange(
        bank.targets.mean_steps - 1, -1, -1, device=bank.device
    )
    width = len(bank.targets.outputs)
    raw = bank.raw[windows[:, None, None], positions, 12:]
    truth, valid = bank.targets.aggregate(raw.reshape(-1, bank.targets.mean_steps, width))
    quarters = bank.features.anchors[windows, None].long() - (bank.raw.shape[1] - 1) + endpoints
    return SequenceTrainingBatch(
        features,
        truth.reshape(-1, config.steps, width),
        valid.reshape(-1, config.steps, width),
        ExampleIndices(bank.observation_rows[windows].long(), quarters),
    )


def sequence_options(
    bank: ResidentBank, config: SequenceConfig, *, chunk_windows: int = 2048
) -> tuple[Tensor, Tensor]:
    """Sorted first endpoints with any valid label across the full sequence.

    Individual targets and hours keep their own validity masks. Invalid labels
    do not shorten a rollout or trigger a reset. Scratch memory is chunk-bounded.
    """
    last_first = bank.raw.shape[1] - 1 - config.stride * (config.steps - 1)
    if last_first < bank.history_steps - 1 or chunk_windows < 1:
        raise ValueError("Complete sequences must fit within resident windows")
    starts = torch.arange(bank.history_steps - 1, last_first + 1, device=bank.device)
    indices = (
        starts[:, None]
        + torch.arange(config.steps, device=bank.device) * config.stride
        - bank.targets.mean_steps
        + 1
    )
    options = torch.empty((bank.count, len(starts)), dtype=torch.int16, device=bank.device)
    counts = torch.empty(bank.count, dtype=torch.int16, device=bank.device)
    for start in range(0, bank.count, chunk_windows):
        stop = min(start + chunk_windows, bank.count)
        valid = (
            torch.isfinite(bank.raw[start:stop, :, 12:])
            .unfold(1, bank.targets.mean_steps, 1)
            .all(-1)
            .any(-1)
        )
        usable = valid[:, indices].any(-1)
        options[start:stop] = torch.where(usable, starts, bank.raw.shape[1]).sort(1).values.short()
        counts[start:stop] = usable.sum(1).short()
    return options, counts


class SequencePresentation:
    """Reuse mixed-source planning/loading and leaf quotas for sequence draws.

    By default the base budget counts hourly target anchors: each epoch draws
    ceil(budget/L) sequences, exceeding that anchor request by at most L-1.
    ``sequence_draws_per_observation`` instead draws ceil(factor*N) sequences,
    where N is the current bank's admitted observations. This changes target
    exposure and cannot be combined with ``sampling.examples_per_epoch``.
    ``batch_size`` counts sequences. Fitting normalization delegates unchanged
    to the base's single-anchor sampler; sequence geometry and masks are shared.
    ``cpu_sampling`` fixes the random streams for window and hour choices on
    the CPU once per epoch. Batch preparation and optimization stay on device.
    """

    def __init__(
        self,
        base: MixedPresentation,
        config: SequenceConfig | None = None,
        *,
        batch_size: int = 128,
        sequence_draws_per_observation: float | None = None,
        cpu_sampling: bool = False,
    ):
        if batch_size < 1:
            raise ValueError("Sequence batch size must be positive")
        if sequence_draws_per_observation is not None:
            if (
                not math.isfinite(sequence_draws_per_observation)
                or sequence_draws_per_observation <= 0
            ):
                raise ValueError("sequence_draws_per_observation must be finite and positive")
            if base.sampling.examples_per_epoch is not None:
                raise ValueError(
                    "sequence_draws_per_observation conflicts with sampling.examples_per_epoch"
                )
        self.base, self.config, self.batch_size = base, config or SequenceConfig(), batch_size
        self.sequence_draws_per_observation = sequence_draws_per_observation
        self.cpu_sampling = cpu_sampling
        self.budget_unit = (
            "target_anchors" if sequence_draws_per_observation is None else "sequence_draws"
        )
        span = base.config.history_steps + self.config.stride * (self.config.steps - 1)
        if span > base.config.window_steps or base.targets.mean_steps != self.config.stride:
            raise ValueError("Sequence history/outputs must fit the retained source windows")
        self._residency: int | None = None
        self._options: Tensor | None = None
        self._counts: Tensor | None = None
        self._pools: dict[str, Tensor] = {}

    def normalization_batches(self) -> Iterator[TrainingBatch]:
        yield from self.base.normalization_batches()

    def batches(self, epoch: int) -> Iterator[SequenceTrainingBatch]:
        if epoch < 1:
            raise ValueError("Fitting epochs start at one")
        base, config = self.base, self.config
        residency = (epoch - 1) // base.config.refresh_every_epochs
        if base.residency_index != residency:
            # Release sequence buffers before replacing the underlying bank.
            self._options, self._counts, self._pools = None, None, {}
            base.load(residency)
        bank = base.bank
        assert bank is not None
        if self._residency != residency:
            self._options, self._counts = sequence_options(bank, config)
            self._pools = {key: rows[self._counts[rows] > 0] for key, rows in base.pools.items()}
            append_json(
                base.output / "sequence-residencies.jsonl",
                {
                    "residency": residency,
                    "sequence": config.model_dump(mode="json"),
                    "windows_without_sequence_labels": int((self._counts == 0).sum()),
                    "pool_windows": {key: len(rows) for key, rows in self._pools.items()},
                    "support_rule": "At least one valid target/hour; individual masks retained",
                },
            )
            self._residency = residency
        assert self._options is not None and self._counts is not None
        admitted_observations = bank.report["admitted_observations"]
        if self.sequence_draws_per_observation is None:
            budget = base.sampling.examples_per_epoch or 4 * admitted_observations
            count = math.ceil(budget / config.steps)
        else:
            budget = None
            count = math.ceil(self.sequence_draws_per_observation * admitted_observations)
        draw = draw_windows(
            self._pools,
            base.policy,
            count=count,
            seed=base.sampling.seed,
            residency=residency,
            epoch=epoch,
            cpu_sampling=self.cpu_sampling,
        )
        rng_device = torch.device("cpu") if self.cpu_sampling else bank.device
        generator = torch.Generator(device=rng_device).manual_seed(
            stable_seed(base.sampling.seed, "training", residency, epoch, "sequence_starts")
        )
        uniforms = torch.rand(count, device=rng_device, generator=generator)
        choice = (uniforms.to(bank.device) * self._counts[draw.indices]).long()
        first = self._options[draw.indices, choice].long()
        for start in range(0, count, self.batch_size):
            yield sequence_batch(
                bank,
                draw.indices[start : start + self.batch_size],
                first[start : start + self.batch_size],
                config,
            )
        exposure = draw.exposure(bank.observation_rows).rename(
            columns={"presentations": "sequences"}
        )
        exposure["target_anchor_presentations"] = exposure.sequences * config.steps
        exposure.to_parquet(base.output / f"sequence-exposure-{epoch:04d}.parquet", index=False)
        append_json(
            base.output / "sequence-budgets.jsonl",
            {
                "epoch": epoch,
                "residency": residency,
                "budget_unit": self.budget_unit,
                "admitted_observations": admitted_observations,
                "sequence_draws_per_observation": self.sequence_draws_per_observation,
                "requested_target_anchors": budget,
                "requested_sequence_draws": count if budget is None else None,
                "sequences": count,
                "target_anchor_presentations": count * config.steps,
                "batch_size_sequences": self.batch_size,
                "optimizer_batches": math.ceil(count / self.batch_size),
                "unique_observations": int(bank.observation_rows[draw.indices].unique().numel()),
                "unique_windows": int(draw.indices.unique().numel()),
            },
        )


def _on_device(features: PredictionBatch, device: torch.device) -> PredictionBatch:
    return PredictionBatch(
        ModelInputs(
            features.inputs.static.to(device),
            features.inputs.categorical.to(device),
            features.inputs.dynamic.to(device),
        ),
        PredictionContext(features.context.prescribed_w.to(device)),
    )


class SequenceEvaluation:
    """Cold-start complete fixed-panel windows, with all-hour checkpoint selection.

    Horizon diagnostics condition the primary frozen weights on hours 1-4, 5-8,
    9-16, and 17-24. The last-five comparison instead recomputes the same panel
    policy on those exact anchors, preserving the old comparison's estimand.
    A CPU-resident panel is supported: only one expanded batch moves to the model.
    """

    def __init__(self, panel: EvaluationPanel, config: SequenceConfig | None = None):
        self.panel, self.config = panel, config or SequenceConfig()
        frame = panel.anchors.assign(_row=np.arange(len(panel.anchors))).sort_values(
            ["window_row", "endpoint"]
        )
        if not len(frame) or not bool(
            frame.groupby("window_row").size().eq(self.config.steps).all()
        ):
            raise ValueError("Each scored window must contain a complete fixed rollout")
        self.rows = frame._row.to_numpy().reshape(-1, self.config.steps)
        windows = frame.window_row.to_numpy().reshape(-1, self.config.steps)
        endpoints = frame.endpoint.to_numpy().reshape(-1, self.config.steps)
        if not np.all(np.diff(endpoints, axis=1) == self.config.stride):
            raise ValueError("Frozen sequence anchors must be contiguous hourly endpoints")
        if (
            endpoints.min() < panel.bank.history_steps - 1
            or endpoints.max() >= panel.bank.raw.shape[1]
        ):
            raise ValueError("Fixed rollout endpoints exceed the admitted source windows")
        self.windows = torch.tensor(windows[:, 0], device=panel.bank.device)
        self.first = torch.tensor(endpoints[:, 0], device=panel.bank.device)
        self.horizons = {
            f"hours_{start}_{min(stop, self.config.steps)}": slice(
                start - 1, min(stop, self.config.steps)
            )
            for start, stop in ((1, 4), (5, 8), (9, 16), (17, 24))
            if start <= self.config.steps
        }
        if self.config.steps > 24:
            self.horizons[f"hours_25_{self.config.steps}"] = slice(24, self.config.steps)
        self.last = slice(max(0, self.config.steps - 5), self.config.steps)
        self.set_last_keep(np.ones(self.rows[:, self.last].size, dtype=bool))

    def set_last_keep(self, keep: np.ndarray) -> None:
        """Restrict only the final-five diagnostic to frozen query identities.

        A feedforward reference may deduplicate physical times shared between
        windows. The full recurrent rollout still advances and scores every
        window-specific context; this selector does not change its primary
        weights, validity, or horizon diagnostics. The caller owns identity and
        mask checks against that independently frozen reference.
        """
        tail_rows = self.rows[:, self.last].reshape(-1)
        if keep.dtype != np.bool_ or keep.shape != (len(tail_rows),) or not keep.any():
            raise ValueError("Last-five selection must be a nonempty aligned boolean vector")
        panel = self.panel
        selected = panel_weights(
            panel.bank.observations,
            panel.anchors.iloc[tail_rows[keep]].reset_index(drop=True),
            panel.bank.targets,
        )
        if keep.all():
            self.last_weights = selected
        else:
            arrays = []
            for values in (selected.composite, selected.unseen, selected.building):
                full = np.zeros((len(keep), values.shape[1]), dtype=values.dtype)
                full[keep] = values
                arrays.append(full)
            self.last_weights = PanelWeights(arrays[0], arrays[1], arrays[2], selected.support)
        self.last_keep = keep.copy()

    @torch.inference_mode()
    def assess(self, predictor: AutoregressivePredictor, batch_size: int) -> dict:
        """Aggregate physical moments with target-specific frozen support/weights."""
        if batch_size < 1:
            raise ValueError("Evaluation batch size counts positive numbers of sequences")
        panel, config = self.panel, self.config
        if (
            predictor.network.history_steps != panel.bank.history_steps
            or predictor.autoregressive.stride != config.stride
            or predictor.outputs.spec != panel.bank.targets
        ):
            raise ValueError("Predictor and sequence panel target/history/stride contracts differ")
        predictor.eval()
        width, device = len(panel.bank.targets.outputs), predictor.outputs.scale.device
        labels = ("unweighted", "climate_case_composite", "current_unseen_amy_composite")
        sums = torch.zeros((3, width, 7), dtype=torch.float64, device=device)
        horizons = {key: torch.zeros_like(sums) for key in self.horizons}
        last = torch.zeros_like(sums)
        valid_counts = torch.zeros(width, dtype=torch.int64, device=device)
        last_width = self.config.steps - self.last.start
        for start in range(0, len(self.rows), batch_size):
            stop = min(start + batch_size, len(self.rows))
            batch = sequence_batch(
                panel.bank, self.windows[start:stop], self.first[start:stop], config
            )
            prediction = predictor.rollout(_on_device(batch.features, device)).values
            if not bool(torch.isfinite(prediction).all()):
                raise ValueError("Nonfinite free-running panel prediction")
            valid = batch.target_valid.to(device)
            declared = (
                panel.anchors.iloc[self.rows[start:stop].reshape(-1)][
                    [f"valid_{target.name}" for target in panel.bank.targets.outputs]
                ]
                .to_numpy(dtype=bool)
                .reshape(stop - start, config.steps, width)
            )
            if not np.array_equal(valid.cpu().numpy(), declared):
                raise ValueError("Sequence target support differs from frozen panel")
            truth = torch.where(valid, batch.targets.to(device), 0).double()
            error = torch.where(valid, prediction.double() - truth, 0)
            moments = torch.stack(
                (
                    valid.double(),
                    truth,
                    truth.square(),
                    truth.abs(),
                    error,
                    error.abs(),
                    error.square(),
                ),
                -1,
            )
            valid_counts += valid.sum((0, 1))
            rows = self.rows[start:stop]
            for index, weights in enumerate((None, panel.weights.composite, panel.weights.unseen)):
                weighted = (
                    moments
                    if weights is None
                    else moments * torch.as_tensor(weights[rows], device=device)[..., None]
                )
                sums[index] += weighted.sum((0, 1))
                for key, interval in self.horizons.items():
                    horizons[key][index] += weighted[:, interval].sum((0, 1))
            for index, weights in enumerate(
                (None, self.last_weights.composite, self.last_weights.unseen)
            ):
                tail = moments[:, self.last]
                if weights is not None:
                    local = weights[start * last_width : stop * last_width].reshape(
                        stop - start, last_width, width
                    )
                    tail = tail * torch.as_tensor(local, device=device)[..., None]
                else:
                    local_keep = self.last_keep[start * last_width : stop * last_width]
                    tail = tail * torch.as_tensor(local_keep, device=device).reshape(
                        stop - start, last_width, 1, 1
                    )
                last[index] += tail.sum((0, 1))
        scales = predictor.outputs.scale.cpu().tolist()
        names = [target.name for target in panel.bank.targets.outputs]

        def summarize(table: Tensor) -> dict:
            metrics = {
                label: {
                    name: metric_record(value, scale)
                    for name, value, scale in zip(names, values, scales, strict=True)
                }
                for label, values in zip(labels, table.cpu().tolist(), strict=True)
            }
            losses = [
                value["standardized_mse"]
                for value in metrics["climate_case_composite"].values()
                if value["available"]
            ]
            return {
                "normalized_mse": sum(losses) / len(losses) if losses else None,
                "metrics": metrics,
            }

        result = summarize(sums)
        if any(
            not value["available"] for value in result["metrics"]["climate_case_composite"].values()
        ):
            raise ValueError("Full-rollout panel lacks a supported target")
        return {
            **result,
            "selection": "All rollout hours including the cold first output",
            "sequence": config.model_dump(mode="json"),
            "buildings": int(panel.anchors.observation_row.nunique()),
            "windows": len(self.rows),
            "anchors": len(panel.anchors),
            "valid_anchors": dict(zip(names, valid_counts.cpu().tolist(), strict=True)),
            "support": panel.weights.support,
            "horizon_weighting": "Condition the all-hour frozen weights within each horizon",
            "horizons": {key: summarize(value) for key, value in horizons.items()},
            "matched_last5": {
                **summarize(last),
                "support": self.last_weights.support,
                "candidate_queries": len(self.last_keep),
                "retained_queries": int(self.last_keep.sum()),
                "excluded_queries": int((~self.last_keep).sum()),
            },
        }


class SequenceBatches(Protocol):
    def batches(self, epoch: int) -> Iterable[SequenceTrainingBatch]: ...


def fit_autoregressive(
    predictor: AutoregressivePredictor,
    spec: PredictorSpec,
    presentation: SequenceBatches,
    config: TrainingConfig,
    output: Path,
    *,
    assessment: Callable[[AutoregressivePredictor, int], dict],
) -> FitResult:
    """Train and select a recurrent predictor using development validation."""
    if spec.autoregressive is None:
        raise ValueError("Autoregressive fitting requires a recurrent predictor specification")
    return fit_sequences(predictor, spec, presentation, config, output, assessment=assessment)


def fit_sequences[P: Predictor](
    predictor: P,
    spec: PredictorSpec,
    presentation: SequenceBatches,
    config: TrainingConfig,
    output: Path,
    *,
    assessment: Callable[[P, int], dict],
    selection: Literal["validation", "terminal"] = "validation",
) -> FitResult:
    """Fit the same labeled hourly sequence with feedforward or recurrent predictions.

    Each optimizer batch resets recurrent state. No truth, observed state, or
    previous-window prediction enters rollout. The validation policy retains the
    lowest development error. The terminal policy records development metrics
    and returns the final scheduled weights regardless of their relative score.
    Epoch-boundary checkpoints retain optimizer and RNG state.
    """
    if (output / "history.jsonl").exists():
        raise FileExistsError("Choose a fresh training output")
    if config.thermal_loss != "power":
        raise ValueError("Autoregressive fitting requires its model spec and physical-power loss")
    if (
        spec.autoregressive
        != (predictor.autoregressive if isinstance(predictor, AutoregressivePredictor) else None)
        or spec.targets != predictor.outputs.spec
        or spec.history_steps != predictor.network.history_steps
    ):
        raise ValueError("Saved specification must match the fitted autoregressive predictor")
    output.mkdir(parents=True, exist_ok=True)
    opt, device = config.optimizer, predictor.outputs.scale.device
    optimizer_type = torch.optim.AdamW if opt.kind == "adamw" else torch.optim.Adam
    optimizer = optimizer_type(
        predictor.parameters(),
        lr=opt.learning_rate,
        betas=opt.betas,
        eps=opt.epsilon,
        weight_decay=opt.weight_decay,
        fused=device.type == "cuda",
    )
    best, selected, optimizer_steps, presentations, sequences = float("inf"), 0, 0, 0, 0
    rollout_steps: int | None = None
    started = perf_counter()
    try:
        for epoch in range(1, config.epochs + 1):
            status(output, "training", epoch=epoch)
            tick = perf_counter()
            fraction = min(epoch - 1, config.schedule_epochs - 1) / max(
                1, config.schedule_epochs - 1
            )
            lr = (
                opt.minimum_learning_rate
                + (opt.learning_rate - opt.minimum_learning_rate)
                * (1 + math.cos(math.pi * fraction))
                / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            predictor.train()
            total = torch.zeros((), device=device)
            count = sequence_count = 0
            for batch in presentation.batches(epoch):
                optimizer.zero_grad(set_to_none=True)
                prediction = predict_sequence(
                    predictor, batch.features, steps=batch.targets.shape[1]
                )
                if (
                    prediction.shape != batch.targets.shape
                    or batch.target_valid.shape != batch.targets.shape
                ):
                    raise ValueError("Free-running predictions and target support must align")
                if rollout_steps is None:
                    rollout_steps = prediction.shape[1]
                elif prediction.shape[1] != rollout_steps:
                    raise ValueError("Fitting rollout length must remain fixed")
                width = prediction.shape[-1]
                loss = standardized_mse(
                    prediction.reshape(-1, width),
                    batch.targets.reshape(-1, width),
                    batch.target_valid.reshape(-1, width),
                    predictor.outputs.scale,
                )
                loss.backward()
                if opt.gradient_clip_norm:
                    torch.nn.utils.clip_grad_norm_(predictor.parameters(), opt.gradient_clip_norm)
                optimizer.step()
                optimizer_steps += 1
                anchors = batch.targets.shape[0] * batch.targets.shape[1]
                total += loss.detach() * anchors
                count += anchors
                sequence_count += len(batch.targets)
            if not count or not math.isfinite(float(total)):
                raise ValueError("Empty training epoch or nonfinite free-running loss")
            presentations += count
            sequences += sequence_count
            record = {
                "epoch": epoch,
                "lr": lr,
                "train_normalized_mse": float(total / count),
                "presentations": count,
                "sequences": sequence_count,
                "rollout_steps": rollout_steps,
                "cumulative_presentations": presentations,
                "cumulative_sequences": sequences,
                "cumulative_optimizer_steps": optimizer_steps,
                "train_and_loading_seconds": perf_counter() - tick,
            }
            score = None
            evaluation_start = perf_counter()
            if (
                (selection == "validation" and epoch == 1)
                or epoch == config.epochs
                or epoch % config.evaluate_every == 0
            ):
                result = assessment(predictor, config.validation_batch_size)
                record["validation"] = result
                score = result["normalized_mse"]
                if score is None or not math.isfinite(score):
                    raise ValueError("Unavailable or nonfinite full-rollout selection score")
            record.update(
                evaluation_seconds=perf_counter() - evaluation_start,
                selection_score=score,
                epoch_seconds=perf_counter() - tick,
            )
            append_json(output / "history.jsonl", record)
            print(
                f"Epoch {epoch}: free-run train={record['train_normalized_mse']:.6f} "
                f"validation={score}",
                flush=True,
            )
            if selection == "validation" and score is not None and score < best:
                best, selected = score, epoch
                save_predictor(output / "best-predictor.tmp", predictor, spec)
                replace_file(output / "best-predictor.tmp", output / "best-predictor.pt")
                write_json(
                    output / "selection.json",
                    {
                        "epoch": selected,
                        "validation_score": best,
                        "selection": "full_free_running_rollout",
                    },
                )
            if epoch % config.checkpoint_every == 0 or epoch == config.epochs:
                save_predictor(output / "predictor.tmp", predictor, spec)
                replace_file(output / "predictor.tmp", output / "predictor.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "cumulative_optimizer_steps": optimizer_steps,
                        "cumulative_presentations": presentations,
                        "cumulative_sequences": sequences,
                        "rollout_steps": rollout_steps,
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
            if selection == "terminal" and epoch == config.epochs:
                assert score is not None
                best, selected = score, epoch
                write_json(
                    output / "selection.json",
                    {
                        "epoch": selected,
                        "validation_score": score,
                        "selection": "terminal_epoch",
                    },
                )
            status(output, "running", completed_epoch=epoch, selected_epoch=selected)
        name = "best-predictor.pt" if selection == "validation" else "predictor.pt"
        chosen, _ = load_predictor(output / name, device=str(device))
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
