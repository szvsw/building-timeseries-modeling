"""Fitting-only, channel-pooled transformations with mergeable float64 moments."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..features import ModelInputs, TrainingBatch
from .static_view import StaticView


@dataclass
class Moments:
    count: Tensor
    mean: Tensor
    m2: Tensor

    @classmethod
    def empty(cls, width: int, device: torch.device) -> Moments:
        return cls(*(torch.zeros(width, dtype=torch.float64, device=device) for _ in range(3)))

    def update(self, values: Tensor, valid: Tensor | None = None) -> None:
        values = values.reshape(-1, values.shape[-1]).double()
        if bool(torch.isinf(values).any()):
            raise ValueError("Infinite values cannot enter fitted transforms")
        mask = torch.isfinite(values)
        if valid is not None:
            mask &= valid.reshape(values.shape)
        n = mask.sum(0)
        mean = torch.where(mask, values, 0).sum(0) / n.clamp_min(1)
        m2 = torch.where(mask, values - mean, 0).square().sum(0)
        total = self.count + n
        delta = mean - self.mean
        self.mean += delta * n / total.clamp_min(1)
        self.m2 += m2 + delta.square() * self.count * n / total.clamp_min(1)
        self.count = total

    def scale(self) -> Tensor:
        scale = (self.m2 / self.count.clamp_min(1)).clamp_min(0).sqrt()
        return torch.where(scale > 1e-6, scale, 1).float()


class InputTransform(nn.Module):
    static_mean: Tensor
    static_scale: Tensor
    dynamic_mean: Tensor
    dynamic_scale: Tensor

    def __init__(
        self,
        static_mean: Tensor,
        static_scale: Tensor,
        dynamic_mean: Tensor,
        dynamic_scale: Tensor,
        static_view: StaticView | None = None,
    ):
        super().__init__()
        self.static_view = static_view
        for name, value in (
            ("static_mean", static_mean),
            ("static_scale", static_scale),
            ("dynamic_mean", dynamic_mean),
            ("dynamic_scale", dynamic_scale),
        ):
            self.register_buffer(name, value.float())

    def forward(self, inputs: ModelInputs) -> ModelInputs:
        if self.static_view is not None:
            inputs = self.static_view(inputs)
        static = (inputs.static - self.static_mean) / self.static_scale
        # Only declared static missingness is imputed. Infinities remain failures.
        static = torch.where(torch.isnan(static), 0, static)
        return ModelInputs(
            static, inputs.categorical, (inputs.dynamic - self.dynamic_mean) / self.dynamic_scale
        )


@dataclass(frozen=True)
class FittedTransforms:
    inputs: InputTransform
    target_mean: Tensor
    target_scale: Tensor
    static_count: Tensor
    dynamic_count: Tensor
    target_count: Tensor


@torch.no_grad()
def fit_transforms(batches: Iterable[TrainingBatch], *, continuous_static: int) -> FittedTransforms:
    """Each sampled history contributes all positions; channels share lag statistics.

    Static coordinates after continuous_static are explicit 0/1 status flags.
    The caller supplies a frozen fitting-only sample, independently of residency.
    """
    moments = None
    for batch in batches:
        x = batch.features.inputs
        if moments is None:
            moments = tuple(
                Moments.empty(v.shape[-1], v.device) for v in (x.static, x.dynamic, batch.targets)
            )
        moments[0].update(x.static)
        if not bool(torch.isfinite(x.dynamic).all()):
            raise ValueError("Dynamic normalization requires admitted finite features")
        moments[1].update(x.dynamic)
        moments[2].update(batch.targets, batch.target_valid)
    if moments is None:
        raise ValueError("Empty normalization sample")
    static, dynamic, target = moments
    if bool((target.count == 0).any()):
        raise ValueError("Normalization sample has an entirely unavailable target")
    mean, scale = static.mean.float(), static.scale()
    mean[continuous_static:] = 0
    scale[continuous_static:] = 1
    return FittedTransforms(
        InputTransform(mean, scale, dynamic.mean.float(), dynamic.scale()),
        target.mean.float(),
        target.scale(),
        static.count,
        dynamic.count,
        target.count,
    )
