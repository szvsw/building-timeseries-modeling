"""Resident activities and operating weather with shared physical/control contexts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ..features import ModelInputs, PredictionBatch, PredictionContext
from .encoding import CompiledStatic
from .expansion import Activities
from .physical import FUELS, MODEL_CHANNELS


@dataclass(frozen=True)
class AdmissionReport:
    """Original window positions and overlapping invalid-output counts on the CPU."""

    accepted_indices: Tensor
    rejected_indices: Tensor
    invalid_channels: dict[str, int]


@dataclass(frozen=True)
class SlidingBatch:
    """Locations within the resident bank and their untransformed model tensors."""

    window_indices: Tensor
    endpoints: Tensor
    features: PredictionBatch


@dataclass(frozen=True)
class ResidentFeatures:
    """Prepare once, then gather training anchors or slide through inference windows.

    Raw schedules/occupancy stay packed [window,step,12]; operating weather is
    prealigned [window,step,6], with shared compiled states and daily control climate.
    ``from_tensors`` checks alignment
    once. ``admit`` checks expanded completeness once and returns a screened bank
    with a faster repeated path. All buffers must then be treated as read-only;
    replacing states, activities, or weather requires a new bank and admission.

    This is a residency building block, not a rotation policy or training sampler.
    """

    states: CompiledStatic
    activity_values: Tensor
    available: Tensor
    anchors: Tensor
    state_rows: Tensor
    weather_values: Tensor
    control_weather_rows: Tensor
    control_daily_temperature_c: Tensor
    annual_normalized: bool
    _screened: bool = False

    @classmethod
    def from_tensors(
        cls,
        states: CompiledStatic,
        activities: Activities,
        quarter_indices: Tensor,
        state_rows: Tensor,
        *,
        weather_values: Tensor,
        control_weather_rows: Tensor,
        control_daily_temperature_c: Tensor,
    ) -> ResidentFeatures:
        """Transfer buffers beforehand; require contiguous local-standard windows.

        ``weather_values`` is [N,T,6] in the activity windows' local-standard clock.
        ``control_weather_rows`` maps each compiled context to a shared [W,365]
        bank of complete daily means of the retained control schedule's weather.
        ``state_rows`` maps each activity WINDOW to a compiled context.
        Raw schedules require annual means already included in state preparation.
        Invalid activity values are handled by admission, never imputed here.
        """
        n, steps, channels = activities.values.shape
        count = states.features.state_count
        if n == 0 or steps == 0 or channels != 11:
            raise ValueError("Provide nonempty activity windows [N,T,11]")
        if activities.occupancy_fraction.shape != (n, steps):
            raise ValueError("Occupancy must be [N,T]")
        if activities.available.shape != (n, 12) or activities.available.dtype != torch.bool:
            raise ValueError("Availability must be boolean [N,12]")
        if quarter_indices.shape != (n, steps) or state_rows.shape != (n,):
            raise ValueError("Quarter indices must be [N,T] and state rows [N]")
        if control_weather_rows.shape != (count,):
            raise ValueError("Control weather rows must map each prepared state")
        if weather_values.shape != (n, steps, 6):
            raise ValueError("Operating weather must align with activities as [N,T,6]")
        if control_daily_temperature_c.ndim != 2 or control_daily_temperature_c.shape[1] != 365:
            raise ValueError("Control climate requires complete daily means [W,365]")
        device = states.features.device
        buffers = (
            activities.values,
            activities.occupancy_fraction,
            activities.available,
            quarter_indices,
            state_rows,
            weather_values,
            control_weather_rows,
            control_daily_temperature_c,
            states.numeric,
            states.categories,
            states.zero_occupants,
        )
        if any(value.device != device for value in buffers):
            raise ValueError("All resident tensors must share the prepared states' device")
        if any(
            value.dtype not in (torch.int32, torch.int64)
            for value in (quarter_indices, state_rows, control_weather_rows)
        ):
            raise ValueError("Index tensors must be int32 or int64")
        if any(
            not value.is_floating_point()
            for value in (
                activities.values,
                activities.occupancy_fraction,
                weather_values,
                control_daily_temperature_c,
            )
        ):
            raise ValueError("Activities, occupancy, and weather must be floating tensors")
        if bool(((state_rows < 0) | (state_rows >= count)).any()):
            raise ValueError("State index outside prepared states")
        if bool(
            (
                (control_weather_rows < 0)
                | (control_weather_rows >= len(control_daily_temperature_c))
            ).any()
        ):
            raise ValueError("Control weather index outside shared climate")
        if bool(((quarter_indices < 0) | (quarter_indices >= 35040)).any()):
            raise ValueError("Quarter outside the fixed 2018 year; no year wrapping")
        offsets = torch.arange(steps - 1, -1, -1, device=device)
        if not torch.equal(quarter_indices, quarter_indices[:, -1:] - offsets):
            raise ValueError("Each resident window must contain contiguous quarter-hours")
        return cls(
            states,
            torch.cat((activities.values, activities.occupancy_fraction[..., None]), -1),
            activities.available,
            quarter_indices[:, -1].to(torch.int32).clone(),
            state_rows.to(torch.int32),
            weather_values,
            control_weather_rows.long(),
            control_daily_temperature_c,
            activities.annual_normalized,
        )

    @property
    def window_count(self) -> int:
        return len(self.activity_values)

    @property
    def window_steps(self) -> int:
        return self.activity_values.shape[1]

    @property
    def resident_bytes(self) -> int:
        """Owned/referenced tensor payload, excluding allocator and host source rows."""
        buffers = (
            self.activity_values,
            self.available,
            self.anchors,
            self.state_rows,
            self.weather_values,
            self.control_weather_rows,
            self.control_daily_temperature_c,
        )
        return self.states.resident_bytes + sum(x.numel() * x.element_size() for x in buffers)

    @torch.no_grad()
    def batch(
        self, indices: Tensor, endpoints: Tensor | None = None, *, history_steps: int = 17
    ) -> PredictionBatch:
        """Expand histories ending at zero-based offsets within selected windows.

        ``indices`` and optional ``endpoints`` are on-device int64 [B]. Endpoints
        must be in [history_steps-1,window_steps-1]; the default is the last step.
        Samplers own index-range validation so this hot path has no GPU/CPU sync.
        Repeated windows/states are supported. No labels or model transforms occur.
        """
        if not 1 <= history_steps <= self.window_steps:
            raise ValueError("History length must fit within resident windows")
        if indices.ndim != 1 or indices.dtype != torch.int64:
            raise ValueError("Window indices must be an int64 vector")
        if indices.device != self.activity_values.device:
            raise ValueError("Window indices must be on the resident device")
        if endpoints is None:
            endpoints = torch.full_like(indices, self.window_steps - 1)
        if (
            endpoints.shape != indices.shape
            or endpoints.dtype != torch.int64
            or endpoints.device != indices.device
        ):
            raise ValueError("Endpoints must match the indices' shape, dtype, and device")
        positions = endpoints[:, None] - torch.arange(
            history_steps - 1, -1, -1, device=indices.device
        )
        raw = self.activity_values[indices[:, None], positions]
        rows = self.state_rows[indices].long()
        quarters = self.anchors[indices, None].long() - (self.window_steps - 1) + positions
        occupancy = torch.where(self.states.zero_occupants[rows, None], 0.0, raw[..., 11])
        activities = Activities(
            raw[..., :11],
            occupancy,
            self.available[indices],
            annual_normalized=self.annual_normalized,
        )
        control_rows = self.control_weather_rows[rows]
        physical = self.states.features.expand_model(
            activities,
            quarters,
            state_rows=rows,
            daily_mean_temperature_c=self.control_daily_temperature_c[control_rows],
            validated=self._screened,
        )
        weather = self.weather_values[indices[:, None], positions]
        return PredictionBatch(
            ModelInputs(
                self.states.numeric[rows],
                self.states.categories[rows].long(),
                torch.cat((weather, physical.values), -1),
            ),
            PredictionContext(physical.prescribed_w),
        )

    @torch.no_grad()
    def screen(self, *, batch_size: int = 1024) -> AdmissionReport:
        """Screen every stored timestep; return accepted windows and explicit omissions.

        Admission checks physical forcing, weather, and prescribed power. It does
        not reject static unknowns, choose train/validation splits, or inspect
        labels. Returned positions index THIS bank, useful for filtering labels.
        """
        if batch_size < 1:
            raise ValueError("Admission batch size must be positive")
        keep = []
        names = (*MODEL_CHANNELS, *(f"prescribed_{fuel}" for fuel in FUELS))
        counts = torch.zeros(len(names), dtype=torch.int64, device=self.activity_values.device)
        unchecked = replace(self, _screened=False)
        # Keep long inference sequences from multiplying the admission working
        # set by their full length. One complete sequence is the lower bound.
        rows_per_batch = min(batch_size, max(1, 98_304 // self.window_steps))
        for start in range(0, self.window_count, rows_per_batch):
            indices = torch.arange(
                start,
                min(start + rows_per_batch, self.window_count),
                device=self.activity_values.device,
            )
            batch = unchecked.batch(indices, history_steps=self.window_steps)
            invalid = ~torch.isfinite(
                torch.cat((batch.inputs.dynamic, batch.context.prescribed_w), -1)
            ).all(1)
            counts += invalid.sum(0)
            keep.append(~invalid.any(1))
        valid = torch.cat(keep)
        accepted = valid.nonzero().flatten()
        rejected = (~valid).nonzero().flatten()
        report = AdmissionReport(
            accepted.cpu(),
            rejected.cpu(),
            {
                name: count
                for name, count in zip(names, counts.cpu().tolist(), strict=True)
                if count
            },
        )
        return report

    @torch.no_grad()
    def admit(self, *, batch_size: int = 1024) -> tuple[ResidentFeatures, AdmissionReport]:
        """Screen and compact this bank; chunked loaders can use screen directly."""
        report = self.screen(batch_size=batch_size)
        accepted = report.accepted_indices.to(self.activity_values.device)
        rejected = report.rejected_indices
        if not len(accepted):
            # Return the report via a clear failure instead of a misleading usable empty bank.
            raise ValueError(f"No complete windows; invalid channels: {report.invalid_channels}")
        if not len(rejected):
            return replace(self, _screened=True), report
        # Filtering creates a new compact bank. For near-capacity residencies,
        # screen input chunks before assembling the final residency allocation.
        bank = replace(
            self,
            activity_values=self.activity_values[accepted],
            available=self.available[accepted],
            anchors=self.anchors[accepted],
            state_rows=self.state_rows[accepted],
            weather_values=self.weather_values[accepted],
            _screened=True,
        )
        return bank, report

    def iter_sliding(
        self, *, history_steps: int = 17, stride: int = 1, batch_size: int = 2048
    ) -> Iterator[SlidingBatch]:
        """Visit all complete histories in window-major order with bounded memory.

        Every history stays within its supplied window; gaps between windows are
        never bridged. Long sequences are supported. Source readers own boundary
        weather availability (current AMY interpolation lacks quarters 0..2).
        The first history_steps-1 positions have no prediction without prior context.
        """
        if not 1 <= history_steps <= self.window_steps or stride < 1 or batch_size < 1:
            raise ValueError("Require valid history length and positive stride/batch size")
        per_window = (self.window_steps - history_steps) // stride + 1
        for start in range(0, self.window_count * per_window, batch_size):
            flat = torch.arange(
                start,
                min(start + batch_size, self.window_count * per_window),
                device=self.activity_values.device,
            )
            indices = torch.div(flat, per_window, rounding_mode="floor")
            ends = history_steps - 1 + flat.remainder(per_window) * stride
            yield SlidingBatch(
                indices, ends, self.batch(indices, ends, history_steps=history_steps)
            )
