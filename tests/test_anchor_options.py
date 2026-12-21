"""Anchor chunking must preserve label eligibility and seeded sampling inputs."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.training.bank import ResidentBank


@pytest.mark.parametrize("chunk_windows", [1, 7, 64, 8192])
@pytest.mark.parametrize(("history", "steps"), [(17, 96), (97, 144), (97, 192)])
def test_anchor_chunks_preserve_full_calculation(
    chunk_windows: int, history: int, steps: int
) -> None:
    raw = torch.randn(33, steps, 19, generator=torch.Generator().manual_seed(73))
    raw[0, :, 12:] = torch.nan
    raw[1, :, 13:] = torch.nan  # One complete target is sufficient.
    raw[2, :, 12:] = torch.inf
    raw[3, :, 12:] = -torch.inf
    raw[4:9, 20:40, 12:] = torch.nan
    raw[9:14, steps - 8, 12:] = torch.inf
    # This tensor-only method does not inspect physical features or observations.
    bank = cast(
        ResidentBank,
        SimpleNamespace(
            raw=raw,
            count=len(raw),
            device=raw.device,
            history_steps=history,
            targets=seven_targets(),
        ),
    )
    finite = torch.isfinite(raw[..., 12:]).unfold(1, 4, 1).all(-1).any(-1)[:, history - 4 :]
    endpoints = torch.arange(history - 1, steps).expand(len(raw), -1)
    expected = torch.where(finite, endpoints, steps).sort(1).values.short()
    options, counts = ResidentBank.anchor_options(bank, chunk_windows=chunk_windows)
    assert torch.equal(options, expected)
    assert torch.equal(counts, finite.sum(1).short())
    assert counts[0] == counts[2] == counts[3] == 0
    assert counts[1] == steps - history + 1
    assert torch.all(options[0] == steps)
    with pytest.raises(ValueError, match="positive"):
        ResidentBank.anchor_options(bank, chunk_windows=0)
