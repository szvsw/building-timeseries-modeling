"""Shared assignment and duration settings for seasonal downloads and fits."""

import tomllib
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainingSchedule(BaseModel):
    """A complete learning-rate schedule and an optional earlier stopping epoch.

    Rotations begin at epoch 1 and recur every `refresh_every_epochs`. For
    example, `stop_after=51` with the defaults needs the first three rotations
    and uses the first 51 learning rates of the 300-epoch run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    epochs: int = Field(default=300, gt=0)
    refresh_every_epochs: int = Field(default=25, gt=0)
    seed: int = Field(default=20261103, ge=0, lt=2**63)
    stop_after: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_stop(self) -> Self:
        if self.stop_after is not None and self.stop_after > self.epochs:
            raise ValueError("stop_after cannot exceed epochs")
        return self

    @property
    def run_epochs(self) -> int:
        """Number of epochs to execute, including the final assessment."""
        return self.epochs if self.stop_after is None else self.stop_after

    @property
    def rotations(self) -> int:
        """Number of distinct assignment plans needed for this run."""
        return 1 + (self.run_epochs - 1) // self.refresh_every_epochs

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a flat TOML file. Omitted keys use the paper settings."""
        with path.open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))
