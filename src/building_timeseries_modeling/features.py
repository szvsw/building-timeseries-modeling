"""Source-independent, allocation-free tensor contracts at the prediction boundary."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ModelInputs:
    """Untransformed static [B,F], integer categories [B,C], dynamic [B,T,D]."""

    static: Tensor
    categorical: Tensor
    dynamic: Tensor


@dataclass(frozen=True)
class PredictionContext:
    """Physical context outside the network; electricity/gas/propane/oil watts."""

    prescribed_w: Tensor  # [B,T,4]


@dataclass(frozen=True)
class PredictionBatch:
    inputs: ModelInputs
    context: PredictionContext


@dataclass(frozen=True)
class ExampleIndices:
    """On-device observation IDs into a saved catalog, and local-standard anchors."""

    observation_rows: Tensor
    timesteps: Tensor


@dataclass(frozen=True)
class TrainingBatch:
    features: PredictionBatch
    targets: Tensor  # [B,O], physical units
    target_valid: Tensor  # [B,O]
    indices: ExampleIndices
