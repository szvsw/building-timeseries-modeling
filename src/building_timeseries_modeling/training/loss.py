"""Training-only objectives; prediction and assessment retain physical units."""

from typing import Literal

import torch
from torch import Tensor

from ..features import TrainingBatch
from ..ml.prediction import Predictor, standardized_mse

ThermalLoss = Literal["power", "capacity_fraction"]


def training_mse(
    predictor: Predictor,
    prediction: Tensor,
    batch: TrainingBatch,
    thermal_loss: ThermalLoss = "power",
) -> Tensor:
    """Average output-wise MSE with optional unstandardized thermal fractions.

    Positive capacities divide both thermal predictions and labels. No clipping
    or epsilon capacity floor changes their ratios. Zero-capacity examples have
    undefined utilization and are masked for those thermal outputs only. Other
    outputs keep their fitting-only standardization. Input tensors and the
    predictor's power-space evaluation scales are never modified.
    """
    if thermal_loss == "power":
        return standardized_mse(
            prediction, batch.targets, batch.target_valid, predictor.outputs.scale
        )
    if thermal_loss != "capacity_fraction" or predictor.capacity_sigmoid is None:
        raise ValueError("Fraction loss requires capacity-scaled sigmoid outputs")
    capacity = predictor.capacity_sigmoid.capacities(batch.features.inputs.static)
    positive = capacity > 0
    divisor = torch.where(positive, capacity, 1)
    indices = predictor.capacity_indices
    fraction_prediction = prediction.clone()
    truth, valid, scale = (
        batch.targets.clone(),
        batch.target_valid.clone(),
        predictor.outputs.scale.clone(),
    )
    fraction_prediction[:, indices] = prediction[:, indices] / divisor
    truth[:, indices] = truth[:, indices] / divisor
    valid[:, indices] = valid[:, indices] & positive
    scale[indices] = 1
    return standardized_mse(fraction_prediction, truth, valid, scale)
