"""List the paper architectures or export the original v1 transforms."""

import argparse
import json
from pathlib import Path

import torch

from building_timeseries_modeling.ml.artifacts import load_predictor
from building_timeseries_modeling.ml.prediction import seven_targets
from building_timeseries_modeling.resstock.physical import MODEL_CHANNELS
from building_timeseries_modeling.resstock.sources import digest
from building_timeseries_modeling.training.matrix import (
    CAMPAIGN_EPOCHS,
    MATRICES,
    Cell,
    build_cell,
)

__all__ = ["CAMPAIGN_EPOCHS", "MATRICES", "Cell", "build_cell"]

PILOT_EPOCHS = 100


def export_transforms(reference: Path, destination: Path) -> None:
    """Publish just the input/output normalization from the common fitting population."""
    trained, spec = load_predictor(reference)
    if (
        spec.static_view is not None
        or spec.dynamic_names != MODEL_CHANNELS
        or spec.targets != seven_targets()
    ):
        raise ValueError("Reference must use the canonical static, forcing and target layout")
    data = {
        "contract": "energy-ai-fitting-transforms-v1",
        "reference_sha256": digest(reference),
        "layout": spec.layout.model_dump(mode="json"),
        "dynamic_names": list(spec.dynamic_names),
        "targets": spec.targets.model_dump(mode="json"),
        "inputs": trained.inputs.state_dict(),
        "outputs": trained.outputs.state_dict(),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        torch.save(data, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=MATRICES, default="full")
    parser.add_argument("--export-transforms", type=Path, metavar="REFERENCE_PREDICTOR")
    parser.add_argument("--output", type=Path, help="New transforms.pt for the release")
    args = parser.parse_args()
    if args.export_transforms:
        if not args.output:
            parser.error("--export-transforms requires --output")
        export_transforms(args.export_transforms, args.output)
    elif args.output:
        parser.error("--output requires --export-transforms")
    else:
        print(json.dumps([cell.record(legacy=True) for cell in MATRICES[args.size]], indent=2))
