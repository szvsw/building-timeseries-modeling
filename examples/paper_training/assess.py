"""Score a terminal predictor on the historical 24-hour paper panel."""

import argparse
import json
from pathlib import Path

import torch

from building_timeseries_modeling.ml.artifacts import load_predictor
from building_timeseries_modeling.resstock.sources import digest
from building_timeseries_modeling.training.records import write_json
from building_timeseries_modeling.training.seasonal import assess_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="Score the complete development panel")
    args = parser.parse_args()
    torch.set_num_threads(2)
    predictor, spec = load_predictor(args.predictor, device=args.device)
    metadata = json.loads((args.panel / "panel.json").read_text())
    if metadata["layout"] != spec.layout.model_dump(mode="json"):
        raise ValueError("Panel and predictor static feature layouts differ")
    summary = assess_model(
        predictor,
        args.panel,
        batch_size=args.batch_size,
        device=args.device,
        save_directory=args.output,
        reset=args.reset,
        max_windows=args.max_windows,
        pilot=args.pilot,
    )
    write_json(
        args.output / "completion.json",
        {
            "status": "complete",
            "predictor_sha256": digest(args.predictor),
            "assessment_sha256": digest(args.output / "assessment.json"),
            "role": summary["role"],
            "bounded_smoke": summary["bounded_smoke"],
            "pilot": summary["pilot"],
            "buildings": summary["buildings"],
            "windows": summary["windows"],
            "peak_allocated_bytes": torch.cuda.max_memory_allocated()
            if torch.device(args.device).type == "cuda"
            else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()
            if torch.device(args.device).type == "cuda"
            else None,
        },
    )
