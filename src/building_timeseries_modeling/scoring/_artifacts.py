"""Complete a score directory only after all outputs have been written."""

import json
from importlib.metadata import version
from pathlib import Path


def write_manifest(output: Path, record: dict) -> dict:
    """Record the installed implementation and atomically expose a completion receipt."""
    manifest = {**record, "library_version": version("building-timeseries-modeling")}
    temp = output / "manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output / "manifest.json")
    return manifest
