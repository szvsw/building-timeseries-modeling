"""Capture the source and execution environment shared by fitting and inference."""

import hashlib
import platform
import subprocess
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path

import torch


def runtime(device: str) -> dict:
    package = Path(__file__).resolve().parent
    source = hashlib.sha256()
    for path in sorted(package.rglob("*.py"), key=Path.as_posix):
        source.update(path.relative_to(package).as_posix().encode() + b"\0")
        source.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    root = package.parents[1]
    commit = None
    if (root / ".git").exists():
        with suppress(OSError, subprocess.CalledProcessError):
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
    return {
        "library_commit": commit,
        "library_source_sha256": source.hexdigest(),
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "building-timeseries-modeling",
                "torch",
                "numpy",
                "pyarrow",
                "pandas",
                "pydantic",
            )
        },
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cuda": torch.version.cuda,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
