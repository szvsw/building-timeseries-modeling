"""Local full-year inference results. The manifest marks a finished run."""

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..assets import _digest
from ..evaluation import HourlyTargets
from ..releases import _path

_SCHEMA = "annual-predictions-v1"
_ENDS = np.arange(1, 8761, dtype=np.int16)
_COLUMNS = pa.schema(
    [("case_id", pa.string()), ("hour_end", pa.int16())]
    + [(name, pa.float32()) for name in HourlyTargets.names]
)


def _hourly(model: str, location: str, period: str, state: str) -> str:
    return _path(f"{model}/hourly/{location}/{period}/{state}.parquet")


def _summaries(model: str, location: str) -> str:
    return _path(f"{model}/summaries/{location}.parquet")


class LocationWriter(ExitStack):
    """Keep only one location open. Each hourly row group contains exactly one case."""

    def __init__(self, root: Path, location: str):
        super().__init__()
        self.root = root
        self.location = location
        self._writers: dict[str, pq.ParquetWriter] = {}
        self._pending: dict[str, list[pa.Table]] = {}
        self._groups: dict[str, int] = {}

    def _write(self, name: str, table: pa.Table, *, hourly: bool) -> None:
        if name not in self._writers:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            # Continuous output channels have high cardinality. Dictionary encoding
            # is useful for the repeated case ID and other categorical metadata.
            options: dict = dict(
                compression="zstd",
                use_dictionary=[
                    f.name
                    for f in table.schema
                    if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)
                ],
            )
            if hourly:
                options["use_byte_stream_split"] = list(HourlyTargets.names)
            self._writers[name] = self.enter_context(
                pq.ParquetWriter(path, table.schema, **options)
            )
        self._writers[name].write_table(table)

    def hourly(self, model: str, cases: pd.DataFrame, prediction: np.ndarray) -> None:
        for (key, row), values in zip(cases.iterrows(), prediction, strict=True):
            name = _hourly(model, self.location, row.period, row.state_kind)
            if self._groups.get(name, 0) != row.prediction_group:
                raise ValueError(f"Unexpected output order for {key}")
            table = pa.table([[key] * len(_ENDS), _ENDS, *values.T], schema=_COLUMNS)
            self._write(name, table, hourly=True)
            self._groups[name] = int(row.prediction_group) + 1

    def add_summaries(self, model: str, frame: pd.DataFrame) -> None:
        name = _summaries(model, self.location)
        pending = self._pending.setdefault(name, [])
        pending.append(pa.Table.from_pandas(frame, preserve_index=False))
        if sum(t.num_rows for t in pending) >= 8192:
            self._write(name, pa.concat_tables(pending), hourly=False)
            pending.clear()

    def flush(self) -> None:
        for name, pending in self._pending.items():
            if pending:
                self._write(name, pa.concat_tables(pending), hourly=False)
                pending.clear()


def finish(root: Path, cases: pd.DataFrame, metadata: dict) -> None:
    """Install the completion record only after all writers close successfully."""
    cases.reset_index().to_parquet(root / "cases.parquet", compression="zstd", index=False)
    files = {
        p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": _digest(p)}
        for p in sorted(root.rglob("*.parquet"))
    }
    result = dict(schema=_SCHEMA, **metadata, files=files)
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(root / "manifest.json")


class AnnualRun:
    """Read a completed local run from a trusted manifest, without loading predictors.

    Files are checked on first access. The case index covers the entire requested
    selection, including unavailable numerical references. Treat the files as immutable.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_bytes())
        if self.manifest["schema"] != _SCHEMA:
            raise ValueError("Expected a full-year prediction run")
        self._checked: set[str] = set()
        self.cases = pd.read_parquet(self._file("cases.parquet")).set_index(
            "case_id", verify_integrity=True
        )

    def _file(self, name: str) -> Path:
        entry = self.manifest["files"].get(name)
        if entry is None:
            raise ValueError(f"Run does not include {name}")
        path = self.root / _path(name)
        if name not in self._checked:
            if path.stat().st_size != entry["bytes"] or _digest(path) != entry["sha256"]:
                raise ValueError(f"Invalid prediction file: {name}")
            self._checked.add(name)
        return path

    def _model(self, model: str) -> str:
        for name, info in self.manifest["models"].items():
            if model in (name, info["short_name"]):
                return name
        raise ValueError(f"Unknown model in this run: {model}")

    def read(self, model: str, case_id: str) -> np.ndarray:
        """Return raw float32 [8760, 7] in HourlyTargets order, local hour ends 1..8760."""
        name = self._model(model)
        if name not in self.manifest["save_hourly"]:
            raise ValueError(f"No hourly predictions retained for {model}")
        row = self.cases.loc[case_id]
        key = _hourly(name, row.construction_amy_id, row.period, row.state_kind)
        with pq.ParquetFile(self._file(key)) as file:
            table = file.read_row_group(int(row.prediction_group), use_threads=False)
        if (
            table.schema != _COLUMNS
            or table["case_id"].unique().to_pylist() != [case_id]
            or not np.array_equal(table["hour_end"].to_numpy(), _ENDS)
        ):
            raise ValueError(f"Incorrect hourly identity or time axis for {case_id}")
        values = np.column_stack([table[k].to_numpy() for k in HourlyTargets.names])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictions")
        return values

    def summaries(
        self, model: str, *, location: str | None = None, columns: list[str] | None = None
    ) -> pd.DataFrame:
        """Read selected summary columns for one model and optionally one location."""
        name = self._model(model)
        if not self.manifest["summaries"]:
            raise ValueError("No summaries requested in this run")
        ready = self.cases.loc[self.cases.status.eq("ready"), "construction_amy_id"].unique()
        if location is not None and location not in ready:
            raise ValueError("No available summaries at this location")
        paths = [
            self._file(_summaries(name, loc))
            for loc in ([location] if location is not None else ready)
        ]
        if not paths:
            raise ValueError("No selected case has a numerical reference")
        return pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)
