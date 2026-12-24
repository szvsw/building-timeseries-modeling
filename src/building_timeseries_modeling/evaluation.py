"""Select recorded dwelling-years and read verified hourly EnergyPlus targets."""

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .releases import Release, open_release

_HOURS = 8760
_NAMES = (
    "net_electricity",
    "delivered_heating",
    "delivered_cooling",
    "indoor_temperature",
    "natural_gas",
    "propane",
    "fuel_oil",
)
_FIELDS = [pa.field("case_id", pa.string()), pa.field("hour_end", pa.int16())]
for _name in _NAMES:
    _FIELDS.extend([pa.field(_name, pa.float32()), pa.field("valid_" + _name, pa.bool_())])
_SCHEMA = pa.schema(_FIELDS)


@dataclass(frozen=True, eq=False)
class HourlyTargets:
    """A local standard year. Each target array has shape [8760, 7] in names order.

    Hour 1 ends at 01:00 on January 1. Power is the mean over the preceding hour,
    with thermal kW for delivered heating and cooling. Invalid raw targets are NaN.
    Only audited whole-year AMY thermal gaps can change in the derived view.
    """

    names: ClassVar = _NAMES
    units: ClassVar = ("kW", "kW", "kW", "degC", "kW", "kW", "kW")
    case_id: str
    hour_end: np.ndarray
    raw: np.ndarray
    raw_valid: np.ndarray
    inferred_zero: np.ndarray

    @property
    def values(self) -> np.ndarray:
        """Return physical targets including evidence-backed zeros."""
        return np.where(self.inferred_zero, np.float32(0), self.raw)

    @property
    def valid(self) -> np.ndarray:
        """Validity under the derived interpretation, independent of scoring policy."""
        return self.raw_valid | self.inferred_zero


def _check_index(release: Release, cases: pd.DataFrame, thermal: pd.DataFrame) -> None:
    ready = cases.status.eq("ready")
    keys = ["file", "row_group"]
    if (
        cases.index.hasnans
        or cases.status.isna().any()
        or cases.loc[~ready, keys].notna().to_numpy().any()
        or cases.loc[ready, keys].isna().to_numpy().any()
        or cases.loc[ready, keys].duplicated().any()
        or not pd.api.types.is_integer_dtype(cases.row_group.dtype)
        or cases.loc[ready, "row_group"].lt(0).any()
    ):
        raise ValueError("Invalid case identities, availability or row-group addresses")
    fields = ["file", "construction_amy_id", "period", "state_kind"]
    parts = cases.loc[ready, fields].drop_duplicates()
    expected = {(f.path, *f.partition) for f in release.files if f.partition is not None}
    if not set(parts.itertuples(index=False, name=None)) <= expected:
        raise ValueError("Case index disagrees with the hourly partitions")

    # An audit applies to exactly one current state, source and thermal channel.
    current = cases.loc[ready & cases.period.eq("current")]
    identity = ["state_key", "source_sha256", "physical_state_hash"]
    if (
        thermal.duplicated(["case_id", "channel"]).any()
        or not thermal.zero_supported.isin([True]).all()
        or not thermal.channel.isin(["heating", "cooling"]).all()
        or not thermal.case_id.isin(current.index).all()
        or thermal[identity].isna().to_numpy().any()
        or not np.array_equal(
            current.loc[thermal.case_id, identity].to_numpy(), thermal[identity].to_numpy()
        )
    ):
        raise ValueError("Invalid or unmatched thermal evidence")
    for channel in ("heating", "cooling"):
        ids = thermal.loc[thermal.channel.eq(channel), "case_id"]
        flag = cases["infer_" + channel]
        if flag.isna().to_numpy().any() or not np.array_equal(flag, cases.index.isin(ids)):
            raise ValueError(f"Inferred {channel} flags disagree with thermal evidence")


def _decode(table: pa.Table, case_id: str, row: pd.Series) -> HourlyTargets:
    if (
        table.schema != _SCHEMA
        or len(table) != _HOURS
        or any(c.null_count for c in table.columns)
        or table["case_id"].unique().to_pylist() != [case_id]
    ):
        raise ValueError(f"Incorrect hourly schema, length or identity for {case_id}")
    ends = table["hour_end"].to_numpy()
    if not np.array_equal(ends, np.arange(1, _HOURS + 1)):
        raise ValueError(f"Invalid hour ends for {case_id}")
    raw = np.column_stack([table[name].to_numpy() for name in _NAMES])
    valid = np.column_stack([table["valid_" + name].to_numpy() for name in _NAMES])
    if np.isinf(raw).any() or not np.array_equal(valid, np.isfinite(raw)):
        raise ValueError(f"Invalid target values or masks for {case_id}")
    missing = dict(zip(_NAMES, (~valid).sum(axis=0).tolist(), strict=True))
    if missing != json.loads(row.invalid_hours):
        raise ValueError(f"Target availability changed for {case_id}")

    # Reproduce the per-year digest independently of Parquet encoding and NaN payload.
    digest = hashlib.sha256(case_id.encode())
    digest.update(ends.astype("<i2", copy=False))
    for column, mask in zip(raw.T, valid.T, strict=True):
        values = column.astype("<f4")
        values[~mask] = np.nan
        digest.update(values)
        digest.update(mask.astype(np.uint8))
    if digest.hexdigest() != row.hourly_sha256:
        raise ValueError(f"Hourly digest mismatch for {case_id}")
    inferred = np.zeros_like(valid)
    inferred[:, 1:3] = row.infer_heating, row.infer_cooling
    if (inferred & valid).any():
        raise ValueError(f"Audited thermal series contains valid hours for {case_id}")
    return HourlyTargets(case_id, ends, raw, valid, inferred)


class References:
    """Read a pinned full-year reference release without models or upstream inputs.

    Opening fetches the metadata only. Inspect cases (indexed by case_id), states,
    weather, thermal and quality as pandas tables. Treat them as read-only.
    """

    @classmethod
    def open(
        cls,
        source: str | Path,
        *,
        sha256: str | None = None,
        cache: Path | None = None,
        offline: bool = False,
    ) -> "References":
        """Use a registered release name or a manifest path or URI with a trusted SHA-256."""
        return cls(open_release(source, sha256=sha256, cache=cache, offline=offline))

    def __init__(self, release: Release):
        metadata = release.select(metadata_only=True)
        tables = {"cases", "states", "weather", "thermal", "quality"}
        missing = {f"{name}.parquet" for name in tables} - {f.path for f in metadata.files}
        if missing:
            raise ValueError(f"Missing reference metadata: {sorted(missing)}")
        root = metadata.fetch()

        def read(name: str) -> pd.DataFrame:
            return pd.read_parquet(root / f"{name}.parquet", dtype_backend="pyarrow")

        self.cases = read("cases").set_index("case_id", verify_integrity=True)
        self.states = read("states")
        self.weather = read("weather")
        self.thermal = read("thermal")
        self.quality = read("quality")
        _check_index(release, self.cases, self.thermal)
        # Keep validated addresses and zero authorizations independent of user table edits.
        self._rows = self.cases[
            [
                "file",
                "row_group",
                "status",
                "invalid_hours",
                "hourly_sha256",
                "infer_heating",
                "infer_cooling",
            ]
        ].copy()
        self.release = release
        self._partitions: dict[str, Path] = {}

    def select(
        self,
        *,
        location: str | None = None,
        climate_zone: str | None = None,
        period: str | None = None,
        state: str | None = None,
        upgrade: int | None = None,
        building_id: int | None = None,
        ready_only: bool = False,
    ) -> list[str]:
        """Return IDs in release order matching all supplied filters.

        Location is the historical construction AMY. Period selects current, mid
        or late. State selects baseline or upgraded. Upgrade 0 is baseline.
        Unavailable assignments remain visible unless ready_only is true.
        """
        filters = {
            "construction_amy_id": location,
            "climate_zone": climate_zone,
            "period": period,
            "state_kind": state,
            "upgrade": upgrade,
            "building_id": building_id,
            "status": "ready" if ready_only else None,
        }
        selected = np.ones(len(self.cases), dtype=bool)
        for name, value in filters.items():
            if value is not None:
                selected &= self.cases[name].eq(value).to_numpy(dtype=bool, na_value=False)
        return self.cases.index[selected].tolist()

    def read(self, case_id: str) -> HourlyTargets:
        """Read one row group. Unknown IDs raise KeyError, unavailable cases raise ValueError.

        Verify the containing partition on first access, then each requested
        dwelling-year against its own checksum on every read.
        """
        with self.reader() as read:
            return read(case_id)

    @contextmanager
    def reader(self) -> Iterator[Callable[[str], HourlyTargets]]:
        """Reuse open Parquet footers for repeated reads within one location.

        Use the returned callable within the context, on a single thread. Files
        open on demand and close together. Every row retains its checksum check.
        """
        with ExitStack() as stack:
            opened: dict[str, pq.ParquetFile] = {}

            def read(case_id: str) -> HourlyTargets:
                row = self._rows.loc[case_id]
                if row.status != "ready":
                    raise ValueError(f"{case_id} is {row.status}")
                path = row.file
                if path not in self._partitions:
                    root = self.release.select(paths=[path]).fetch()
                    self._partitions[path] = root / path
                if path not in opened:
                    opened[path] = stack.enter_context(pq.ParquetFile(self._partitions[path]))
                partition = opened[path]
                if row.row_group >= partition.num_row_groups:
                    raise ValueError(f"Missing row group for {case_id}")
                table = partition.read_row_group(int(row.row_group), use_threads=False)
                return _decode(table, case_id, row)

            yield read
