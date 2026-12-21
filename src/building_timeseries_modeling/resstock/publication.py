"""Resolve local published baseline/upgrade metadata into selected building facts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from .static_resolution import resolve_selected_rows
from .static_state import _source


@dataclass(frozen=True)
class SelectedRows:
    """Resolved rows and their positions in the requested building-ID vector.

    ``omitted`` counts unavailable source rows by reason. Returned rows retain
    request order; missing or inapplicable states are never replaced by baseline.
    """

    rows: pd.DataFrame
    positions: NDArray[np.int64]
    omitted: dict[str, int]


def exclude_ev_pv(selected: SelectedRows) -> SelectedRows:
    """Optional eligibility policy retaining confirmed non-EV/non-PV states.

    This policy is explicit and separate from publication resolution. Unknown
    ownership is excluded as unknown, rather than interpreted as absence.
    """
    if selected.rows.empty:
        return selected
    ev, ev_status = _source(selected.rows, "in.electric_vehicle_ownership")
    pv, pv_status = _source(selected.rows, "in.has_pv")
    known = ev_status.eq(0) & pv_status.eq(0) & ev.isin(["Yes", "No"]) & pv.isin(["Yes", "No"])
    has_ev, has_pv = ev.eq("Yes").fillna(False), pv.eq("Yes").fillna(False)
    keep = (known & ~has_ev & ~has_pv).to_numpy(dtype=bool)
    omitted = dict(selected.omitted)
    omitted.update(
        ev_or_pv_states=int((has_ev | has_pv).sum()),
        ev_states=int(has_ev.sum()),
        pv_states=int(has_pv.sum()),
        unknown_ev_pv_states=int((~known).sum()),
    )
    return SelectedRows(
        selected.rows.loc[keep].reset_index(drop=True), selected.positions[keep], omitted
    )


class PublishedMetadata:
    """Bounded reader for local publication Parquet files, keyed by upgrade ID.

    Supply ``{0: baseline_path, 1: upgrade_path, ...}``. The baseline and at most
    one selected upgrade projection remain in host memory. Group requests by
    upgrade to avoid repeated reads. No remote downloads or device work occur.
    """

    def __init__(self, paths: Mapping[int, Path]):
        if any(
            isinstance(upgrade, bool) or not isinstance(upgrade, int) or upgrade < 0
            for upgrade in paths
        ):
            raise ValueError("Publication keys must be nonnegative integer upgrade IDs")
        if 0 not in paths:
            raise ValueError("Publication paths must include baseline upgrade 0")
        self.paths = {upgrade: Path(path) for upgrade, path in paths.items()}
        columns: set[str] = set()
        for upgrade, path in self.paths.items():
            names = pq.ParquetFile(path).schema_arrow.names
            required = {"bldg_id", "completed_status"}
            if upgrade:
                required.add("applicability")
            if missing := required.difference(names):
                raise ValueError(f"Upgrade {upgrade} lacks publication columns: {sorted(missing)}")
            for name in names:
                if name.startswith("in."):
                    columns.add(name)
                elif name.startswith("upgrade."):
                    columns.add("in." + name.removeprefix("upgrade."))
        self.canonical_columns = tuple(sorted(columns))
        self._baseline, self._baseline_lookup = self._read(0)
        self._selected_upgrade = 0
        self._selected = self._baseline
        self._selected_lookup = self._baseline_lookup

    @staticmethod
    def cached_paths(root: Path) -> dict[int, Path]:
        """Discover local ``*/receipt.json`` + ``data.parquet`` projections.

        Accept either a cache root containing ``projections/`` or the projections
        directory itself. For duplicate upgrade projections, prefer the widest
        schema, breaking ties by sorted receipt path. No source files are changed.
        """
        root = Path(root)
        if (root / "projections").is_dir():
            root = root / "projections"
        candidates: dict[int, tuple[int, Path]] = {}
        for receipt in sorted(root.glob("*/receipt.json")):
            record = json.loads(receipt.read_text(encoding="utf-8"))
            upgrade = record.get("upgrade")
            path = receipt.with_name("data.parquet")
            if isinstance(upgrade, bool) or not isinstance(upgrade, int) or not path.is_file():
                continue
            columns = pq.ParquetFile(path).schema_arrow.names
            if not {"bldg_id", "completed_status", "applicability"}.issubset(columns):
                continue
            score = len(columns)
            if upgrade not in candidates or score > candidates[upgrade][0]:
                candidates[upgrade] = (score, path)
        if 0 not in candidates:
            raise FileNotFoundError(f"No local baseline source projection under {root}")
        return {upgrade: item[1] for upgrade, item in candidates.items()}

    @classmethod
    def from_cache(cls, root: Path) -> PublishedMetadata:
        """Open selected-state metadata from the recorded local projections."""
        return cls(cls.cached_paths(root))

    def _read(self, upgrade: int) -> tuple[pa.Table, NDArray[np.int32]]:
        if upgrade not in self.paths:
            raise FileNotFoundError(f"No local publication for upgrade {upgrade}")
        source = pq.ParquetFile(self.paths[upgrade])
        columns = [
            name
            for name in source.schema_arrow.names
            if name in {"bldg_id", "upgrade", "completed_status", "applicability"}
            or name.startswith(("in.", "upgrade.", "out.params.", "out.capacity."))
        ]
        table = source.read(columns=columns, use_threads=False)
        ids = table["bldg_id"].to_numpy()
        if ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids) or (ids < 0).any():
            raise ValueError(f"Source upgrade {upgrade} requires unique nonnegative integer IDs")
        ids = ids.astype(np.int64)
        lookup = np.full(int(ids.max()) + 1 if len(ids) else 0, -1, dtype=np.int32)
        lookup[ids] = np.arange(len(ids), dtype=np.int32)
        return table, lookup

    @property
    def resident_host_bytes(self) -> int:
        """Retained Arrow payload and ID lookup bytes (excluding Python overhead)."""
        selected = 0 if self._selected is self._baseline else self._selected.nbytes
        return (
            self._baseline.nbytes
            + selected
            + self._baseline_lookup.nbytes
            + (
                0
                if self._selected_lookup is self._baseline_lookup
                else self._selected_lookup.nbytes
            )
        )

    def resolve(self, upgrade: int, building_ids: Sequence[int] | NDArray) -> SelectedRows:
        """Resolve successful/applicable states in the caller's requested order."""
        ids = np.asarray(building_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("Requested building IDs must be a unique nonnegative integer vector")
        ids = ids.astype(np.int64)
        if (ids < 0).any() or len(np.unique(ids)) != len(ids):
            raise ValueError("Requested building IDs must be a unique nonnegative integer vector")
        if upgrade not in self.paths:
            raise FileNotFoundError(f"No local publication for upgrade {upgrade}")
        if upgrade != self._selected_upgrade:
            self._selected = self._baseline
            self._selected_lookup = self._baseline_lookup
            self._selected_upgrade = 0
            if upgrade:
                self._selected, self._selected_lookup = self._read(upgrade)
            self._selected_upgrade = upgrade
        lookup = self._selected_lookup
        present = ids < len(lookup)
        offsets = np.full(len(ids), -1, dtype=np.int32)
        offsets[present] = lookup[ids[present]]
        positions = np.flatnonzero(offsets >= 0).astype(np.int64)
        selected = self._selected.take(pa.array(offsets[positions])).to_pandas()
        successful = selected.completed_status.eq("Success").fillna(False).to_numpy(dtype=bool)
        applicable = (
            selected.applicability.eq(True).fillna(False).to_numpy(dtype=bool)
            if upgrade
            else np.ones(len(selected), dtype=bool)
        )
        keep = successful & applicable
        omitted = {
            "missing_metadata": int((offsets < 0).sum()),
            "unsuccessful": int((~successful).sum()),
            "inapplicable": int((successful & ~applicable).sum()),
        }
        selected = selected.loc[keep].reset_index(drop=True)
        positions = positions[keep]
        if selected.empty:
            return SelectedRows(selected, positions, omitted)
        base_ids = ids[positions]
        if (base_ids >= len(self._baseline_lookup)).any():
            raise ValueError("Selected state has no baseline metadata")
        base_offsets = self._baseline_lookup[base_ids]
        if (base_offsets < 0).any():
            raise ValueError("Selected state has no baseline metadata")
        baseline = self._baseline.take(pa.array(base_offsets)).to_pandas()
        canonical = resolve_selected_rows(baseline, selected, upgrade=upgrade)
        flex = "upgrade.demand_flexibility_hvac"
        if flex in selected:
            canonical[flex] = selected[flex].to_numpy()
        return SelectedRows(canonical, positions, omitted)
