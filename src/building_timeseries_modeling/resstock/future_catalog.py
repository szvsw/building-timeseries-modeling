"""Receipt-bound metadata access to the published future-weather compactions.

No simulation, model parsing, feature expansion, split assignment, or weather
resampling occurs here. The original local-standard clocks and assignment slots
are preserved. Source eligibility and feature support are later admission steps.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

CATALOG_CONTRACT = "future-resstock-catalog-v1"


class PublishedFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(ge=0)


class PublicationBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    config_sha256: str
    plan_sha256: str


class CompletionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    buildings: int = Field(ge=0)
    observations: int = Field(ge=0)
    window_rows: int = Field(ge=0)
    files: tuple[PublishedFile, ...]
    binding: PublicationBinding


@dataclass
class PumaPublication:
    """Immutable receipt binding with a process-local consumed-file hash cache."""

    root: Path
    receipt: CompletionReceipt
    receipt_sha256: str
    files: dict[str, PublishedFile]
    _verified: dict[str, tuple[int, int, int, int, int]] = field(default_factory=dict)

    def path(self, name: str) -> Path:
        if name not in self.files:
            raise ValueError(f"File not promised by completion receipt: {self.root / name}")
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"Publication file escapes PUMA directory: {name}")
        return path

    def verify(self, name: str, *, content: bool = True) -> Path:
        """Missing/changed promised files fail, including those in empty branches.

        Verify size on every access and hash on first consumption or changed file
        identity/timestamps. The cache lives only with this frozen receipt object;
        it is neither a persistent trust store nor a national rehash on each read.
        """
        path = self.path(name)
        reference = self.files[name]
        stat = path.stat()  # Missing promised files must propagate as ingestion failures.
        if stat.st_size != reference.size:
            raise ValueError(f"Published file size mismatch: {path}")
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if content and self._verified.get(name) != signature:
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != reference.sha256:
                raise ValueError(f"Published file SHA256 mismatch: {path}")
            self._verified[name] = signature
        return path

    def read(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        return pq.ParquetFile(self.verify(name)).read(columns=columns).to_pandas()


class FuturePartition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)
    period: Literal["mid", "late"]
    state_kind: Literal["baseline", "upgraded"]
    track: Literal[0, 1]
    available: bool
    observations: int = Field(ge=0)
    window_rows: int = Field(ge=0)
    windows: str
    index_file: str = Field(alias="index")
    weather_monthly: str

    @property
    def leaf_id(self) -> str:
        return f"future/period={self.period}/state_kind={self.state_kind}/track={self.track}"


@dataclass
class FutureCatalog:
    """Small national partition catalog; observation indexes are consumed on demand.

    ``open`` freezes the PUMA universe from config.jobs and requires every listed
    completion receipt. It verifies partition-table hashes and optionally checks
    every promised file's size; large window hashes wait until consumption.
    This catalog describes published cases, not training eligibility or admission.
    """

    root: Path
    config_sha256: str
    namespace: str
    release: str
    publications: dict[str, PumaPublication]
    partitions: dict[tuple[str, str], FuturePartition]

    @classmethod
    def open(
        cls,
        root: Path,
        *,
        release: str = "2025.1-AMY2018",
        check_file_sizes: bool = True,
        pumas: frozenset[str] | None = None,
    ) -> FutureCatalog:
        """Verify all planned PUMAs, or explicitly requested local smoke-test partitions."""
        root = root.resolve()
        raw = (root / "config.json").read_bytes()
        config = json.loads(raw)
        if config.get("version") != "future-weather-s3-puma-v2":
            raise ValueError("Unsupported future compaction publication version")
        digest = hashlib.sha256(raw).hexdigest()
        publications: dict[str, PumaPublication] = {}
        partitions: dict[tuple[str, str], FuturePartition] = {}
        jobs = config["jobs"]
        if not jobs:
            raise ValueError("Future publication has no planned PUMAs")
        if pumas is not None:
            if not pumas or not pumas.issubset(job["puma"] for job in jobs):
                raise ValueError("Requested PUMA subset is outside the future publication")
            jobs = [job for job in jobs if job["puma"] in pumas]
        for job in sorted(jobs, key=lambda j: j["puma"]):
            puma = job["puma"]
            if (
                not isinstance(puma, str)
                or not puma
                or "/" in puma
                or "\\" in puma
                or puma in publications
            ):
                raise ValueError(f"Invalid or repeated PUMA: {puma}")
            directory = root / f"puma={puma}"
            raw_receipt = (directory / "complete.json").read_bytes()
            receipt = CompletionReceipt.model_validate_json(raw_receipt)
            if receipt.binding != PublicationBinding(
                config_sha256=digest, plan_sha256=job["plan_sha256"]
            ):
                raise ValueError(f"Receipt/config/plan binding mismatch: {puma}")
            if receipt.buildings != job["buildings"] or receipt.observations != job["observations"]:
                raise ValueError(f"Receipt/plan population mismatch: {puma}")
            files = {reference.name: reference for reference in receipt.files}
            if len(files) != len(receipt.files):
                raise ValueError(f"Duplicate receipt file: {puma}")
            publication = PumaPublication(
                directory, receipt, hashlib.sha256(raw_receipt).hexdigest(), files
            )
            for name in files:
                publication.path(name)
                if check_file_sizes:
                    publication.verify(name, content=False)
            for name in ("states.parquet", "statistics.parquet", "weather_catalog.parquet"):
                publication.path(name)
            rows = publication.read("partitions.parquet")
            expected = set(itertools.product(("mid", "late"), ("baseline", "upgraded"), (0, 1)))
            seen = set()
            observations = window_rows = 0
            for record in rows.to_dict("records"):
                partition = FuturePartition.model_validate(record)
                key = (partition.period, partition.state_kind, partition.track)
                if key in seen:
                    raise ValueError(f"Duplicate future branch: {puma}/{partition.leaf_id}")
                seen.add(key)
                prefix = partition.leaf_id.removeprefix("future/")
                for name, suffix in (
                    (partition.windows, "windows.parquet"),
                    (partition.index_file, "index.parquet"),
                    (partition.weather_monthly, "weather_monthly.parquet"),
                ):
                    if name != f"{prefix}/{suffix}":
                        raise ValueError(f"Misbound partition locator: {puma}/{name}")
                    publication.path(name)
                if (
                    partition.available != (partition.observations > 0)
                    or partition.window_rows != 768 * partition.observations
                ):
                    raise ValueError(f"Inconsistent branch counts: {puma}/{partition.leaf_id}")
                observations += partition.observations
                window_rows += partition.window_rows
                partitions[puma, partition.leaf_id] = partition
            if (
                seen != expected
                or observations != receipt.observations
                or window_rows != receipt.window_rows
            ):
                raise ValueError(f"Incomplete branch accounting: {puma}")
            publications[puma] = publication
        return cls(root, digest, f"{release}:future:{digest}", release, publications, partitions)

    def table(self) -> pd.DataFrame:
        records = []
        for (puma, leaf), partition in self.partitions.items():
            records.append(
                {
                    "puma": puma,
                    "leaf_id": leaf,
                    "receipt_sha256": self.publications[puma].receipt_sha256,
                    **partition.model_dump(by_alias=True),
                }
            )
        return pd.DataFrame(records)

    def buildings(self) -> pd.DataFrame:
        """Verify and reconcile shared state indexes into unique published buildings.

        This reads small state tables, never windows or result archives. State
        variants must agree on construction weather and clocks. All recorded
        buildings survive here, including those later excluded by support policy.
        """
        frames = []
        columns = ["bldg_id", "construction_weather_id", "utc_offset_hours", "dst_enabled"]
        for puma, publication in self.publications.items():
            rows = publication.read("states.parquet", columns).drop_duplicates()
            if (
                rows.isna().to_numpy().any()
                or rows.bldg_id.duplicated().any()
                or len(rows) != publication.receipt.buildings
            ):
                raise ValueError(f"Inconsistent whole-building state references: {puma}")
            frames.append(rows.assign(puma=puma))
        result = pd.concat(frames, ignore_index=True)
        if result.bldg_id.duplicated().any():
            raise ValueError("Future building appears in multiple PUMAs")
        return result.sort_values("bldg_id").reset_index(drop=True)

    def read_observations(self, puma: str, leaf_id: str) -> pd.DataFrame:
        """Read actual native cases and bind state, activity and construction facts.

        Legacy roles remain provenance columns. No new roles are inferred. Dense
        source row offsets accelerate access but never define durable identity.
        Activity IDs bind the published annual-statistics file plus state; full
        schedule-content equivalence is not claimed by that conservative binding.
        """
        partition = self.partitions[puma, leaf_id]
        publication = self.publications[puma]
        rows = publication.read(partition.index_file)
        required = [
            "observation_id",
            "observation_key",
            "bldg_id",
            "upgrade",
            "operating_weather_id",
            "construction_weather_id",
            "pair_id",
            "period",
            "state_kind",
            "track",
            "row_start",
            "row_count",
            "window_file",
        ]
        if not set(required).issubset(rows.columns) or rows[required].isna().to_numpy().any():
            raise ValueError(f"Incomplete observation identities: {puma}/{leaf_id}")
        if (
            len(rows) != partition.observations
            or rows.observation_id.duplicated().any()
            or rows.observation_key.duplicated().any()
            or rows.bldg_id.duplicated().any()
        ):
            raise ValueError(f"Conflicting observation membership: {puma}/{leaf_id}")
        if not (
            rows.period.eq(partition.period).all()
            and rows.state_kind.eq(partition.state_kind).all()
            and rows.track.eq(partition.track).all()
            and rows.window_file.eq(partition.windows).all()
            and rows.row_count.eq(768).all()
            and np.array_equal(rows.row_start.to_numpy(), np.arange(len(rows)) * 768)
        ):
            raise ValueError(f"Misbound observation rows: {puma}/{leaf_id}")
        if not (
            rows.upgrade.eq(0)
            if partition.state_kind == "baseline"
            else rows.upgrade.between(1, 32)
        ).all():
            raise ValueError(f"Unexpected upgrade in future branch: {puma}/{leaf_id}")
        states = publication.read("states.parquet")
        statistics = publication.read("statistics.parquet", ["bldg_id", "upgrade"])
        state_columns = [
            "bldg_id",
            "upgrade",
            "physical_state_hash",
            "construction_weather_id",
            "utc_offset_hours",
            "dst_enabled",
        ]
        if (
            not set(state_columns).issubset(states.columns)
            or states[state_columns].isna().to_numpy().any()
            or states.duplicated(["bldg_id", "upgrade"]).any()
            or statistics.duplicated(["bldg_id", "upgrade"]).any()
        ):
            raise ValueError(f"Invalid state/activity bindings: {puma}")
        selected = rows.merge(
            states[state_columns],
            on=["bldg_id", "upgrade"],
            how="left",
            validate="many_to_one",
            suffixes=("", "_state"),
        )
        selected = selected.merge(
            statistics.assign(activity_present=True),
            on=["bldg_id", "upgrade"],
            how="left",
            validate="many_to_one",
        )
        if (
            selected[state_columns].isna().to_numpy().any()
            or selected.activity_present.isna().any()
            or not selected.construction_weather_id.eq(selected.construction_weather_id_state).all()
        ):
            raise ValueError(f"Missing or conflicting state/activity references: {puma}/{leaf_id}")
        selected = selected.drop(columns=["construction_weather_id_state", "activity_present"])
        selected = selected.rename(
            columns={
                name: f"legacy_{name}"
                for name in ("role", "source_role", "split", "training_split")
            }
        )
        selected["source_namespace"] = self.namespace
        selected["puma"] = puma
        selected["leaf_id"] = leaf_id
        selected["building_id"] = selected.bldg_id
        # Source inclusion is separate from feature support; future files contain EVs.
        selected["upgrade_id_allowed"] = ~selected.upgrade.between(19, 23)
        selected["upgrade_exclusion_reason"] = pd.Series(
            pd.NA, index=selected.index, dtype="string"
        ).mask(~selected.upgrade_id_allowed, "ev_upgrade")
        selected["building_key"] = self.release + ":" + selected.bldg_id.astype(str)
        selected["observation_uid"] = self.namespace + ":" + selected.observation_id
        state_key = selected.building_key + ":upgrade=" + selected.upgrade.astype(str)
        selected["physical_state_id"] = state_key + ":" + selected.physical_state_hash
        selected["activity_realization_id"] = (
            state_key + ":statistics=" + publication.files["statistics.parquet"].sha256
        )
        selected["clock"] = "2018-local-standard-interval-ending-15min"
        return cast(pd.DataFrame, selected)
