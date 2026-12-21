"""Resident Torch draws, compiled exact conditioning, and explicit rejection fallback."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, overload

import pandas as pd
import torch
from torch import Tensor

from ..encoding import CategorySpec, category_tables
from .artifacts import SamplerProvenance, load_sampler, save_sampler
from .conditioning import ConditioningReport, ConditioningSizeExceeded, ancestors, compile_condition
from .inventory import InventorySampler
from .tables import CompiledTable, ProbabilityTable, compile_table, source_name

if TYPE_CHECKING:
    from ...inference.buildings import Buildings
    from ...inference.weather import Weather

type Evidence = Mapping[str, str | int | Sequence[str | int]]


@dataclass(frozen=True)
class Categorical:
    """An independent distribution over ResStock labels, given as relative weights."""

    weights: Mapping[str, float]


@dataclass(frozen=True)
class SampleBatch:
    """``codes[sample, characteristic]`` int64 on the sampler device.

    Columns align exactly with ``categories``. Codes follow CategorySpec: 0 is
    unknown, 1 is not applicable, and 2+i is category i. Complete draws contain only
    2+i. These are source-option codes, not all of StaticLayout's derived fields.

    Inventory draws preserve the original building index once. The rows of
    ``codes`` repeat that order for each trial, starting at trial zero.
    """

    codes: Tensor
    categories: tuple[CategorySpec, ...]
    building_ids: pd.Index | None = None
    trials: int | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.categories)

    def column(self, name: str) -> Tensor:
        return self.codes[:, self.names.index(source_name(name))]

    def to_frame(self) -> pd.DataFrame:
        """Decode labels on CPU, indexing inventory rows by (trial, building)."""
        codes = self.codes.cpu().numpy()
        index = None
        if self.building_ids is not None and self.trials is not None:
            index = pd.MultiIndex.from_product(
                [range(self.trials), self.building_ids], names=["trial", "building"]
            )
        return pd.DataFrame(
            {
                spec.name: pd.Categorical.from_codes(codes[:, i] - 2, categories=spec.categories)
                for i, spec in enumerate(self.categories)
            },
            index=index,
        )

    def prepare(self, weather: Weather) -> Buildings:
        """Prepare sampled homes for inference using the supplied reference weather."""
        from ...inference.buildings import Buildings

        return Buildings.from_samples(self, weather)


@dataclass(frozen=True)
class SamplingReport:
    requested: int
    proposed: int
    accepted: int
    returned: int
    evidence_nodes: tuple[str, ...]

    @property
    def shortfall(self) -> int:
        return self.requested - self.returned


@dataclass(frozen=True)
class ConditionalSamples:
    samples: SampleBatch
    report: SamplingReport


class SamplingBudgetExceeded(RuntimeError):
    """No relaxed conditions or duplicate fills; partial IID draws are available."""

    def __init__(self, result: ConditionalSamples):
        self.result = result
        super().__init__(
            f"Accepted {result.report.returned}/{result.report.requested} samples within "
            f"{result.report.proposed} candidates; evidence may be rare or impossible"
        )


class Sampler:
    """Compile once, draw IID rows repeatedly on CPU or CUDA.

    Python loops traverse characteristics and bounded batches, never individual
    samples. CPU table parsing/compilation is separate from tensor-only drawing.
    Use a device-matched torch.Generator to own random state explicitly. The same
    seed, device, call sequence, and Torch version reproduce draws; changing batch
    size/device is not promised to reproduce the same rows. This is Monte Carlo,
    not ResStock's finite-population quota allocation algorithm.
    """

    # A specialized population can require evidence while keeping its original
    # tables available for prior replacement before conditioning.
    _required: ClassVar[Mapping[str, str]] = {}

    def __init__(
        self,
        tables: Sequence[ProbabilityTable],
        *,
        vocabularies: Mapping[str, Sequence[str]],
        device: str | torch.device = "cpu",
    ):
        vocabulary = {
            source_name(name): CategorySpec(name=source_name(name), categories=tuple(labels))
            for name, labels in vocabularies.items()
        }
        if len(vocabulary) != len(vocabularies):
            raise ValueError("Duplicate canonical vocabulary names")
        definitions = {source_name(table.name): table for table in tables}
        if not definitions or len(definitions) != len(tables):
            raise ValueError("Provide nonempty, uniquely named tables")
        if set(definitions) - vocabulary.keys():
            raise ValueError(
                f"Missing canonical vocabularies: {set(definitions) - vocabulary.keys()}"
            )
        compiled: dict[str, CompiledTable] = {}
        pending = dict(definitions)
        while pending:
            ready = next(
                (
                    name
                    for name, table in pending.items()
                    if {source_name(p) for p in table.dependencies} <= compiled.keys()
                ),
                None,
            )
            if ready is None:
                raise ValueError(f"Missing or cyclic table dependencies: {tuple(pending)}")
            compiled[ready] = compile_table(pending.pop(ready), vocabulary).to(device)
        self._tables = compiled
        self.categories = tuple(vocabulary[name] for name in compiled)
        self.device = next(iter(compiled.values())).keys.device
        self.conditioning: ConditioningReport | None = None
        self.provenance: SamplerProvenance | None = None

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        *,
        options: Path,
        overrides: Sequence[ProbabilityTable] = (),
        device: str | torch.device = "cpu",
    ) -> Sampler:
        """Read local housing_characteristics/*.tsv and an options_lookup.tsv.

        No implicit download, source edits, population exclusions, or geography
        restriction. Replacements may change weights, options, and dependencies,
        but all labels must belong to the supplied canonical option vocabulary.
        """
        paths = sorted(Path(directory).glob("*.tsv"))
        tables = {source_name(p.stem): ProbabilityTable.read(p) for p in paths}
        if len(tables) != len(paths):
            raise ValueError("Duplicate canonical table names in the directory")
        replacements = {source_name(table.name): table for table in overrides}
        if len(replacements) != len(overrides) or set(replacements) - tables.keys():
            raise ValueError("Overrides must have unique names present in the source directory")
        tables.update(replacements)
        result = cls(list(tables.values()), vocabularies=category_tables(options), device=device)
        result.provenance = SamplerProvenance(
            source_sha256={
                **{
                    f"housing_characteristics/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in paths
                },
                "options_lookup.tsv": hashlib.sha256(Path(options).read_bytes()).hexdigest(),
            },
            overrides=tuple(replacements),
        )
        return result

    def save(self, path: Path) -> None:
        """Save lossless compiled tables, canonical codes, provenance and conditioning.

        Works for national, customized and conditioned samplers, including CUDA
        samplers. Writes portable CPU buffers atomically; no RNG state is stored.
        Treat the resulting file as an explicit immutable model snapshot.
        """
        save_sampler(path, self)

    @classmethod
    def load(
        cls, path: Path | str, *, device: str | torch.device = "cpu", mmap: bool = True
    ) -> Sampler:
        """Load from a local artifact or named release without parsing source TSVs.

        Uses weights_only=True. CPU buffers are memory-mapped by default; keep
        that file unchanged while in use. mmap=False loads independent storage.
        CUDA loads validate on CPU then transfer. Source files are not required
        or checked for changes; rebuild/save explicitly after changing the model.
        """
        from ...assets import resolve_asset

        return load_sampler(resolve_asset(path), device=device, mmap=mmap, sampler_type=cls)

    @property
    def resident_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for table in self._tables.values()
            for t in (table.keys, table.offsets, table.cdf, table.options)
        )

    def to(self, device: str | torch.device) -> Sampler:
        """Move tables without parsing again; same-device storage may be shared."""
        result = object.__new__(type(self))
        result._tables = {name: table.to(device) for name, table in self._tables.items()}
        result.categories = self.categories
        result.device = next(iter(result._tables.values())).keys.device
        result.conditioning = self.conditioning
        result.provenance = self.provenance
        return result

    def with_priors(self, priors: Mapping[str, Categorical]) -> Sampler:
        """Return a new population with independent priors, before conditioning.

        Each prior replaces the named characteristic's entire conditional table.
        This removes its dependencies but leaves downstream tables unchanged.
        Use coherent options for which those tables have support.
        """
        if self.conditioning is not None:
            raise ValueError("Set priors before conditioning the sampler")
        vocabulary = {spec.name: spec for spec in self.categories}
        replacements: dict[str, CompiledTable] = {}
        for raw_name, prior in priors.items():
            name = source_name(raw_name)
            if name not in vocabulary or name in replacements:
                raise ValueError(f"Unknown or duplicate prior field: {raw_name}")
            if not isinstance(prior, Categorical):
                raise TypeError(f"Expected a Categorical prior for {raw_name}")
            table = ProbabilityTable.independent(name, prior.weights)
            replacements[name] = compile_table(table, vocabulary).to(self.device)
        # Independent tables remove incoming edges, so the existing order stays valid.
        result = self.to(self.device)
        result._tables.update(replacements)
        if self.provenance is not None:
            overrides = tuple(dict.fromkeys((*self.provenance.overrides, *replacements)))
            result.provenance = self.provenance.model_copy(update={"overrides": overrides})
        return result

    def _generator(
        self, generator: torch.Generator | None, seed: int | None = None
    ) -> torch.Generator:
        if seed is not None:
            if generator is not None:
                raise ValueError("Provide either seed or generator")
            if type(seed) is not int or not 0 <= seed < 2**64:
                raise ValueError("seed must be an unsigned 64-bit integer")
            return torch.Generator(device=self.device).manual_seed(seed)
        if generator is None:
            generator = torch.Generator(device=self.device)
            generator.seed()
        if generator.device != self.device:
            raise ValueError(f"Generator must be on {self.device}")
        return generator

    def _complete(
        self, codes: dict[str, Tensor], rows: int, generator: torch.Generator
    ) -> SampleBatch:
        for name, table in self._tables.items():
            if name not in codes:
                codes[name] = table.draw(codes, rows, generator)
        return SampleBatch(
            torch.stack([codes[s.name] + 2 for s in self.categories], dim=1), self.categories
        )

    def sample(
        self,
        rows: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        batch_size: int = 65_536,
    ) -> SampleBatch:
        """Draw a complete resident output; use batches() when outputs exceed memory."""
        batches = self.batches(rows, seed=seed, generator=generator, batch_size=batch_size)
        first = next(batches)
        if len(first.codes) == rows:
            return first
        codes = first.codes.new_empty((rows, len(self.categories)))
        offset = len(first.codes)
        codes[:offset] = first.codes
        del first
        for batch in batches:
            stop = offset + len(batch.codes)
            codes[offset:stop] = batch.codes
            offset = stop
        return SampleBatch(codes, self.categories)

    def batches(
        self,
        rows: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
        batch_size: int = 65_536,
    ) -> Iterator[SampleBatch]:
        """Stream complete samples; temporary work is bounded by batch_size."""
        if rows <= 0 or batch_size <= 0:
            raise ValueError("rows and batch_size must be positive")
        generator = self._generator(generator, seed)
        pending = self._needs_filter()
        for start in range(0, rows, batch_size):
            count = min(batch_size, rows - start)
            if pending:
                yield self.rejection_sample(
                    count,
                    {},
                    generator=generator,
                    batch_size=min(batch_size, count * 2),
                    max_candidates=max(4096, 16 * count),
                ).samples
            else:
                with torch.no_grad():
                    batch = self._complete({}, count, generator)
                yield batch

    def _needs_filter(self) -> bool:
        """Skip rejection when exact conditioning already fixed the required labels."""
        if not self._required:
            return False
        for name, (code,) in self._evidence({}).items():
            table = self._tables[name]
            if table.parents or table.options.numel() != 1 or table.options.item() != code:
                return True
        return False

    def _evidence(self, known: Evidence) -> dict[str, tuple[int, ...]]:
        specs = {spec.name: spec for spec in self.categories}
        allowed: dict[str, tuple[int, ...]] = {}
        for raw_name, value in known.items():
            name = source_name(raw_name)
            if name not in specs or name in allowed:
                raise ValueError(f"Unknown or duplicate evidence field: {raw_name}")
            labels = specs[name].categories
            if not isinstance(value, (int, Iterable)):
                raise ValueError(f"Invalid evidence option/code {value!r} for {name}")
            values = (value,) if isinstance(value, (str, int)) else tuple(value)
            indices = []
            for item in values:
                if isinstance(item, str) and item in labels:
                    indices.append(labels.index(item))
                elif type(item) is int and 2 <= item < len(labels) + 2:
                    indices.append(item - 2)
                else:
                    raise ValueError(f"Invalid evidence option/code {item!r} for {name}")
            if not indices:
                raise ValueError(f"Empty evidence set: {name}")
            allowed[name] = tuple(sorted(set(indices)))
        for name, label in self._required.items():
            if name not in specs:
                continue
            code = specs[name].categories.index(label)
            if name in allowed and allowed[name] != (code,):
                raise ValueError(f'The paper models require "{label}" for {name}')
            allowed[name] = (code,)
        return allowed

    @overload
    def condition(
        self,
        known: Evidence,
        *,
        max_factor_entries: int = 2_000_000,
        max_total_entries: int = 5_000_000,
    ) -> Sampler: ...

    @overload
    def condition(
        self,
        known: pd.DataFrame,
        *,
        max_factor_entries: int = 2_000_000,
        max_total_entries: int = 5_000_000,
    ) -> InventorySampler: ...

    def condition(
        self,
        known: Evidence | pd.DataFrame,
        *,
        max_factor_entries: int = 2_000_000,
        max_total_entries: int = 5_000_000,
    ) -> Sampler | InventorySampler:
        """Condition a population on known characteristics or a building inventory.

        A mapping compiles a reusable posterior and stores its compilation report
        in ``result.conditioning``. Integers are canonical codes. Use strings
        for literal option labels, including "3" for three occupants.
        A DataFrame supplies one row per building with string labels or nulls.
        Rows with the same observed fields share conditional tables. Retain
        them with inventory.compile() for repeated sampling.

        CPU sparse variable elimination propagates evidence through ancestors,
        including deterministic geographic mappings. Compilation is bounded by
        factor and cumulative retained entry counts (not exact process RAM).
        For a single mapping, rejection_sample is a separately requested
        fallback when compilation would exceed the specified limits.
        """
        if isinstance(known, pd.DataFrame):
            return InventorySampler(
                self,
                known,
                max_factor_entries=max_factor_entries,
                max_total_entries=max_total_entries,
            )
        evidence = self._evidence(known)
        try:
            tables, report = compile_condition(
                self,
                evidence,
                max_factor_entries=max_factor_entries,
                max_total_entries=max_total_entries,
            )
        except ConditioningSizeExceeded:
            # Compile the user's evidence first if adding required filters
            # exceeds the budget. Draws still enforce those filters exactly.
            remaining = {k: v for k, v in evidence.items() if k not in self._required}
            if len(remaining) == len(evidence):
                raise
            tables, report = compile_condition(
                self,
                remaining,
                max_factor_entries=max_factor_entries,
                max_total_entries=max_total_entries,
            )
        result = object.__new__(type(self))
        result._tables = tables
        result.categories = self.categories
        result.device = self.device
        result.conditioning = report
        result.provenance = self.provenance
        return result

    def rejection_sample(
        self,
        rows: int,
        known: Evidence,
        *,
        generator: torch.Generator | None = None,
        max_candidates: int = 2_000_000,
        batch_size: int = 65_536,
    ) -> ConditionalSamples:
        """Exact rejection on evidence ancestors, then complete accepted rows.

        Evidence values are exact labels, canonical codes (>=2), or allowed sets.
        Unknowns are omitted. All returned rows satisfy all evidence. Descendant
        evidence updates ancestor distributions, with no importance weighting or
        posterior duplicate resampling. Exhaustion raises SamplingBudgetExceeded
        with partial samples and accounting; it cannot prove zero probability.
        """
        if rows <= 0 or max_candidates <= 0 or batch_size <= 0:
            raise ValueError("rows, max_candidates and batch_size must be positive")
        generator = self._generator(generator)
        allowed: dict[str, Tensor] = {}
        specs = {spec.name: spec for spec in self.categories}
        for name, indices in self._evidence(known).items():
            mask = torch.zeros(len(specs[name].categories), dtype=torch.bool, device=self.device)
            mask[list(indices)] = True
            allowed[name] = mask
        order = ancestors(self, allowed)
        proposed = accepted = returned = 0
        outputs = []
        with torch.no_grad():
            while returned < rows and proposed < max_candidates:
                count = min(batch_size, max_candidates - proposed)
                if not allowed:
                    count = min(count, rows - returned)
                proposed += count
                codes: dict[str, Tensor] = {}
                alive = count
                for name in order:
                    codes[name] = self._tables[name].draw(codes, alive, generator)
                    if name in allowed:
                        keep = allowed[name][codes[name]]
                        codes = {key: column[keep] for key, column in codes.items()}
                        alive = codes[name].numel()
                        if not alive:
                            break
                accepted += alive
                take = min(alive, rows - returned)
                if take:
                    batch = self._complete(
                        {key: col[:take] for key, col in codes.items()}, take, generator
                    )
                    outputs.append(batch.codes)
                    returned += take
        result = ConditionalSamples(
            SampleBatch(
                torch.cat(outputs)
                if outputs
                else torch.empty((0, len(self.categories)), dtype=torch.int64, device=self.device),
                self.categories,
            ),
            SamplingReport(rows, proposed, accepted, returned, order),
        )
        if result.report.shortfall:
            raise SamplingBudgetExceeded(result)
        return result
