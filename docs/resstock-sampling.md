# ResStock probability-table sampling

`building_timeseries_modeling.resstock.sampling` draws source characteristics
without constructing buildings or running simulations. It supports the original
ResStock tables, caller-supplied replacement tables, and exact conditioning on
known categorical features. Sizing, schedules, weather selection, source-to-model
feature conversion, and ML prediction are separate operations.

For the complete workflow with a packaged sampler, see
[hourly inference](hourly-inference.md). It covers DataFrame evidence,
stock trials and named categorical priors on a loaded sampler. The top-level
`building_timeseries_modeling.Sampler` applies the paper's no-EV and no-PV
conditions. The lower-level sampler imported below uses unrestricted tables.

## Load once and keep the sampler resident

```python
from pathlib import Path
import torch
from building_timeseries_modeling.resstock.sampling import Sampler

source = Path("data/resstock-source/2025-release-1")
sampler = Sampler.from_directory(
    source / "project_national/housing_characteristics",
    options=source / "resources/options_lookup.tsv",
)
sampler = sampler.to("cuda:0")  # CPU also works.
generator = torch.Generator(device=sampler.device).manual_seed(57)
samples = sampler.sample(100_000, generator=generator)
print(samples.codes.shape, samples.names)
```

Both paths are explicit local inputs. This constructor does not download or verify a release against an external manifest. Use a matching, verified set of
distribution tables and canonical option vocabularies. ResStock 2025 Release 1
uses commit `dfb702d505b9826ce4f0061073464c42ce9bbc5a`. Generated samples do not
carry an implicit EV/PV exclusion, training assignment, upgrade, or building ID.

The constructor parses TSVs and compiles tables on CPU. Repeated draws use Torch
tensors on the selected device. Dependencies determine the sampling order;
loops traverse characteristics and batches, with all examples handled together.
Sorted integer keys locate dependency rows. Positive-probability outcomes are
stored in compressed rows; batched binary search gathers one CDF value per draw
at each search step. There is no `[sample, all-geographic-options]` temporary.
Probabilities and CDFs use float64; indices use int64.

This samples IID categorical draws from the normalized probability tables. It
does not reproduce the native Ruby sampler's finite-population quotas or random
sequence. Supply a `torch.Generator` to control and continue random state. The
same tables, Torch version, device, seed, call sequence, and batch sizes reproduce
draws. CPU/CUDA agreement is distributional; identical sample sequences across
devices or changes in batch size are not promised. The library does not change
global Torch threading or random-state settings.

## Save prepared tables for fast startup

Prepare the national model once, then save its compiled representation:

```python
artifact = Path("data/resstock-sampling/2025-release-1/national.pt")
sampler.save(artifact)
```

In later processes or worker nodes, load that artifact directly:

```python
sampler = Sampler.load(artifact)  # CPU; no TSV access or compilation.
population = sampler.condition({"PUMA": "MA, 00100", "Vintage": "1980s"})
samples = population.sample(100_000, generator=torch.Generator().manual_seed(57))

# Alternatively load directly onto a GPU (validation runs on CPU first).
gpu_sampler = Sampler.load(artifact, device="cuda:0")
```

The artifact contains the sparse compiled tables, float64 CDFs, int64 lookup
buffers, exact canonical vocabularies/output order, format version, and any
conditioning report. There is no probability quantization, reordering, or
renormalization during loading. Saved customized and conditioned samplers work
the same way; for example, `population.save(path)` preserves that posterior.
An artifact stores the distribution, not sampled buildings or random-generator
state. Continue to supply a `torch.Generator` for reproducible draws.

`from_directory` records SHA-256 identities for the source TSVs and option
vocabulary, plus the names of replaced tables, in `sampler.provenance`. The
actual replacement distributions are stored in the compiled buffers. These
hashes identify input files; they do not verify a release against an external
manifest. Samplers constructed directly from in-memory tables have no file
provenance. Provenance is retained through device moves, conditioning and saving.

Loading needs only the artifact, without the original source directory. It uses
`torch.load(weights_only=True)` with plain metadata and tensors, validates the
format, canonical vocabulary/table correspondence, dependency order/radices,
integer bounds, row offsets and probability CDFs, and rejects invalid artifacts.
It does not pickle/unpickle a `Sampler` Python object or silently rebuild a
missing/invalid artifact from source.

CPU loading memory-maps the uncompressed tensor storage by default. This avoids
an extra deserialization copy and lets the OS cache file pages across workers;
validation still reads the buffers. Keep the artifact unchanged while a mapped
sampler is in use. `Sampler.load(path, mmap=False)` uses independent CPU storage.
CUDA loading transfers the validated buffers. Files remain lossless and retain
the same tensor precision as source-compiled samplers.

Treat artifacts as explicit model snapshots. Loading does not rescan source
files or invalidate a snapshot when TSVs change. After changing probabilities,
dependencies or vocabularies, compile and save a new artifact explicitly, using
a new path for a different model/release. Saving uses a temporary file and atomic
replacement so an interrupted write does not expose a partially written artifact.
Keep generated artifacts out of Git; build once before distributing to workers.

## Canonical categorical outputs

`SampleBatch.codes` is `[sample, characteristic]`, with columns described by
`SampleBatch.categories`, a tuple of the existing `CategorySpec` objects. The
vocabularies come from `encoding.category_tables(options_lookup.tsv)`, including
its sorted label order. Source codes follow the existing convention:

- `0`: unknown; `1`: not applicable.
- `2 + i`: label `categories[i]` in that characteristic's canonical vocabulary.
- A complete sampled row contains only actual option codes, never `0` or `1`.

Options absent from a particular probability table retain their canonical
indices. Removing zero-probability options internally, changing TSV column
order, or sampling a geographically restricted subset does not renumber codes.
An explicit ResStock option named `None` is still an actual category; it is not
automatically the semantic not-applicable code.

```python
vintage_codes = samples.column("Vintage")  # Also accepts "in.vintage".
frame = samples.to_frame()  # Explicit transfer to CPU/pandas.
```

The DataFrame has canonical `in.*` field names and raw table option labels.
Geographic labels remain the labels in `options_lookup.tsv`: for example,
`in.puma` uses `"MA, 00100"`, not a postprocessed GISJOIN identifier. This is a
source-option representation. It is not a complete `StaticLayout` encoding or
ready-to-predict input: derived physical fields, capacities, activity realizations,
annual activity statistics, and weather bindings still require preparation.

`sample()` returns the whole requested output in memory. Use `batches()` for
large populations; it yields bounded chunks while advancing one generator:

```python
for samples in sampler.batches(1_000_000, batch_size=65_536, generator=generator):
    consume(samples.codes, samples.categories)
```

The output payload is `8 * rows * characteristics` bytes, excluding temporary
work and tables. `sampler.resident_bytes` reports compiled table tensor bytes.
Samplers and their derived conditioned samplers can share unchanged tables;
resident byte counts are logical payloads, not process-memory measurements.
Treat compiled buffers as read-only. Integer samples do not support gradients.

## Condition once, then draw directly

```python
puma_sampler = sampler.condition({"PUMA": "MA, 00100"})
samples = puma_sampler.sample(100_000, generator=generator)

building_sampler = puma_sampler.condition(
    {
        "Geometry Building Type RECS": "Single-Family Detached",
        "Vintage": "1980s",
        "Infiltration": "10 ACH50",
    }
)
samples = building_sampler.sample(10_000, generator=generator)
print(building_sampler.conditioning)
```

With a dictionary, `condition()` produces a reusable sampler for the exact posterior under the
supplied tables, subject to floating-point precision. It performs **no random
sampling** during compilation. Subsequent `sample()` and `batches()` calls draw
directly, with no rejected national candidates and no importance weights.
Conditioning can also accept all those features together in one call. Chained
conditioning conditions the already-restricted distribution; its evidence
probability is relative to that distribution.

Names may be raw ResStock characteristic names or canonical `in.*` names. Each
value can be an exact label, a canonical integer code, or a sequence of allowed
labels/codes. Omit unknown features. An integer always means a canonical code:
use `"3"` for the literal three-occupant option. Numeric measurements/ranges,
GIS crosswalks, and uncertain-evidence likelihoods are not inferred by this API.

Conditioning propagates information upstream. If old homes have probability
0.2, high infiltration has probability 0.9 in old homes and 0.1 in new homes,
then observing high infiltration gives

```text
P(old | high infiltration) = (0.2 * 0.9) / (0.2 * 0.9 + 0.8 * 0.1) = 9/13.
```

Simply drawing vintage from its prior and overwriting infiltration would leave
the old-home fraction at 0.2. The compiler instead preserves each evidence
likelihood, marginalizes unknown ancestors, and compiles reverse conditional
tables. Ordinary ancestral draws complete the remaining characteristics.

Geography is an especially sparse case. The national model begins with climate
zone and county/PUMA intersections; PUMA, county, and state are derived through
deterministic tables. Known geography removes unsupported intersections and
reweights upstream mass. A PUMA spanning multiple intersections retains their
correct relative weights. The release has no census-tract probability table;
tract-specific distributions require additional tables or geographic information.
A crosswalk to PUMA/county supplies those restrictions, not within-PUMA tract
differences absent from the model.

The compiler uses CPU sparse variable elimination on the evidence-ancestor graph,
propagates zero support, and tries alternative elimination variables when a
proposed join is too large. Unaffected tables are reused. Its report records
the graph, elimination order, factor-entry counts, and log evidence probability.
This is exact finite-state inference, not an approximation learned from a sample
bank. Impossible evidence raises `ValueError`.

Some combinations can create large intermediate factors. The defaults limit
each factor to 2,000,000 entries and the cumulative retained tables plus active
factors to 5,000,000 entries. These are entry budgets, not exact RAM guarantees:
an entry has one integer per variable plus a float, and joins need temporary
storage. A `ConditioningSizeExceeded` exception stops compilation explicitly.
The elimination heuristic does not guarantee the smallest possible factors.
Callers can supply different `max_factor_entries` / `max_total_entries` bounds.

For a request whose exact compilation is too expensive, the explicit fallback is
`sampler.rejection_sample(rows, known, max_candidates=..., generator=...)`. It
draws only evidence ancestors, rejects as soon as evidence fails, and completes
accepted rows. It returns `ConditionalSamples(samples, report)`; the report
separates proposed candidates, accepted candidates, and returned rows. Candidate
exhaustion raises `SamplingBudgetExceeded`, whose `.result` retains partial IID
samples and the shortfall. It neither relaxes evidence nor duplicates accepted
rows. Unlike variable elimination, rejection exhaustion cannot establish that
evidence is impossible. Rare geographic requests should use `condition()`.

## Conditioning an inventory

Pass a DataFrame to `condition()` for one row of evidence per building. Missing
cells leave the characteristic unknown. See [the inventory example](hourly-inference.md#what-is-known-about-each-dwelling)
for trial ordering, reuse and memory guidance.

Buildings with the same observed columns share the computation. For example,
when PUMA and heating fuel are known, the sampler can build one sparse table
covering the observed combinations. It draws a whole configuration of their
ancestors together, so an observed fuel can change the distribution of vintage
and building type. Repeating a building profile in the inventory does not
increase its probability within any other building's distribution.

The sampler stops expanding the table when the next join would be too large.
It tests any remaining observations on fresh candidates drawn from the part
already compiled, or from the original population if no observation fit.
Only the ancestors needed to test those observations are drawn at this stage.
The first match for each building and trial has the requested conditional
distribution. The other characteristics then use that trial's own parent values.

After a bounded number of attempts, the sampler uses the ordinary sparse
compiler for any unresolved profiles. Impossible combinations and exhausted
budgets raise errors. The sampler never drops a requested building, relaxes
a condition or fills a shortfall by copying successful draws.

## Reading and supplying a conditional table

Each ResStock TSV file describes one characteristic. For example, `Vintage.tsv`
gives the distribution of construction vintage. The `Dependency=` columns
identify a combination of parent values.
The `Option=` columns give the relative weights of possible outcomes for that
combination. The sampler normalizes each row separately. Descriptive columns
such as `source_count`, `source_weight` and `sampling_probability` do not enter
that calculation.

The source varies by characteristic. In [ResStock 2025 Release 1](https://github.com/NatLabRockies/resstock/tree/dfb702d505b9826ce4f0061073464c42ce9bbc5a/project_national/housing_characteristics),
the notes at the end of `Vintage.tsv` describe estimates from five-year 2019
Public Use Microdata Sample records grouped by building type and PUMA
(Public Use Microdata Area). Groups with fewer than ten observations use a
statewide distribution. The appliance usage tables instead document engineering
judgment and calibration assumptions.

For example, `Usage Level.tsv` has no parents. Its Low, Medium, High and Average
weights are 0.25, 0.50, 0.25 and 0. The default `Refrigerator Usage Level.tsv`
then maps Low to 95% usage, Medium and Average to 100%, and High to 105%.

Suppose a local survey suggests more variation in refrigerator use within
each group. This small example keeps the original parent distribution and
supplies **illustrative** conditional weights.

```python
import pandas as pd
from building_timeseries_modeling.resstock.sampling import ProbabilityTable, Sampler

usage = ProbabilityTable.independent(
    "Usage Level", {"Low": 0.25, "Medium": 0.50, "High": 0.25, "Average": 0}
)
weights = pd.DataFrame(
    {
        "Dependency=Usage Level": ["Low", "Medium", "High", "Average"],
        "Option=95% Usage": [9, 1, 0, 0],
        "Option=100% Usage": [1, 8, 2, 1],
        "Option=105% Usage": [0, 1, 8, 0],
    }
)
fridge = ProbabilityTable.from_frame("Refrigerator Usage Level", weights)
pair = Sampler([usage, fridge], vocabularies={t.name: t.options for t in (usage, fridge)})

observed = pair.condition({"Refrigerator Usage Level": "105% Usage"})
homes = observed.sample(10_000, seed=42).to_frame()
print(homes["in.usage_level"].value_counts(normalize=True))
```

The high-usage group contributes `0.25 × 0.8 = 0.20` of all homes to the
105% option. The medium group contributes `0.50 × 0.1 = 0.05`. Among homes
observed at 105%, the expected high-usage share is therefore 80%.

For a file with the same headers, use
`ProbabilityTable.read(Path("Refrigerator Usage Level.tsv"))` with `Path` from
`pathlib`. To sample complete homes, pass `overrides=[fridge]` to
`Sampler.from_directory` in
the [national example](#load-once-and-keep-the-sampler-resident). The two-table
example alone supplies only the two usage characteristics. The full model
requires the release's canonical labels and coverage of all reachable parent
combinations.

## Replace probability tables or dependencies

An override defines a different joint probability model. Conditioning then
operates correctly within that modified model. Options and dependency labels
still use the same canonical vocabularies.

```python
from dataclasses import replace
from building_timeseries_modeling.resstock.sampling import ProbabilityTable

directory = source / "project_national/housing_characteristics"
vintage = ProbabilityTable.read(directory / "Vintage.tsv")

# Uniform over the selected vintage options, independent of its former parents.
uniform_vintage = ProbabilityTable.independent("Vintage", {label: 1.0 for label in vintage.options})
modified = Sampler.from_directory(
    directory,
    options=source / "resources/options_lookup.tsv",
    overrides=[uniform_vintage],
)

# Alternatively preserve dependencies and structural zeros, giving equal weight
# to each supported option within each existing dependency row.
uniform_within_rows = replace(vintage, probabilities=(vintage.probabilities > 0).to(torch.float64))
```

Uniformity within conditional rows does not necessarily produce a uniform
marginal distribution. The explicit independent override does, before further
conditioning. `ProbabilityTable.from_frame(name, frame)` accepts upstream-style
`Dependency=...` and `Option=...` columns. For arbitrary dependencies, construct
`ProbabilityTable(name, options, probabilities, dependencies)` directly:
`probabilities` has shape `[dependency row, option]`, and each dependency maps
a parent name to one label per row. Positive weights need not sum to one.

Compilation rejects nonfinite/negative weights, zero-mass rows, unknown labels,
duplicate dependency rows, missing parent tables, cycles, and overflowing parent
indices. Forward drawing fails if it reaches a missing dependency row. Changing
upstream support can expose parent combinations for which a downstream source
table has no row; supply a coherent replacement model rather than silently
filling those combinations. Sparse exact inference uses the represented factor
support, so callers must supply complete conditional tables on reachable parent
combinations. The compiler does not perform a full joint reachability audit.

## Pairing sampled features with joint schedules

Pass a `SampleBatch` directly to
`ScheduleGenerator.from_samples(resources, samples, locations=location)` in
`building_timeseries_modeling.resstock.schedules`. This prepares occupant counts,
state timing and appliance presence from canonical codes, with explicit caller
location and fan-season controls. Draw one or many joint realizations per dwelling,
select shared date windows, and retain exact annual normalization coefficients.

See [joint schedules](resstock-schedules.md) for shapes, units, clock semantics,
resource preparation and the explicit boundary before physical/model preparation.
