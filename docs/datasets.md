# Reading research datasets

Use `btm data list` to see the release names, manifest locations and SHA-256
digests bundled with this version of the library. This command works offline.
A listed release may require permission. The original `energy-ai-v1` training
data require authorized S3 reads. The full-year reference release has no
registered public download yet.

## Inspect before fetching

From a source checkout, install S3 support with `uv sync --locked --extra s3`
and use `uv run --locked --extra s3 btm` in place of `btm` below. S3 uses the
standard AWS credential chain. Local and HTTPS reads need only the base
installation.

```sh
btm data list
btm data inspect energy-ai-v1
btm data fetch energy-ai-v1 --path current/windows/state=AL/upgrade=0/puma=G01000100.parquet
```

Inspection reads the manifest only. Selection sizes include all logical
files before cache reuse. The original v1 training manifest is about 54 MB
and its full dataset is about 321 GB. Repeat `--path` for multiple exact paths.
Use `--all` for a complete download. Fetch prints the local data root.
A complete training root is suitable for the
[paper training scripts](../examples/paper_training/README.md).

```python
from building_timeseries_modeling.releases import open_release

release = open_release("energy-ai-v1")
name = "current/windows/state=AL/upgrade=0/puma=G01000100.parquet"
selection = release.select(paths=[name])
print(selection.size)
root = selection.fetch()
print(root / name)
```

## Revised training inputs

The [installed training recipe](training.md) uses a separate, pinned v2
manifest with every compacted partition. The loader selects files for
each run before starting optimization. Use `--all` for the entire v2
release, `--training` for the default schedule and `--config` for a
[custom schedule](training.md#change-the-training-schedule). With the same
seed and refresh interval, a longer schedule adds only the files needed for
later rotations. All 24 models share the same inputs at a given schedule.

| Selection | Rotations | Logical size before cache reuse |
| --- | ---: | ---: |
| Entire revised release | All available partitions | 311.48 GB |
| Default 300 epochs, refresh every 25 | 12 | 62.07 GB |
| 600 epochs, refresh every 25 | 24 | 93.88 GB |
| Stop after 21 epochs, refresh every 10 | 3 | 22.71 GB |
| Stop after 51 epochs, refresh every 25 | 3 | 22.71 GB |
| Two-PUMA smoke fit | 1 bounded | 126.31 MB |

These sizes use decimal units and exclude the shared 83 MB manifest.
The counts use seed 20261103. The original seasonal test panel remains
available separately in v1. Only the revised split and transforms apply
to the training examples below.

```sh
btm data inspect "$manifest" --sha256 "$pin" --smoke
btm data fetch "$manifest" --sha256 "$pin" --smoke
btm data inspect "$manifest" --sha256 "$pin" --training
btm data inspect "$manifest" --sha256 "$pin" --config long.toml
```

You can then run `btm train fit` with the same release and `--smoke --offline`.
In Python, use `release.training(smoke=True)`, `release.training(dry_run=True)`
or `release.training()` to select the same files as the command line.

## Full-year references

For an unregistered release, provide a local manifest path or an HTTPS
or S3 URI ending in `/manifest.json`. Supply its SHA-256 from a trusted
source. Given a portable reference manifest and its digest, fetch the case
index and supporting metadata, then one location's current baseline.

```sh
btm data fetch "$manifest" --sha256 "$pin" --metadata-only
btm data fetch "$manifest" --sha256 "$pin" --location "$location" --periods current --states baseline
```

The location is the historical `construction_amy_id`. A location selection
includes metadata and the matching hourly partitions. Periods are
`current`, `mid` and `late`. States are `baseline` and `upgraded`. Supply one or
more values, or use `all` alone. Omitting periods or states selects every
value of that dimension. Use `--location all` for all locations.

```python
references = open_release(manifest, sha256=pin)
index = references.select(metadata_only=True).fetch() / "cases.parquet"
pair = references.select(location=location, periods=["mid"])
print([file.path for file in pair.files])
```

## Reading individual reference years

Use `References` for an indexed read of one or more dwelling-years. Opening
the dataset verifies the supporting tables. Calling `select` returns a list
of case IDs. The first `read` in a partition fetches and verifies that file.
Later reads reuse it and verify each row group's identity and hourly digest.

```python
from building_timeseries_modeling.evaluation import References

refs = References.open(manifest, sha256=pin)
ids = refs.select(building_id=76756, period="mid", ready_only=True)
pair = {refs.cases.loc[key, "state_kind"]: refs.read(key) for key in ids}
year = pair["baseline"]
print(year.names, year.units, year.values.shape)
```

With no filters, `select()` includes every assignment, even failed cases.
Combine `location`, `climate_zone`, `period`, `state`, `upgrade` (integer ID)
and `building_id` to narrow the selection. For example,
`refs.select(climate_zone="5A", period="mid", state="upgraded")` gives
one climate zone's mid-century retrofit assignments. Check `status` in
`refs.cases` before reading or use `ready_only=True`. Read an unknown ID
and the reader raises `KeyError`. An unavailable year raises `ValueError`
with its recorded status.

Each year has 8,760 local standard hours and seven columns. `year.hour_end`
runs from 1 through 8,760. The raw arrays `year.raw` and `year.raw_valid`
preserve the recorded values and masks. `year.values` and `year.valid`
apply only audited whole-year AMY heating or cooling zeros. Use
`year.inferred_zero` to identify every affected cell. Keep `refs.thermal`
for the evidence and `refs.quality` for the flags. The reader applies no
scientific scoring exclusions. See `refs.states` and `refs.weather` for
upstream input identities.

These reads require no model checkpoints. Original weather and household
activity series are upstream inputs for inference and are outside this release.

## Cache and verification

Use `--cache` or the Python `cache` argument to override `BTM_CACHE`
(default `~/.cache/building-timeseries`). The library stores each version
under `datasets/<manifest digest>/` and shares verified objects by content
digest. Keep these files read-only. Hard links can connect files in different
versions. Copy a file elsewhere before editing it.

Every fetch checks the expected byte count and SHA-256. Rerun a failed
command to reuse verified files. Only a successful explicit `--all` fetch
(or `select(all_files=True)`) places `manifest.json` in the data root.
Use `--offline` or `open_release(..., offline=True)` to require a verified
cache hit for the manifest and selected files. Adjust download concurrency
with `--workers` or `fetch(workers=...)` (default 8).

Training schema 1 uses `path` relative to the manifest. Schema 2 adds a
required `source` key relative to the directory containing the version
directories. For example, a manifest at `releases/v2/manifest.json` can
map `path="controls/table.parquet"` to `source="v1/controls/table.parquet"`.
Both versions specify `size` and `sha256`. Portable `hourly-reference-v1`
manifests map relative paths to `bytes` and `sha256`. Each hourly file also
specifies its location, period and state. The reader checks those fields
against the partition path. The `hourly-reference-v2` variant adds the same
relative `source` keys as training schema 2, allowing an updated index to
reuse immutable hourly partitions.
