"""Recorded annual replay, independent of research infrastructure and paper scoring."""

import hashlib
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .._runtime import runtime
from ..assets import _digest
from ..evaluation import HourlyTargets, References
from ..ml.artifacts import PredictorSpec, load_predictor
from ..ml.prediction import Predictor
from ..releases import RELEASES, _choices, open_release
from ..training.matrix import MATRICES, Cell
from .annual_results import AnnualRun, LocationWriter, finish
from .recorded import RecordedInputs, RecordedYear
from .rollout import predict_years, prepare_years
from .statistics import summarize_years

_CELLS = tuple(cell for group in MATRICES.values() for cell in group)
_ALIASES = {key: cell for cell in _CELLS for key in (cell.name, cell.short_name)}


def _resolve(names: Sequence[str], available: Sequence[Cell]) -> list[Cell]:
    if isinstance(names, str):
        raise ValueError("Pass model names as a sequence")
    if list(names) == ["all"]:
        return list(available)
    cells = []
    for key in names:
        cell = _ALIASES.get(key)
        if cell is None or cell not in available:
            raise ValueError(
                f"Unknown or unselected model {key!r}. Use 'all' alone or btm train list"
            )
        if cell not in cells:
            cells.append(cell)
    return cells


def _select(
    refs: References,
    location: str,
    periods: Sequence[str],
    states: Sequence[str],
    buildings: Sequence[int],
    case_ids: Sequence[str],
) -> pd.DataFrame:
    cases = refs.cases
    mask = cases.period.isin(_choices(periods, {"current", "mid", "late"})) & cases.state_kind.isin(
        _choices(states, {"baseline", "upgraded"})
    )
    if location != "all":
        mask &= cases.construction_amy_id.eq(location)
    if isinstance(case_ids, str):
        raise ValueError("Pass case IDs as a sequence")
    if buildings:
        mask &= cases.building_id.isin(buildings)
    if case_ids:
        mask &= cases.index.isin(case_ids)
    chosen = cases.loc[mask].sort_values(
        ["construction_amy_id", "building_id", "period", "state_kind"]
    )
    if (
        chosen.empty
        or set(case_ids) - set(chosen.index)
        or set(buildings) - set(chosen.building_id)
    ):
        raise ValueError("Empty selection or requested cases/buildings outside the selection")
    if chosen.duplicated(["building_id", "period", "state_kind"]).any():
        raise ValueError("Duplicate dwelling conditions in release")
    if chosen.groupby("building_id").construction_amy_id.nunique().ne(1).any():
        raise ValueError("A dwelling must belong to exactly one historical location")
    chosen["prediction_group"] = chosen.groupby(
        ["construction_amy_id", "period", "state_kind"]
    ).cumcount()
    return chosen


@dataclass
class _Model:
    predictor: Predictor
    spec: PredictorSpec
    record: dict


def _load(cell: Cell, file: Path, device: str) -> _Model:
    predictor, spec = load_predictor(file, device=device)
    if spec != cell.spec(spec.layout):
        raise ValueError(f"Checkpoint architecture differs from {cell.name}")
    transforms = hashlib.sha256()
    for key, tensor in sorted(predictor.state_dict().items()):
        if key.startswith(("inputs.", "outputs.")):
            transforms.update(key.encode() + b"\0")
            transforms.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return _Model(
        predictor,
        spec,
        dict(
            short_name=cell.short_name,
            checkpoint_sha256=_digest(file),
            transforms_sha256=transforms.hexdigest(),
            target_scales=predictor.outputs.scale.detach().cpu().tolist(),
        ),
    )


def _models(
    source: str | Path,
    sha256: str | None,
    cells: list[Cell],
    device: str,
    cache: Path,
    offline: bool,
) -> dict[str, _Model]:
    registered_or_remote = isinstance(source, str) and (source in RELEASES or "://" in source)
    if registered_or_remote or Path(source).suffix == ".json":
        release = open_release(source, sha256=sha256, cache=cache, offline=offline)
        source = release.select(paths=[f"{c.name}.pt" for c in cells]).fetch()
    elif sha256:
        raise ValueError("Checkpoint pins apply to collection manifests")
    root = Path(source)
    if root.is_file() and len(cells) != 1:
        raise ValueError("One local checkpoint requires exactly one model")
    loaded = {
        c.name: _load(c, root if root.is_file() else root / f"{c.name}.pt", device) for c in cells
    }
    layout = next(iter(loaded.values())).spec.layout
    if any(model.spec.layout != layout for model in loaded.values()):
        raise ValueError("Models must share a raw input layout")
    return loaded


@dataclass
class _Targets:
    values: np.ndarray
    valid: np.ndarray
    inferred_zero: np.ndarray


@dataclass
class _Batch:
    cases: pd.DataFrame
    years: list[RecordedYear]
    ready: np.ndarray
    targets: _Targets | None


def _batches(
    refs: References, source: RecordedInputs, cases: pd.DataFrame, size: int, summaries: bool
) -> Iterator[_Batch]:
    """Read the next group on one background thread while processing the current group."""

    def load(group: pd.DataFrame) -> _Batch:
        keys = group.index.tolist()
        years = source.load(keys)
        if [y.case_id for y in years] != keys:
            raise ValueError("Recorded inputs differ from requested order")
        ready = group.status.eq("ready").to_numpy(dtype=bool)
        targets = None
        if summaries and ready.any():
            matched = [read(k) for k in group.index[ready]]
            targets = _Targets(
                np.stack([t.values for t in matched]),
                np.stack([t.valid for t in matched]),
                np.stack([t.inferred_zero for t in matched]),
            )
        return _Batch(group, years, ready, targets)

    groups = (
        pd.concat([g for _, g in chunk])
        for chunk in batched(cases.groupby("building_id", sort=False), size, strict=False)
    )
    with refs.reader() as read, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(load, next(groups))
        for group in groups:
            batch = pending.result()
            pending = pool.submit(load, group)
            yield batch
        yield pending.result()


def infer(
    refs: References,
    *,
    location: str,
    models: Sequence[str],
    checkpoints: str | Path,
    output: Path,
    checkpoint_sha256: str | None = None,
    periods: Sequence[str] = (),
    states: Sequence[str] = (),
    buildings: Sequence[int] = (),
    case_ids: Sequence[str] = (),
    save_hourly: Sequence[str] = (),
    summaries: bool = True,
    device: str = "cpu",
    batch_size: int = 2,
    chunk_hours: int = 168,
    reset_every_hours: int | None = None,
    workers: int = 4,
) -> AnnualRun:
    """Predict selected case years once per checkpoint and write a fresh local run.

    Select a historical location or "all". Batch size counts dwellings, each
    contributing up to six years. Upstream inputs share the References cache and
    offline setting. Supply a registered model collection, trusted local model
    directory, single predictor file or pinned collection manifest.
    Model IDs and short names both work.
    Summary generation uses the audited reference view where available. Retained
    traces include all selected cases, even when a reference is unavailable.
    Setting summaries=False requires saving all requested predictions.
    """
    start = perf_counter()
    if any(type(n) is not int or n < 1 for n in (batch_size, chunk_hours, workers)):
        raise ValueError("Batch size, chunk hours and workers must be positive integers")
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unsupported or unavailable device {device}")
    cells = _resolve(models, _CELLS)
    retained = [c.name for c in _resolve(save_hourly, cells)]
    if not cells or (not summaries and len(cells) != len(retained)):
        raise ValueError("Select models and use --save-hourly all with --no-summaries")
    if reset_every_hours is not None and (
        type(reset_every_hours) is not int or reset_every_hours < 1 or not all(c.gru for c in cells)
    ):
        raise ValueError("Use positive reset intervals with GRU models only")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    cases = _select(refs, location, periods, states, buildings, case_ids)
    ready_count = int(cases.status.eq("ready").sum())
    if not retained and not ready_count:
        raise ValueError("No reference targets available. Save hourly predictions instead")
    cache = refs.release._cache.directory.parent
    offline = refs.release._cache.offline
    if checkpoint_sha256 is None and isinstance(checkpoints, str) and checkpoints in RELEASES:
        checkpoint_sha256 = RELEASES[checkpoints][1]
    loaded = _models(checkpoints, checkpoint_sha256, cells, device, cache, offline)
    spec = next(iter(loaded.values())).spec
    variant = "continuous" if reset_every_hours is None else f"reset-{reset_every_hours}h"
    environment = runtime(device)
    elapsed = dict(
        load_models=perf_counter() - start,
        wait_for_inputs=0.0,
        prepare=0.0,
        predict=0.0,
        summarize=0.0,
        write=0.0,
    )
    output.mkdir(parents=True)
    with RecordedInputs(refs, cache, offline=offline, workers=workers) as source:
        for loc, group in cases.groupby("construction_amy_id", sort=False):
            with LocationWriter(output, str(loc)) as writer:
                tick = perf_counter()
                for batch in _batches(refs, source, group, batch_size, summaries):
                    elapsed["wait_for_inputs"] += perf_counter() - tick
                    tick = perf_counter()
                    features = prepare_years(spec, batch.years, device)
                    elapsed["prepare"] += perf_counter() - tick
                    for name, model in loaded.items():
                        tick = perf_counter()
                        values = predict_years(
                            model.predictor,
                            features,
                            chunk_hours=chunk_hours,
                            reset_every_hours=reset_every_hours,
                        )
                        if (
                            values.shape != (len(batch.cases), 8760, 7)
                            or not np.isfinite(values).all()
                        ):
                            raise ValueError(f"Incomplete or nonfinite predictions for {name}")
                        elapsed["predict"] += perf_counter() - tick
                        frame = None
                        if batch.targets:
                            tick = perf_counter()
                            frame = summarize_years(
                                batch.cases.loc[batch.ready],
                                batch.targets.values,
                                values[batch.ready],
                                batch.targets.valid,
                                inferred_zero=batch.targets.inferred_zero,
                            )
                            frame["model"], frame["short_name"], frame["variant"] = (
                                name,
                                model.record["short_name"],
                                variant,
                            )
                            elapsed["summarize"] += perf_counter() - tick
                        tick = perf_counter()
                        if frame is not None:
                            writer.add_summaries(name, frame)
                        if name in retained:
                            writer.hourly(name, batch.cases, values)
                        elapsed["write"] += perf_counter() - tick
                    del features
                    tick = perf_counter()
                writer.flush()
            elapsed["write"] += perf_counter() - tick
    metadata = dict(
        reference_sha256=refs.release.sha256,
        checkpoint_manifest_sha256=checkpoint_sha256,
        models={k: v.record for k, v in loaded.items()},
        save_hourly=retained,
        summaries=summaries,
        reference_view="audited" if summaries else None,
        variant=variant,
        reset_every_hours=reset_every_hours,
        first_hour_end=1,
        history="repeat-january-1",
        clock="2018-local-standard",
        precision="float32",
        cuda_matmul_and_gru="ieee" if device == "cuda" else None,
        targets=dict(zip(HourlyTargets.names, HourlyTargets.units, strict=True)),
        selected_cases=len(cases),
        available_references=ready_count,
        batch_dwellings=batch_size,
        chunk_hours=chunk_hours,
        runtime=environment,
        seconds={**elapsed, "through_writers": perf_counter() - start},
    )
    finish(output, cases, metadata)
    return AnnualRun(output)
