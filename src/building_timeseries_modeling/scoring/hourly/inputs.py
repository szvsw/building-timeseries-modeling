"""Read a local prediction collection and aligned references once per location."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from building_timeseries_modeling.evaluation import HourlyTargets, References
from building_timeseries_modeling.inference.annual_results import (
    _COLUMNS,
    _ENDS,
    AnnualRun,
    _hourly,
)
from building_timeseries_modeling.scoring import Configuration, PredictionCollection


def read_block(run: AnnualRun, file: pq.ParquetFile, ids: pd.Index) -> np.ndarray:
    """AnnualRun.read checks for a batch sharing one already verified open partition."""
    groups = run.cases.loc[ids, "prediction_group"]
    values = np.empty((len(ids), len(_ENDS), len(HourlyTargets.names)), dtype=np.float64)
    for i, (case_id, group) in enumerate(groups.items()):
        table = file.read_row_group(int(group), use_threads=False)
        if (
            table.schema != _COLUMNS
            or table["case_id"].unique().to_pylist() != [case_id]
            or not np.array_equal(table["hour_end"].to_numpy(), _ENDS)
        ):
            raise ValueError(f"Incorrect hourly identity or time axis for {case_id}")
        for j, name in enumerate(HourlyTargets.names):
            values[i, :, j] = table[name].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite predictions")
    return values


@dataclass(frozen=True)
class HourlyBatch:
    """A single condition with aligned [case, 8760, target] arrays in physical units."""

    configuration: Configuration
    cases: pd.DataFrame
    reference: np.ndarray
    prediction: np.ndarray
    valid: np.ndarray


@dataclass
class Location:
    predictions: PredictionCollection
    references: References
    configs: tuple[Configuration, ...]
    cases: pd.DataFrame
    coverage: pd.DataFrame
    reference_seconds: float = field(init=False, default=0)
    prediction_seconds: float = field(init=False, default=0)

    @classmethod
    def select(
        cls,
        predictions: PredictionCollection,
        references: References,
        *,
        site: str | None = None,
        configurations: tuple[Configuration, ...] | None = None,
        models: list[str] | None = None,
        variants: list[str] | None = None,
        periods: list[str],
        states: list[str],
        population: str,
    ) -> "Location":
        if site is not None:
            predictions = predictions.at_location(site)
        configs = (
            configurations if configurations is not None else predictions.select(models, variants)
        )
        if (
            not configs
            or len(set(configs)) != len(configs)
            or not set(configs) <= set(predictions.configurations)
        ):
            raise ValueError("Select distinct available configurations")
        first = predictions.runs_for(configs[0])[0]
        if (
            first.manifest["reference_sha256"] != references.release.sha256
            or first.manifest["reference_view"] != "audited"
        ):
            raise ValueError("Expected the same audited reference release as the predictions")
        cases = first.cases
        if site is not None:
            cases = cases.loc[cases.construction_amy_id.eq(site)]
        if cases.construction_amy_id.nunique() != 1:
            raise ValueError("Select one location per pass")
        site = str(cases.construction_amy_id.iloc[0])
        if not cases.index.isin(references.cases.index).all():
            raise ValueError("Prediction cases absent from reference index")
        records = references.cases.loc[cases.index]
        for col in (
            "building_id",
            "climate_zone",
            "period",
            "state_kind",
            "construction_amy_id",
            "status",
            "operating_weather_id",
            "physical_state_hash",
            "severe_home",
        ):
            if not cases[col].eq(records[col]).to_numpy(dtype=bool, na_value=False).all():
                raise ValueError(f"Disagreement with reference index for {col}")
        for config in configs:
            runs = predictions.runs_for(config)
            if len(runs) != 1 or not cases.index.sort_values().equals(
                runs[0].cases.loc[runs[0].cases.construction_amy_id.eq(site)].index.sort_values()
            ):
                raise ValueError("Expected the same single-site inventory for each configuration")
            if config.model not in runs[0].manifest["save_hourly"]:
                raise ValueError(
                    f"No retained time series for {config.short_name} {config.variant}"
                )
        if population not in ("all_available", "primary", "complete_panel"):
            raise ValueError(f"Unknown population {population}")
        ready = cases.status.eq("ready")
        if population == "complete_panel":
            complete = ready.groupby(cases.building_id).transform("sum").eq(6)
        else:
            complete = pd.Series(True, index=cases.index)
        quarantined = ready & cases.severe_home & (population != "all_available")
        incomplete = ready & ~quarantined & ~complete
        eligible = ready & ~quarantined & complete
        chosen = cases.period.isin(periods) & cases.state_kind.isin(states)
        coverage = (
            cases.loc[chosen, ["period", "state_kind"]]
            .assign(
                n_cases=1,
                n_unavailable=~ready,
                n_quarantined=quarantined,
                n_incomplete_panel=incomplete,
                n_eligible=eligible,
            )
            .groupby(["period", "state_kind"], as_index=False)
            .sum()
        )
        selected = cases.loc[chosen & eligible].sort_values(["period", "state_kind", "building_id"])
        if selected.empty:
            raise ValueError("No eligible cases")
        return cls(predictions, references, configs, selected, coverage)

    def batches(self, size: int) -> Iterator[HourlyBatch]:
        """Share each reference block across configurations. Keep one prediction block at a time."""
        if size <= 0:
            raise ValueError("Batch size must be positive")
        with self.references.reader() as read:
            for _, cell in self.cases.groupby(
                ["period", "state_kind", "climate_zone"], sort=False, observed=True
            ):
                with ExitStack() as stack:
                    start_read = perf_counter()
                    row = cell.iloc[0]
                    inputs = []
                    for config in self.configs:
                        run = self.predictions.runs_for(config)[0]
                        name = _hourly(
                            config.model, row.construction_amy_id, row.period, row.state_kind
                        )
                        file = stack.enter_context(pq.ParquetFile(run._file(name)))
                        inputs.append((config, run, file))
                    self.prediction_seconds += perf_counter() - start_read
                    for start in range(0, len(cell), size):
                        cases = cell.iloc[start : start + size]
                        start_read = perf_counter()
                        targets = [read(key) for key in cases.index]
                        reference = np.stack([t.values for t in targets]).astype(np.float64)
                        valid = np.stack([t.valid for t in targets])
                        del targets
                        self.reference_seconds += perf_counter() - start_read
                        for config, run, file in inputs:
                            start_read = perf_counter()
                            prediction = read_block(run, file, cases.index)
                            self.prediction_seconds += perf_counter() - start_read
                            yield HourlyBatch(config, cases, reference, prediction, valid)
