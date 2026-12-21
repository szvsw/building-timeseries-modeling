"""Publication selection must not substitute states or leak response columns."""

from pathlib import Path

import pandas as pd

from building_timeseries_modeling.resstock.publication import PublishedMetadata


def test_selected_state_order_omissions_and_no_response_leakage(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.parquet"
    upgrade = tmp_path / "upgrade.parquet"
    pd.DataFrame(
        {
            "bldg_id": [11, 22, 33, 44],
            "completed_status": ["Success"] * 4,
            "in.insulation_wall": ["Wood Stud, R-13"] * 4,
            "out.capacity.heating..btu_per_hr": [1000.0] * 4,
        }
    ).to_parquet(baseline, index=False)
    pd.DataFrame(
        {
            "bldg_id": [22, 11, 33, 44],
            "completed_status": ["Success", "Success", "Success", "Fail"],
            "applicability": [True, True, False, True],
            "upgrade.insulation_wall": ["Wood Stud, R-20", "None", "None", "None"],
            "out.capacity.heating..btu_per_hr": [22000.0, 11000.0, 33000.0, 44000.0],
            "out.electricity.total.energy_consumption..kwh": [999.0] * 4,
        }
    ).to_parquet(upgrade, index=False)

    result = PublishedMetadata({0: baseline, 12: upgrade}).resolve(12, [11, 55, 33, 22, 44])

    assert result.positions.tolist() == [0, 3]
    assert result.rows.bldg_id.tolist() == [11, 22]
    assert result.rows["in.insulation_wall"].tolist() == ["Wood Stud, R-13", "Wood Stud, R-20"]
    assert result.rows["out.capacity.heating..btu_per_hr"].tolist() == [11000.0, 22000.0]
    assert result.omitted == {"missing_metadata": 1, "unsuccessful": 1, "inapplicable": 1}
    assert not any(name.startswith("out.electricity.") for name in result.rows)
