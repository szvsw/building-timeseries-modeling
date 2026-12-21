"""A serialized layout must describe the category codes the compiler emits."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from building_timeseries_modeling.resstock.encoding import StaticLayout


def test_layout_roundtrip_and_rejection_of_misleading_schema_declarations() -> None:
    layout = StaticLayout.build()
    assert StaticLayout.model_validate_json(layout.model_dump_json()) == layout
    serialized = layout.model_dump(mode="json")

    wrong_bounds = deepcopy(serialized)
    wrong_bounds["numeric_columns"][0] = (
        max(*layout.numeric_columns, *layout.categorical_columns) + 1
    )
    wrong_kind = deepcopy(serialized)
    wrong_kind["numeric_columns"][0], wrong_kind["categorical_columns"][0] = (
        layout.categorical_columns[0],
        layout.numeric_columns[0],
    )
    wrong_name = deepcopy(serialized)
    wrong_name["category_specs"][0]["name"] = "unrelated_category"
    wrong_vocabulary = deepcopy(serialized)
    wrong_vocabulary["category_specs"][0]["categories"] = ["unrelated_label"]
    wrong_index_type = deepcopy(serialized)
    wrong_index_type["numeric_columns"][0] = str(layout.numeric_columns[0])

    for invalid in (wrong_bounds, wrong_kind, wrong_name, wrong_vocabulary, wrong_index_type):
        with pytest.raises(ValidationError):
            StaticLayout.model_validate(invalid)
