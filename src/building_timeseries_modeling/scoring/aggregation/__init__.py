"""Score nested groups of coincident electricity profiles on a shared weather clock."""

from .metrics import nested_sums
from .reduction import reduce_aggregation
from .scoring import (
    Profiles,
    aggregation_sites,
    draw_orders,
    read_profiles,
    score_site,
    select_location,
)
from .specification import AggregationSuite

__all__ = [
    "AggregationSuite",
    "Profiles",
    "aggregation_sites",
    "draw_orders",
    "nested_sums",
    "read_profiles",
    "reduce_aggregation",
    "score_site",
    "select_location",
]
