"""Black-box evaluator for a fleet plan with one free (longest) route."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite


def free_jump_route_cost(edge_costs: Sequence[float]) -> float:
    """Return one vehicle's route cost after removing its most expensive edge."""
    if not edge_costs:
        raise ValueError("At least one route edge cost is required.")
    if any(not isfinite(cost) or cost < 0 for cost in edge_costs):
        raise ValueError("Edge costs must be finite and non-negative.")
    return float(sum(edge_costs) - max(edge_costs))
