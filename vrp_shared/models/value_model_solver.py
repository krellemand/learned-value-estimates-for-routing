"""Use a pretrained 20-node ATSP value model to construct short VRP routes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


DEFAULT_VALUE_CHECKPOINT = (
    "experiments_analysis3_value/"
    "n20_gaussian_rowcol_best_pretrained_24h_batch32/best_model.pt"
)


@dataclass(frozen=True)
class ValueModelVRPResult:
    """A capacitated VRP solution and diagnostics from value-guided search."""

    total_cost: float
    routes: Dict[int, Tuple[int, ...]]
    unassigned_nodes: Tuple[int, ...]
    candidate_pools: Dict[int, Tuple[int, ...]]
    encoder_calls: int
    model_evaluations: int
    exchange_moves_evaluated: int


def load_pretrained_value_model(
    checkpoint: str | Path = DEFAULT_VALUE_CHECKPOINT,
    model_name: str = "gaussian_rowcol",
    device: str | torch.device | None = None,
):
    """Load a compatible Analysis3 Gaussian value model checkpoint."""
    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model, initialize_from_pretraining

    if model_name not in MODELS:
        raise ValueError(f"Unknown Analysis3 model {model_name!r}.")
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Value-model checkpoint not found: {checkpoint_path}")

    model = create_model(MODELS[model_name])
    initialize_from_pretraining(
        model,
        {
            "mode": "full",
            "checkpoint": str(checkpoint_path),
            "strict": True,
            "allow_mean_only": False,
        },
    )
    if device is not None:
        model = model.to(device)
    return model.eval()


def _validate_matrix(cost_matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cost_matrix must be a square 2D matrix.")
    if matrix.shape[0] < 2:
        raise ValueError("cost_matrix must include a depot and at least one customer.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("cost_matrix must contain only finite values.")
    if np.any(matrix < 0):
        raise ValueError("cost_matrix values must be non-negative.")
    return matrix


def _initial_partition(
    matrix: np.ndarray,
    num_vehicles: int,
    vehicle_capacity: int,
) -> list[list[int]]:
    customers = set(range(1, matrix.shape[0]))
    if len(customers) > num_vehicles * vehicle_capacity:
        raise ValueError(
            "The fleet capacity is insufficient to serve every customer."
        )

    routes = []
    for _ in range(num_vehicles):
        route = []
        current = 0
        while customers and len(route) < vehicle_capacity:
            next_node = min(customers, key=lambda node: (matrix[current, node], node))
            customers.remove(next_node)
            route.append(next_node)
            current = next_node
        routes.append(route)
    return routes


def _build_candidate_pools(
    matrix: np.ndarray,
    routes: list[list[int]],
    model_num_nodes: int,
) -> list[Tuple[int, ...]]:
    max_customers = min(model_num_nodes - 1, matrix.shape[0] - 1)
    pools = []
    for route in routes:
        pool = list(route)
        anchors = route or [0]
        extra_nodes = (node for node in range(1, matrix.shape[0]) if node not in pool)
        nearest = sorted(
            extra_nodes,
            key=lambda node: (
                min(
                    min(matrix[anchor, node], matrix[node, anchor])
                    for anchor in anchors
                ),
                node,
            ),
        )
        pool.extend(nearest[:max_customers - len(pool)])
        pools.append(tuple(pool))
    return pools


def _route_cost(matrix: np.ndarray, route: Tuple[int, ...] | list[int]) -> float:
    if not route:
        return 0.0
    total = matrix[0, route[0]]
    total += sum(matrix[left, right] for left, right in zip(route, route[1:]))
    return float(total + matrix[route[-1], 0])


def _best_insertion(
    matrix: np.ndarray,
    route: Tuple[int, ...],
    node: int,
) -> Tuple[int, ...]:
    candidates = [
        route[:index] + (node,) + route[index:]
        for index in range(len(route) + 1)
    ]
    return min(candidates, key=lambda candidate: (_route_cost(matrix, candidate), candidate))


class _VehicleValueSearch:
    """One local 20-node graph; changing route state reuses its embeddings."""

    def __init__(
        self,
        model,
        global_matrix: np.ndarray,
        candidate_nodes: Tuple[int, ...],
        device: torch.device,
        uncertainty_beta: float,
    ):
        self.model = model
        self.nodes = (0,) + candidate_nodes
        self.local_index = {node: index for index, node in enumerate(self.nodes)}
        local_matrix = global_matrix[np.ix_(self.nodes, self.nodes)]
        self.matrix = torch.as_tensor(local_matrix, dtype=torch.float32, device=device)
        self.device = device
        self.uncertainty_beta = uncertainty_beta
        self.model_evaluations = 0

        graph_state = {
            "cost_matrix": self.matrix.unsqueeze(0),
            "current_node": torch.zeros(1, dtype=torch.long, device=device),
            "start_node": torch.zeros(1, dtype=torch.long, device=device),
            "visited_mask": torch.ones(
                (1, len(self.nodes)), dtype=torch.bool, device=device
            ),
        }
        embeddings = model.encode(graph_state)
        if not isinstance(embeddings, (tuple, list)) or len(embeddings) != 2:
            raise TypeError("The value model encoder must return row and column embeddings.")
        self.row_embeddings, self.col_embeddings = embeddings

    def _score_partial_states(self, states, active_local):
        count = len(states)
        current_nodes = []
        masks = []
        for path, _ in states:
            current_nodes.append(path[-1])
            visited = torch.ones(len(self.nodes), dtype=torch.bool)
            for node in active_local:
                visited[node] = False
            for local_node in path:
                visited[local_node] = True
            masks.append(visited)

        td = {
            "cost_matrix": self.matrix.unsqueeze(0).expand(count, -1, -1),
            "current_node": torch.tensor(
                current_nodes, dtype=torch.long, device=self.device
            ),
            "start_node": torch.zeros(count, dtype=torch.long, device=self.device),
            "visited_mask": torch.stack(masks).to(self.device),
        }
        predictions = self.model.value_from_embeddings(
            td,
            self.row_embeddings.expand(count, -1, -1),
            self.col_embeddings.expand(count, -1, -1),
        )
        means = predictions["mean"].reshape(-1)
        stds = predictions["std"].reshape(-1)
        if (
            means.numel() != count
            or stds.numel() != count
            or not torch.isfinite(means).all()
            or not torch.isfinite(stds).all()
            or (stds <= 0).any()
        ):
            raise FloatingPointError("Value model returned invalid mean/std predictions.")
        self.model_evaluations += count
        return means.detach().cpu().tolist(), stds.detach().cpu().tolist()

    def solve_route(
        self,
        active_nodes: Tuple[int, ...] | list[int],
        beam_width: int,
    ) -> Tuple[Tuple[int, ...], float]:
        active_local = tuple(self.local_index[node] for node in active_nodes)
        frontier = [((0,), 0.0, 0.0)]
        completed = []

        while frontier and len(frontier[0][0]) - 1 < len(active_local):
            candidates = []
            partial_states = []
            for path, travelled, _ in frontier:
                used = set(path)
                for node in active_local:
                    if node in used:
                        continue
                    edge_cost = float(self.matrix[path[-1], node].item())
                    new_path = path + (node,)
                    new_cost = travelled + edge_cost
                    if len(new_path) - 1 == len(active_local):
                        total = new_cost + float(self.matrix[node, 0].item())
                        completed.append((new_path, total, total))
                    else:
                        partial_states.append((new_path, new_cost))
                        candidates.append((new_path, new_cost))

            if not partial_states:
                break
            means, stds = self._score_partial_states(partial_states, active_local)
            scored = [
                (path, travelled, travelled + mean - self.uncertainty_beta * std)
                for (path, travelled), mean, std in zip(candidates, means, stds)
            ]
            frontier = sorted(scored, key=lambda item: (item[2], item[0]))[:beam_width]

        if not completed:
            if active_local:
                raise RuntimeError("Value-guided search failed to complete a route.")
            return (), 0.0

        best_path, best_cost, _ = min(completed, key=lambda item: (item[1], item[0]))
        return tuple(self.nodes[node] for node in best_path[1:]), float(best_cost)


def _exchange_candidates(
    matrix: np.ndarray,
    routes: list[Tuple[int, ...]],
    pools: list[Tuple[int, ...]],
    vehicle_capacity: int,
):
    candidates = []
    route_costs = [_route_cost(matrix, route) for route in routes]
    for left in range(len(routes)):
        for right in range(left + 1, len(routes)):
            left_route, right_route = routes[left], routes[right]

            if len(right_route) < vehicle_capacity:
                for node in left_route:
                    if node not in pools[right]:
                        continue
                    new_left = tuple(item for item in left_route if item != node)
                    new_right = _best_insertion(matrix, right_route, node)
                    delta = (
                        _route_cost(matrix, new_left)
                        + _route_cost(matrix, new_right)
                        - route_costs[left]
                        - route_costs[right]
                    )
                    candidates.append((delta, left, right, new_left, new_right))

            if len(left_route) < vehicle_capacity:
                for node in right_route:
                    if node not in pools[left]:
                        continue
                    new_left = _best_insertion(matrix, left_route, node)
                    new_right = tuple(item for item in right_route if item != node)
                    delta = (
                        _route_cost(matrix, new_left)
                        + _route_cost(matrix, new_right)
                        - route_costs[left]
                        - route_costs[right]
                    )
                    candidates.append((delta, left, right, new_left, new_right))

            for left_index, left_node in enumerate(left_route):
                for right_index, right_node in enumerate(right_route):
                    if left_node not in pools[right] or right_node not in pools[left]:
                        continue
                    new_left = list(left_route)
                    new_right = list(right_route)
                    new_left[left_index], new_right[right_index] = right_node, left_node
                    new_left, new_right = tuple(new_left), tuple(new_right)
                    delta = (
                        _route_cost(matrix, new_left)
                        + _route_cost(matrix, new_right)
                        - route_costs[left]
                        - route_costs[right]
                    )
                    candidates.append((delta, left, right, new_left, new_right))

    return sorted(candidates, key=lambda item: (item[0], item[1], item[2], item[3], item[4]))


def solve_vrp_with_value_model(
    cost_matrix: np.ndarray,
    value_model,
    num_vehicles: int = 14,
    vehicle_capacity: int = 6,
    model_num_nodes: int = 20,
    beam_width: int = 4,
    uncertainty_beta: float = 0.0,
    max_exchange_rounds: int = 1,
    max_exchange_candidates: int = 64,
) -> ValueModelVRPResult:
    """Solve a unit-demand capacitated VRP using a pretrained ATSP value model.

    Each vehicle gets its assigned customers plus nearby customers, up to
    ``model_num_nodes - 1``. Other candidates stay in the local matrix but are
    marked visited in the value state, so only the short assigned route remains.
    """
    matrix = _validate_matrix(cost_matrix)
    if num_vehicles < 1 or vehicle_capacity < 1:
        raise ValueError("num_vehicles and vehicle_capacity must be positive.")
    if model_num_nodes < 2 or beam_width < 1:
        raise ValueError("model_num_nodes must be >= 2 and beam_width must be positive.")
    if model_num_nodes < vehicle_capacity + 1:
        raise ValueError("model_num_nodes must fit the depot and a full vehicle route.")
    if uncertainty_beta < 0:
        raise ValueError("uncertainty_beta must be non-negative.")
    if max_exchange_rounds < 0 or max_exchange_candidates < 1:
        raise ValueError("Exchange rounds must be non-negative and candidate limit positive.")

    routes = _initial_partition(matrix, num_vehicles, vehicle_capacity)
    pools = _build_candidate_pools(matrix, routes, model_num_nodes)
    try:
        device = next(value_model.parameters()).device
    except (AttributeError, StopIteration):
        device = torch.device("cpu")

    previous_training = value_model.training
    value_model.eval()
    try:
        with torch.no_grad():
            contexts = [
                _VehicleValueSearch(
                    value_model, matrix, pool, device, uncertainty_beta
                )
                for pool in pools
            ]
            routes = [
                contexts[index].solve_route(route, beam_width)[0]
                for index, route in enumerate(routes)
            ]
            route_costs = [
                _route_cost(matrix, route) for route in routes
            ]
            exchange_moves_evaluated = 0

            for _ in range(max_exchange_rounds):
                candidates = _exchange_candidates(
                    matrix, routes, pools, vehicle_capacity
                )[:max_exchange_candidates]
                best = None
                current_total = sum(route_costs)
                best_total = current_total
                for _, left, right, new_left, new_right in candidates:
                    exchange_moves_evaluated += 1
                    left_route, left_cost = contexts[left].solve_route(
                        new_left, beam_width
                    )
                    right_route, right_cost = contexts[right].solve_route(
                        new_right, beam_width
                    )
                    trial_total = (
                        current_total
                        - route_costs[left]
                        - route_costs[right]
                        + left_cost
                        + right_cost
                    )
                    if trial_total < best_total - 1e-9:
                        best_total = trial_total
                        best = (left, right, left_route, right_route, left_cost, right_cost)

                if best is None:
                    break
                left, right, left_route, right_route, left_cost, right_cost = best
                routes[left], routes[right] = left_route, right_route
                route_costs[left], route_costs[right] = left_cost, right_cost

            return ValueModelVRPResult(
                total_cost=float(sum(route_costs)),
                routes={vehicle: route for vehicle, route in enumerate(routes)},
                unassigned_nodes=(),
                candidate_pools={
                    vehicle: pool for vehicle, pool in enumerate(pools)
                },
                encoder_calls=len(contexts),
                model_evaluations=sum(
                    context.model_evaluations for context in contexts
                ),
                exchange_moves_evaluated=exchange_moves_evaluated,
            )
    finally:
        value_model.train(previous_training)
