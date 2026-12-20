from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import vroom


DEFAULT_NUM_VEHICLES = 14
DEFAULT_VEHICLE_CAPACITY = 6
DEFAULT_CUSTOMER_DEMAND = 1
DEFAULT_COST_SCALE = 1_000_000


@dataclass(frozen=True)
class VROOMResult:
    """A serializable summary of a VROOM solution."""

    total_cost: float
    routes: Dict[int, Tuple[int, ...]]
    unassigned_nodes: Tuple[int, ...]


def solve_vrp_with_vroom(
    cost_matrix: np.ndarray,
    num_vehicles: int = DEFAULT_NUM_VEHICLES,
    vehicle_capacity: int = DEFAULT_VEHICLE_CAPACITY,
    customer_demand: int = DEFAULT_CUSTOMER_DEMAND,
    cost_scale: int = DEFAULT_COST_SCALE,
    exploration_level: int = 5,
    nb_threads: int = 1,
    initial_routes: Mapping[int, Sequence[int]] | None = None,
) -> VROOMResult:
    """Solve a depot-based capacitated VRP using VROOM.

    Matrix index 0 is the depot; every other matrix index is one customer.
    Vehicles start and end at the depot, and each customer has the same
    delivery demand.
    """
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cost_matrix must be a square 2D matrix.")
    if matrix.shape[0] < 2:
        raise ValueError("cost_matrix must include a depot and at least one customer.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("cost_matrix must contain only finite values.")
    if np.any(matrix < 0):
        raise ValueError("cost_matrix values must be non-negative.")
    if num_vehicles < 1:
        raise ValueError("num_vehicles must be greater than 0.")
    if vehicle_capacity < 1:
        raise ValueError("vehicle_capacity must be greater than 0.")
    if customer_demand < 1:
        raise ValueError("customer_demand must be greater than 0.")
    if cost_scale < 1:
        raise ValueError("cost_scale must be greater than 0.")
    if nb_threads < 1:
        raise ValueError("nb_threads must be greater than 0.")
    if not 0 <= exploration_level <= 5:
        raise ValueError("exploration_level must be between 0 and 5.")

    max_cost = np.iinfo(np.int64).max / cost_scale
    if np.max(matrix) > max_cost:
        raise ValueError("Scaled costs exceed the supported integer range.")

    scaled_matrix = np.rint(matrix * cost_scale).astype(np.int64)
    if initial_routes is not None:
        normalized_routes = {}
        assigned_nodes = []
        for vehicle_id, route in initial_routes.items():
            if isinstance(vehicle_id, bool) or not isinstance(vehicle_id, (int, np.integer)):
                raise ValueError("initial_routes vehicle IDs must be integers.")
            if not 0 <= int(vehicle_id) < num_vehicles:
                raise ValueError("initial_routes contains an unknown vehicle ID.")
            normalized_route = []
            for node_id in route:
                if isinstance(node_id, bool) or not isinstance(node_id, (int, np.integer)):
                    raise ValueError("initial route nodes must be integer customer IDs.")
                node_id = int(node_id)
                if not 1 <= node_id < matrix.shape[0]:
                    raise ValueError("Initial routes may contain customer nodes only.")
                normalized_route.append(node_id)
            if len(normalized_route) * customer_demand > vehicle_capacity:
                raise ValueError("An initial route exceeds vehicle_capacity.")
            normalized_routes[int(vehicle_id)] = tuple(normalized_route)
            assigned_nodes.extend(normalized_route)

        expected_nodes = list(range(1, matrix.shape[0]))
        if sorted(assigned_nodes) != expected_nodes:
            raise ValueError(
                "initial_routes must assign every customer exactly once."
            )
    else:
        normalized_routes = {}

    problem = vroom.Input()
    problem.set_durations_matrix(
        profile="car",
        matrix_input=scaled_matrix.tolist(),
    )
    problem.add_vehicle(
        [
            vroom.Vehicle(
                vehicle_id,
                start=0,
                end=0,
                capacity=[vehicle_capacity],
                steps=[
                    vroom.VehicleStep("single", node_id)
                    for node_id in normalized_routes.get(vehicle_id, ())
                ],
            )
            for vehicle_id in range(num_vehicles)
        ]
    )
    problem.add_job(
        [
            vroom.Job(
                node_id,
                location=node_id,
                delivery=[customer_demand],
            )
            for node_id in range(1, matrix.shape[0])
        ]
    )

    solution = problem.solve(
        exploration_level=exploration_level,
        nb_threads=nb_threads,
    )

    routes = {vehicle_id: [] for vehicle_id in range(num_vehicles)}
    job_steps = solution.routes[solution.routes["type"] == "job"]
    for vehicle_id, stops in job_steps.groupby("vehicle_id", sort=True):
        routes[int(vehicle_id)] = [
            int(node_id) for node_id in stops["location_index"]
        ]

    unassigned_nodes = tuple(
        sorted(int(job.id) for job in solution.unassigned)
    )

    return VROOMResult(
        total_cost=float(solution.summary.cost) / cost_scale,
        routes={
            vehicle_id: tuple(route)
            for vehicle_id, route in routes.items()
        },
        unassigned_nodes=unassigned_nodes,
    )
