import os
import h5py
import numpy as np

from ortools.constraint_solver import (
    pywrapcp,
    routing_enums_pb2,
)


SCALING = 10_000


# ============================================================
# Matrix generation
# ============================================================

def generate_cost_matrix(num_nodes, rng):

    matrix = rng.uniform(
        low=0.0,
        high=1.0,
        size=(num_nodes, num_nodes),
    )

    np.fill_diagonal(
        matrix,
        0.0,
    )

    # Metric closure
    for k in range(num_nodes):

        matrix = np.minimum(
            matrix,
            matrix[:, [k]]
            + matrix[[k], :],
        )

    return matrix.astype(
        np.float32
    )


# ============================================================
# OR-Tools
# ============================================================

def solve_atsp(
    matrix,
    time_limit_ms=100,
):

    num_nodes = matrix.shape[0]

    matrix_int = (
        matrix * SCALING
    ).astype(np.int64)

    manager = (
        pywrapcp.RoutingIndexManager(
            num_nodes,
            1,
            0,
        )
    )

    routing = pywrapcp.RoutingModel(
        manager
    )

    def distance_callback(
        from_index,
        to_index,
    ):

        from_node = (
            manager.IndexToNode(
                from_index
            )
        )

        to_node = (
            manager.IndexToNode(
                to_index
            )
        )

        return int(
            matrix_int[
                from_node,
                to_node,
            ]
        )

    transit_idx = (
        routing.RegisterTransitCallback(
            distance_callback
        )
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        transit_idx
    )

    search_params = (
        pywrapcp.DefaultRoutingSearchParameters()
    )

    search_params.first_solution_strategy = (
        routing_enums_pb2
        .FirstSolutionStrategy
        .PATH_CHEAPEST_ARC
    )

    search_params.local_search_metaheuristic = (
        routing_enums_pb2
        .LocalSearchMetaheuristic
        .GUIDED_LOCAL_SEARCH
    )

    search_params.time_limit.FromMilliseconds(
        time_limit_ms
    )

    solution = routing.SolveWithParameters(
        search_params
    )

    if solution is None:
        return None, None

    # --------------------------------------------------------
    # Extract tour
    # --------------------------------------------------------

    index = routing.Start(0)

    tour = []

    while not routing.IsEnd(index):

        tour.append(
            manager.IndexToNode(index)
        )

        index = solution.Value(
            routing.NextVar(index)
        )

    tour = np.asarray(
        tour,
        dtype=np.int32,
    )

    # --------------------------------------------------------
    # Cost of each transition
    # --------------------------------------------------------

    step_costs = np.empty(
        num_nodes,
        dtype=np.float32,
    )

    for i in range(num_nodes):

        from_node = tour[i]

        to_node = tour[
            (i + 1) % num_nodes
        ]

        step_costs[i] = matrix[
            from_node,
            to_node,
        ]

    return tour, step_costs


# ============================================================
# HDF5 information
# ============================================================

def get_dataset_size(
    file_path,
):

    if not os.path.exists(file_path):
        return 0

    with h5py.File(
        file_path,
        "r",
    ) as f:

        if "cost_matrix" not in f:
            raise ValueError(
                f"{file_path} exists but does not "
                "contain 'cost_matrix'."
            )

        return len(
            f["cost_matrix"]
        )


def validate_dataset(
    file_path,
    num_nodes,
):

    if not os.path.exists(file_path):
        return

    with h5py.File(
        file_path,
        "r",
    ) as f:

        required = {
            "cost_matrix",
            "tour",
            "step_costs",
        }

        missing = (
            required - set(f.keys())
        )

        if missing:
            raise ValueError(
                f"{file_path} is missing: "
                f"{missing}"
            )

        stored_nodes = int(
            f.attrs["num_nodes"]
        )

        if stored_nodes != num_nodes:

            raise ValueError(
                f"{file_path} contains "
                f"n={stored_nodes}, but config "
                f"expects n={num_nodes}."
            )


# ============================================================
# Append
# ============================================================

def append_instances_to_hdf5(
    file_path,
    matrices,
    tours,
    step_costs,
    num_nodes,
    base_seed,
):

    num_new = len(matrices)

    if num_new == 0:
        return

    matrices = np.asarray(
        matrices,
        dtype=np.float32,
    )

    tours = np.asarray(
        tours,
        dtype=np.int32,
    )

    step_costs = np.asarray(
        step_costs,
        dtype=np.float32,
    )

    with h5py.File(
        file_path,
        "a",
    ) as f:

        # ----------------------------------------------------
        # New file
        # ----------------------------------------------------

        if "cost_matrix" not in f:

            f.create_dataset(
                "cost_matrix",
                data=matrices,
                maxshape=(
                    None,
                    num_nodes,
                    num_nodes,
                ),
                chunks=True,
                compression="gzip",
            )

            f.create_dataset(
                "tour",
                data=tours,
                maxshape=(
                    None,
                    num_nodes,
                ),
                chunks=True,
                compression="gzip",
            )

            f.create_dataset(
                "step_costs",
                data=step_costs,
                maxshape=(
                    None,
                    num_nodes,
                ),
                chunks=True,
                compression="gzip",
            )

            f.attrs[
                "num_nodes"
            ] = num_nodes

            f.attrs[
                "scaling"
            ] = SCALING

            f.attrs[
                "base_seed"
            ] = base_seed

        # ----------------------------------------------------
        # Existing file
        # ----------------------------------------------------

        else:

            old_size = f[
                "cost_matrix"
            ].shape[0]

            new_size = (
                old_size + num_new
            )

            f["cost_matrix"].resize(
                new_size,
                axis=0,
            )

            f["tour"].resize(
                new_size,
                axis=0,
            )

            f["step_costs"].resize(
                new_size,
                axis=0,
            )

            f[
                "cost_matrix"
            ][old_size:new_size] = matrices

            f[
                "tour"
            ][old_size:new_size] = tours

            f[
                "step_costs"
            ][old_size:new_size] = step_costs


# ============================================================
# Generate missing instances
# ============================================================

def generate_and_solve_atsp_data(
    num_samples,
    num_nodes,
    file_path,
    start_index,
    time_limit_ms=100,
    save_batch_size=100,
    base_seed=42,
):

    directory = os.path.dirname(
        file_path
    )

    if directory:

        os.makedirs(
            directory,
            exist_ok=True,
        )

    matrices = []
    tours = []
    costs_per_step = []

    solved = 0

    print(
        f"Generating {num_samples} new "
        f"ATSP instances with n={num_nodes}"
    )

    while solved < num_samples:

        # Global dataset index
        global_index = (
            start_index + solved
        )

        attempt = 0

        while True:

            # ------------------------------------------------
            # Deterministic but unique seed for this instance
            # ------------------------------------------------

            seed_sequence = (
                np.random.SeedSequence(
                    [
                        base_seed,
                        global_index,
                        attempt,
                    ]
                )
            )

            rng = np.random.default_rng(
                seed_sequence
            )

            matrix = generate_cost_matrix(
                num_nodes=num_nodes,
                rng=rng,
            )

            tour, step_costs = solve_atsp(
                matrix,
                time_limit_ms=time_limit_ms,
            )

            if tour is not None:
                break

            attempt += 1

        matrices.append(
            matrix
        )

        tours.append(
            tour
        )

        costs_per_step.append(
            step_costs
        )

        solved += 1

        # ----------------------------------------------------
        # Write periodically
        # ----------------------------------------------------

        if (
            len(matrices)
            >= save_batch_size
        ):

            append_instances_to_hdf5(
                file_path=file_path,
                matrices=matrices,
                tours=tours,
                step_costs=costs_per_step,
                num_nodes=num_nodes,
                base_seed=base_seed,
            )

            matrices.clear()
            tours.clear()
            costs_per_step.clear()

            print(
                f"Saved {solved}/"
                f"{num_samples} new instances"
            )

    # --------------------------------------------------------
    # Remaining instances
    # --------------------------------------------------------

    if matrices:

        append_instances_to_hdf5(
            file_path=file_path,
            matrices=matrices,
            tours=tours,
            step_costs=costs_per_step,
            num_nodes=num_nodes,
            base_seed=base_seed,
        )

    print(
        f"Finished generating "
        f"{num_samples} new instances."
    )