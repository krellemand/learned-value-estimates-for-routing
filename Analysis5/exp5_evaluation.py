"""Fair references for Experiment 5 (per-route free-jump objective).

The logged evaluation (``experiment5_200_mps/evaluation.jsonl``) compares the
model's free-jump cost with VROOM's cached *standard* (edge-sum) cost, so its
gaps mix two objectives. This module measures everything under the same
free-jump objective, where each route's cost is its edge sum minus its
largest edge:

- ``posthoc``: free-jump cost of the model's routes and of VROOM's routes
  (levels 1 and 5), and the cost after re-sequencing every route exactly for
  the free-jump objective (assignment unchanged);
- ``two_opt``: the Analysis5 exchange framework with directed 2-opt on the
  free-jump route cost in place of the critic-guided search (no network).
  Not reported in the thesis.
- ``untrained``: the critic at its seed-42 initialisation (the weights the
  run started from), same search settings and seeds as the evaluation;
- ``inference``: the selected critic with a given beam width and number of
  simulations, on CPU with one thread (speed against quality, as in
  ``Analysis4.exp4_evaluation --method inference``);
- ``references``: free-jump cost of VROOM's cached validation routes, of the
  nearest-neighbour initial routes of the evaluation instances, and of VROOM
  level 1 re-run on every logged training instance.

``untrained`` and ``inference`` take ``--shard``/``--num-shards`` and continue
where an interrupted run stopped.

Run from the project root, e.g. ``python -m Analysis5.exp5_evaluation
--method two_opt``. Results go to ``experiment5_eval/<method>.jsonl``.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from Analysis4.exp4_evaluation import held_karp
from Analysis4.samples import COST_UNITS, load_or_create_dataset
from . import solver as solver_module
from .solver import PairSearch, initial_routes, route_cost

DATASET = Path("Analysis5/data/samples_fixed_depot.npz")
VROOM_EVAL = Path("Analysis5/data/samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json")
RUN_DIR = Path("experiment5_200_mps")
OUT_DIR = Path("experiment5_eval")
EVAL_SEED = 42  # seed of experiment5_200_mps; instance i uses seed + 200_000 + i
INIT_SEED = 42  # torch seed of the run's fresh initialisation
SIMULATIONS = 8
EXACT_THRESHOLD = 4
VROOM_VALIDATION = DATASET.with_name(
    "samples_fixed_depot_vroom_validation_5vehicles_cap13.json")


def standard_route_cost(matrix, route):
    path = (0, *route, 0)
    return float(sum(matrix[a, b] for a, b in zip(path, path[1:])))


def exact_free_jump(matrix, route):
    """Route order minimising edge sum minus largest edge, exactly.

    Dropping the largest edge equals choosing one free edge, so the optimum
    is the best, over every possible edge e, of the shortest tour forced to
    use e, minus the cost of e. An edge is forced by giving it a large
    negative cost in Held-Karp.
    """
    route = tuple(route)
    if len(route) <= 1:
        return route
    nodes = (0, *route)
    big = 10.0 * float(matrix[np.ix_(nodes, nodes)].sum()) + 1.0
    best = (route_cost(matrix, route), route)
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            forced = np.array(matrix, dtype=float, copy=True)
            forced[u, v] -= big
            order = held_karp(forced, route)
            cost = route_cost(matrix, order)
            if cost < best[0] - 1e-12:
                best = (cost, order)
    return best[1]


def two_opt(matrix, route):
    """Best-improvement directed 2-opt on the free-jump route cost."""
    route = tuple(route)
    best_cost = route_cost(matrix, route)
    while True:
        best_move = None
        for i in range(len(route) - 1):
            for k in range(i + 1, len(route)):
                candidate = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
                cost = route_cost(matrix, candidate)
                if cost < best_cost - 1e-9:
                    best_cost, best_move = cost, candidate
        if best_move is None:
            return route
        route = best_move


class TwoOptPairSearch(PairSearch):
    def __init__(self, model, matrix, customers, device, simulations, seed,
                 optimizer, exact_completion_threshold, executor):
        self.model = None
        self.raw_matrix = matrix
        self.optimizer = None
        self.executor = None
        self.nodes = (0, *sorted(customers))
        self.index = {node: i for i, node in enumerate(self.nodes)}
        self.targets = {}
        self.evaluations = 0
        self.states_scored = 0
        self.routes = {}

    def _solve_uncached(self, incumbent):
        best = min((tuple(incumbent), two_opt(self.raw_matrix, incumbent)),
                   key=lambda r: (route_cost(self.raw_matrix, r), r))
        return best, {}, 0


def _instances():
    matrix, _, evaluation = load_or_create_dataset(DATASET)
    for index, nodes in enumerate(evaluation):
        yield index, nodes, matrix[np.ix_(nodes, nodes)] / COST_UNITS


def run_two_opt(out_path):
    class _NoModel:
        def eval(self):
            return self

    solver_module.PairSearch = TwoOptPairSearch
    with out_path.open("w") as log:
        for index, _, costs in _instances():
            start = perf_counter()
            result = solver_module._solve_with_executor(
                costs, _NoModel(), "cpu", 1, EVAL_SEED + 200_000 + index,
                None, 4, None)
            row = {"index": index, "cost": result.cost,
                   "standard_cost": sum(standard_route_cost(costs, r)
                                        for r in result.routes),
                   "seconds": perf_counter() - start,
                   "routes": [list(map(int, r)) for r in result.routes]}
            print(json.dumps(row), file=log, flush=True)
            print(f"two_opt: instance {index + 1}", flush=True)


def run_posthoc(out_path):
    model = {r["index"]: r for r in map(json.loads, (RUN_DIR / "evaluation.jsonl").open())}
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    with out_path.open("w") as log:
        for index, _, costs in _instances():
            sets = {"model": [tuple(r) for r in model[index]["routes"]]}
            for level in ("1", "5"):
                sets[f"vroom{level}"] = [
                    tuple(r) for r in vroom[index]["levels"][level]["routes"].values()]
            row = {"index": index, "model_seconds": model[index]["seconds"]}
            for name, routes in sets.items():
                row[f"{name}_cost"] = sum(route_cost(costs, r) for r in routes)
                row[f"{name}_standard_cost"] = sum(
                    standard_route_cost(costs, r) for r in routes)
                start = perf_counter()
                row[f"{name}_resequenced_cost"] = sum(
                    route_cost(costs, exact_free_jump(costs, r)) for r in routes)
                row[f"{name}_resequence_seconds"] = perf_counter() - start
            for level in ("1", "5"):
                row[f"vroom{level}_seconds"] = vroom[index]["levels"][level]["seconds"]
            print(json.dumps(row), file=log, flush=True)
            print(f"posthoc: instance {index + 1}", flush=True)


def _done(paths):
    return {json.loads(line)["index"] for p in paths if p.is_file()
            for line in p.open()}


def _load_model(checkpoint):
    """Free-jump critic as built by ``run_experiment`` (seed 42), on CPU."""
    import torch

    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model
    from Analysis3_VR_setting_free_jump.model import GaussianFreeJumpValueCritic

    torch.set_num_threads(1)
    torch.manual_seed(INIT_SEED)
    model = GaussianFreeJumpValueCritic(create_model(MODELS["gaussian_rowcol"]))
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def run_search(stem, model, beam_width, simulations, shard, num_shards):
    """Run the solver with ``model`` on the evaluation instances."""
    solver_module.BEAM_WIDTH = beam_width
    if simulations == 0:
        # SearchConfig requires >= 1 simulation; validate with one, then
        # run none, so that only the beam (and exact completion) remains.
        base = solver_module.SearchConfig

        def beam_only_config(**kwargs):
            config = base(**{**kwargs, "num_simulations": 1})
            config.num_simulations = 0
            return config

        solver_module.SearchConfig = beam_only_config
    folder = OUT_DIR / ("inference" if stem.startswith("b") else ".")
    folder.mkdir(parents=True, exist_ok=True)
    done = _done(folder.glob(f"{stem}.jsonl")) | _done(folder.glob(f"{stem}_shard*.jsonl"))
    out_path = folder / (f"{stem}_shard{shard}.jsonl" if num_shards > 1 else f"{stem}.jsonl")
    with out_path.open("a") as log:
        for index, _, costs in _instances():
            if index in done or index % num_shards != shard:
                continue
            start = perf_counter()
            # _solve_with_executor skips solve()'s check that simulations >= 1.
            result = solver_module._solve_with_executor(
                costs, model, "cpu", simulations, EVAL_SEED + 200_000 + index,
                None, EXACT_THRESHOLD, None)
            row = {"index": index, "beam_width": beam_width,
                   "simulations": simulations, "cost": result.cost,
                   "standard_cost": sum(standard_route_cost(costs, r)
                                        for r in result.routes),
                   "cost_before_perturbation": result.cost_before_perturbation,
                   "sweeps": result.sweeps,
                   "encoder_calls": result.encoder_calls,
                   "tsp_searches": result.tsp_searches,
                   "state_evaluations": result.state_evaluations,
                   "seconds": perf_counter() - start,
                   "routes": [list(map(int, r)) for r in result.routes]}
            print(json.dumps(row), file=log, flush=True)
            print(f"{stem}: instance {index + 1} cost {result.cost:.3f}", flush=True)


def run_references(out_dir):
    """VROOM and initial-route references under the free-jump objective."""
    from vrp_shared.models.vroom_solver import solve_vrp_with_vroom

    matrix, validation, _ = load_or_create_dataset(DATASET)
    vroom_val = json.loads(VROOM_VALIDATION.read_text())["instances"]
    rows = []
    for index, nodes in enumerate(validation):
        costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
        row = {"index": index}
        for level, entry in vroom_val[index]["levels"].items():
            routes = [tuple(r) for r in entry["routes"].values()]
            row[f"vroom{level}_cost"] = sum(route_cost(costs, r) for r in routes)
            row[f"vroom{level}_standard_cost"] = sum(
                standard_route_cost(costs, r) for r in routes)
        rows.append(row)
    (out_dir / "validation_reference.json").write_text(json.dumps(rows, indent=1))

    with (out_dir / "initial_routes.jsonl").open("w") as log:
        for index, _, costs in _instances():
            routes = initial_routes(costs)
            print(json.dumps({
                "index": index,
                "cost": sum(route_cost(costs, r) for r in routes),
                "standard_cost": sum(standard_route_cost(costs, r) for r in routes),
            }), file=log)

    with (out_dir / "training_reference.jsonl").open("w") as log:
        for row in map(json.loads, (RUN_DIR / "training.jsonl").open()):
            nodes = np.array(row["node_ids"])
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            start = perf_counter()
            vroom = solve_vrp_with_vroom(
                costs, num_vehicles=5, vehicle_capacity=13,
                cost_scale=COST_UNITS, exploration_level=1, nb_threads=1)
            routes = [tuple(r) for r in vroom.routes.values()]
            print(json.dumps({
                "index": row["index"],
                "model_cost": row["cost"],
                "model_standard_cost": sum(standard_route_cost(costs, r)
                                           for r in row["routes"]),
                "mean_loss": row["mean_loss"],
                "model_seconds": row["seconds"],
                "vroom1_cost": sum(route_cost(costs, r) for r in routes),
                "vroom1_standard_cost": sum(standard_route_cost(costs, r)
                                            for r in routes),
                "vroom1_seconds": perf_counter() - start,
                "initial_cost": sum(route_cost(costs, r)
                                    for r in initial_routes(costs)),
            }), file=log, flush=True)
    print("references: done", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=(
        "two_opt", "posthoc", "untrained", "inference", "references"))
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=SIMULATIONS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split the instances over processes (index %% n)")
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"{args.method}.jsonl"
    if args.method == "untrained":
        run_search("untrained", _load_model(None), 4, SIMULATIONS,
                   args.shard, args.num_shards)
    elif args.method == "inference":
        run_search(f"b{args.beam_width}_s{args.simulations}",
                   _load_model(RUN_DIR / "best_model.pt"), args.beam_width,
                   args.simulations, args.shard, args.num_shards)
    elif args.method == "references":
        run_references(OUT_DIR)
    else:
        (run_two_opt if args.method == "two_opt" else run_posthoc)(out_path)


if __name__ == "__main__":
    main()
