"""Held-out ablations for Experiment 4 (thesis figures and tables).

The logged final evaluation (``experiment4_continued_*/evaluation.jsonl``)
uses the validation-selected critic inside the pair-exchange solver. This
module re-runs the same solver on the same 20 held-out evaluation instances
with the route search replaced, to separate what the learned critic adds
from what the surrounding exchange framework does:

- ``untrained``: the critic at its seed-42 initialisation (the weights the
  overnight run started from), same search settings and seeds;
- ``two_opt``: every candidate route is improved by directed 2-opt descent
  from the incumbent instead of beam/MCTS;
- ``exact``: every candidate route is solved exactly by Held-Karp dynamic
  programming (an upper reference for a perfect route evaluator).

It also writes post-hoc diagnostics for the logged trained-model routes and
the cached VROOM routes: the cost of the nearest-neighbour initial routes,
the cost after re-sequencing each route exactly (assignment unchanged) and
VROOM started from the model's routes. ``training_reference`` runs the
2-opt variant on every logged training instance, so that the trained
search can be compared per instance over the course of training.

Run from the project root, e.g.::

    python -m Analysis4.exp4_evaluation --method untrained
    python -m Analysis4.exp4_evaluation --method posthoc

Results are appended per instance to ``experiment4_eval/<method>.jsonl``;
an interrupted run continues where it stopped.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .samples import COST_UNITS, DEFAULT_DATASET_PATH, load_or_create_dataset
from . import solver as solver_module
from .solver import PairSearch, initial_routes, route_cost

RUN_DIR = Path("experiment4_continued_20261211_084005")
OUT_DIR = Path("experiment4_eval")
EVAL_SEED = 43  # seed of the continued run; instance i uses seed + 200_000 + i
SIMULATIONS = 8
EXACT_THRESHOLD = 4
INIT_SEED = 42  # torch seed of the overnight run's fresh initialisation


# --------------------------------------------------------------------------
# Classical route solvers
# --------------------------------------------------------------------------

def held_karp(matrix, customers):
    """Exact shortest directed depot tour (depot 0) through ``customers``."""
    customers = tuple(customers)
    n = len(customers)
    if n <= 1:
        return customers
    nodes = np.array(customers)
    depart = matrix[0, nodes]                    # depot -> j
    arrive = matrix[nodes, 0]                    # j -> depot
    inner = matrix[np.ix_(nodes, nodes)]         # i -> j
    full = 1 << n
    dp = np.full((full, n), np.inf)
    parent = np.full((full, n), -1, dtype=np.int64)
    for j in range(n):
        dp[1 << j, j] = depart[j]
    masks = np.arange(full)
    popcount = np.array([bin(m).count("1") for m in range(full)])
    bits = (masks[:, None] >> np.arange(n)) & 1  # (full, n)
    for size in range(2, n + 1):
        group = masks[popcount == size]
        for j in range(n):
            sel = group[bits[group, j] == 1]
            if not len(sel):
                continue
            prev = sel ^ (1 << j)
            cand = dp[prev] + inner[:, j][None, :]   # (len, n) over i
            cand[bits[prev] == 0] = np.inf
            best = np.argmin(cand, axis=1)
            dp[sel, j] = cand[np.arange(len(sel)), best]
            parent[sel, j] = best
    last = int(np.argmin(dp[full - 1] + arrive))
    order = []
    mask = full - 1
    while last >= 0:
        order.append(customers[last])
        previous = int(parent[mask, last])
        mask ^= 1 << last
        last = previous
    return tuple(reversed(order))


def two_opt(matrix, route):
    """Best-improvement directed 2-opt (segment reversal) descent."""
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


class ClassicalPairSearch(PairSearch):
    """Drop-in PairSearch whose route search is a classical solver."""

    route_solver = None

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
        best = type(self).route_solver(self.raw_matrix, incumbent)
        best = min((tuple(incumbent), tuple(best)),
                   key=lambda r: (route_cost(self.raw_matrix, r), r))
        return best, {}, 0


class ExactPairSearch(ClassicalPairSearch):
    route_solver = staticmethod(held_karp)


class TwoOptPairSearch(ClassicalPairSearch):
    route_solver = staticmethod(two_opt)


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------

def _done(path):
    if not path.is_file():
        return set()
    return {json.loads(line)["index"] for line in path.open()}


def run_solver_method(method, matrix, evaluation, out_path, shard=0, num_shards=1):
    import torch

    torch.set_num_threads(1)
    model = None
    if method == "untrained":
        from Analysis3.experiment_config import MODELS
        from Analysis3.models import create_model

        torch.manual_seed(INIT_SEED)
        model = create_model(MODELS["gaussian_rowcol"])
        model.eval()
    else:
        class _NoModel:  # the solver calls model.eval() only
            def eval(self):
                return self

        model = _NoModel()
        solver_module.PairSearch = {
            "exact": ExactPairSearch, "two_opt": TwoOptPairSearch,
        }[method]
    done = set().union(*(_done(p) for p in out_path.parent.glob(f"{method}*.jsonl")))
    if num_shards > 1:
        out_path = out_path.with_name(f"{method}_shard{shard}.jsonl")
    with out_path.open("a") as log:
        for index, nodes in enumerate(evaluation):
            if index in done or index % num_shards != shard:
                continue
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            start = perf_counter()
            result = solver_module.solve(
                costs, model, "cpu", SIMULATIONS, EVAL_SEED + 200_000 + index,
                exact_completion_threshold=EXACT_THRESHOLD, search_workers=1,
            )
            row = {
                "index": index,
                "method": method,
                "cost": result.cost,
                "cost_before_perturbation": result.cost_before_perturbation,
                "sweeps": result.sweeps,
                "tsp_searches": result.tsp_searches,
                "state_evaluations": result.state_evaluations,
                "seconds": perf_counter() - start,
                "routes": [list(map(int, r)) for r in result.routes],
            }
            print(json.dumps(row), file=log, flush=True)
            print(f"{method}: instance {index + 1}/{len(evaluation)} "
                  f"cost {result.cost:.3f}", flush=True)


def run_posthoc(matrix, evaluation, out_path):
    from vrp_shared.models.vroom_solver import solve_vrp_with_vroom

    trained = {
        row["index"]: row
        for row in map(json.loads, (RUN_DIR / "evaluation.jsonl").open())
    }
    vroom_cache = json.loads(
        DEFAULT_DATASET_PATH.with_name(
            "samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json"
        ).read_text()
    )["instances"]
    done = _done(out_path)
    with out_path.open("a") as log:
        for index, nodes in enumerate(evaluation):
            if index in done:
                continue
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            model_routes = [tuple(r) for r in trained[index]["routes"]]
            row = {
                "index": index,
                "initial_cost": sum(route_cost(costs, r)
                                    for r in initial_routes(costs)),
                "trained_cost": sum(route_cost(costs, r) for r in model_routes),
                "trained_resequenced_cost": sum(
                    route_cost(costs, held_karp(costs, r)) for r in model_routes
                ),
            }
            for level in ("1", "5"):
                vroom_routes = [
                    tuple(r) for r in
                    vroom_cache[index]["levels"][level]["routes"].values()
                ]
                row[f"vroom{level}_cost"] = sum(
                    route_cost(costs, r) for r in vroom_routes
                )
                row[f"vroom{level}_resequenced_cost"] = sum(
                    route_cost(costs, held_karp(costs, r)) for r in vroom_routes
                )
                start = perf_counter()
                seeded = solve_vrp_with_vroom(
                    costs, num_vehicles=5, vehicle_capacity=13,
                    cost_scale=COST_UNITS, exploration_level=int(level),
                    nb_threads=1,
                    initial_routes=dict(enumerate(model_routes)),
                )
                row[f"vroom{level}_from_trained_cost"] = sum(
                    route_cost(costs, r) for r in seeded.routes.values()
                )
                row[f"vroom{level}_from_trained_seconds"] = perf_counter() - start
            print(json.dumps(row), file=log, flush=True)
            print(f"posthoc: instance {index + 1}/{len(evaluation)}", flush=True)


def run_training_reference(matrix, out_path):
    """2-opt framework and initial-route costs for every logged training instance."""
    solver_module.PairSearch = TwoOptPairSearch

    class _NoModel:
        def eval(self):
            return self

    runs = [Path("experiment4_overnight_20261209_214456"), RUN_DIR]
    done = {(r["run"], r["index"]) for r in map(json.loads, out_path.open())} \
        if out_path.is_file() else set()
    cumulative = 0
    with out_path.open("a") as log:
        for run_dir in runs:
            for row in map(json.loads, (run_dir / "training.jsonl").open()):
                cumulative += 1
                if (run_dir.name, row["index"]) in done:
                    continue
                nodes = np.array(row["node_ids"])
                costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
                start = perf_counter()
                result = solver_module.solve(costs, _NoModel(), "cpu", 1, 0)
                out = {
                    "run": run_dir.name,
                    "index": row["index"],
                    "cumulative": cumulative,
                    "model_cost": row["cost"],
                    "model_seconds": row["seconds"],
                    "mean_loss": row["mean_loss"],
                    "two_opt_cost": result.cost,
                    "two_opt_seconds": perf_counter() - start,
                    "initial_cost": sum(route_cost(costs, r)
                                        for r in initial_routes(costs)),
                }
                print(json.dumps(out), file=log, flush=True)


# --------------------------------------------------------------------------
# Critic accuracy against the exact remaining cost
# --------------------------------------------------------------------------

CRITIC_CHECKPOINTS = {
    "untrained": None,
    "overnight_best_8": Path("experiment4_overnight_20261209_214456/best_model.pt"),
    "overnight_last_103": Path("experiment4_overnight_20261209_214456/last_model.pt"),
    "continued_best_131": RUN_DIR / "best_model.pt",
    "continued_last_200": RUN_DIR / "last_model.pt",
    "experiment2_supervised": Path(
        "experiments_analysis2/n20_train4000_gaussian_rowcol_none_lr0.0001/best_model.pt"
    ),
}


def exact_remaining_costs(weights, active):
    """V*[(current, visited_bits)] for every state of the route over ``active``.

    ``weights`` is the 20 x 20 context matrix; node 0 is the depot. Visited
    bits use the context indices of ``active`` only.
    """
    active = list(active)
    n = len(active)
    full = (1 << n) - 1
    value = np.full((1 << n, n), np.inf)
    for j in range(n):
        value[full, j] = weights[active[j], 0]
    inner = weights[np.ix_(active, active)]
    for mask in range(full - 1, 0, -1):
        free = [k for k in range(n) if not (mask >> k) & 1]
        nexts = np.array([value[mask | (1 << k), k] for k in free])
        for j in range(n):
            if (mask >> j) & 1:
                value[mask, j] = np.min(inner[j, free] + nexts)
    return value


def run_critic_accuracy(matrix, evaluation, out_path):
    """Score each checkpoint on the states of VROOM level-5 routes."""
    import torch

    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model, initialize_from_pretraining
    from Analysis3.state_utils import make_state

    torch.set_num_threads(4)
    vroom = json.loads(DEFAULT_DATASET_PATH.with_name(
        "samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json").read_text())["instances"]

    # Contexts, exact values and the states to score (model independent).
    contexts = []
    for index, nodes in enumerate(evaluation):
        costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
        for route in vroom[index]["levels"]["5"]["routes"].values():
            route = tuple(route)
            if len(route) < 3:
                continue
            ctx = (0, *sorted(route))
            ctx += tuple(c for c in range(1, len(costs)) if c not in route)[:20 - len(ctx)]
            weights = costs[np.ix_(ctx, ctx)]
            local = {node: i for i, node in enumerate(ctx)}
            active = sorted(local[c] for c in route)
            pos = {node: k for k, node in enumerate(active)}
            value = exact_remaining_costs(weights, active)
            optimal = held_karp(weights, active)
            base = sum(1 << i for i in range(20) if i not in active)
            decisions = []
            mask, bits, current = 0, base, 0
            for step in range(len(optimal) - 1):  # >= 2 customers unvisited
                free = [c for c in active if not (bits >> c) & 1]
                succ = [(c, mask | (1 << pos[c]), bits | (1 << c)) for c in free]
                v_succ = np.array([value[m, pos[c]] for c, m, _ in succ])
                edge = np.array([weights[current, c] for c, _, _ in succ])
                decisions.append({"current": current, "succ": succ,
                                  "v_succ": v_succ, "edge": edge})
                nxt = optimal[step]
                mask |= 1 << pos[nxt]
                bits |= 1 << nxt
                current = nxt
            contexts.append({"instance": index, "weights": weights,
                             "decisions": decisions})

    with out_path.open("w") as log:
        for name, path in CRITIC_CHECKPOINTS.items():
            torch.manual_seed(INIT_SEED)
            model = create_model(MODELS["gaussian_rowcol"])
            if path is not None:
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                if "config" in checkpoint and "num_vehicles" in checkpoint["config"]:
                    model.load_state_dict(checkpoint["model_state_dict"])
                else:
                    initialize_from_pretraining(model, {
                        "mode": "full", "checkpoint": checkpoint, "strict": True,
                        "allow_mean_only": False})
            model.eval()
            torch.manual_seed(0)
            with torch.no_grad():
                for ctx in contexts:
                    m = torch.as_tensor(ctx["weights"], dtype=torch.float32)
                    start = torch.zeros(1, dtype=torch.long)
                    emb = model.encode(make_state(
                        m.unsqueeze(0), start, start,
                        torch.ones_like(m[:1], dtype=torch.bool)))
                    for k, d in enumerate(ctx["decisions"]):
                        count = len(d["succ"])
                        state = make_state(
                            m.unsqueeze(0).expand(count, -1, -1),
                            torch.tensor([c for c, _, _ in d["succ"]]),
                            torch.zeros(count, dtype=torch.long),
                            torch.tensor([[(b >> i) & 1 == 1 for i in range(20)]
                                          for _, _, b in d["succ"]]),
                        )
                        pred = model.value_from_embeddings(
                            state, *(e.expand(count, -1, -1) for e in emb))
                        mu = pred["mean"].reshape(-1).numpy()
                        sigma = pred["std"].reshape(-1).numpy()
                        best = d["edge"] + d["v_succ"]
                        row = {
                            "model": name, "instance": ctx["instance"], "step": k,
                            "unvisited": count,
                            "mu": mu.tolist(), "sigma": sigma.tolist(),
                            "v_star": d["v_succ"].tolist(),
                            "edge": d["edge"].tolist(),
                            "optimal_total": float(best.min()),
                            "model_choice_total": float(best[np.argmin(d["edge"] + mu)]),
                            "nn_choice_total": float(best[np.argmin(d["edge"])]),
                        }
                        print(json.dumps(row), file=log)
            print(f"critic_accuracy: {name} done", flush=True)


# --------------------------------------------------------------------------
# Inference settings: speed against quality for the selected critic
# --------------------------------------------------------------------------

def run_inference_sweep(matrix, evaluation, beam_width, simulations,
                        shard=0, num_shards=1):
    """Evaluate the selected critic with a given beam width and simulations.

    ``simulations=0`` runs the beam (and exact completion) only. Results go
    to ``experiment4_eval/inference/b{beam}_s{sims}[_shard{k}].jsonl``.
    """
    import torch

    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model

    torch.set_num_threads(1)
    torch.manual_seed(INIT_SEED)
    model = create_model(MODELS["gaussian_rowcol"])
    checkpoint = torch.load(RUN_DIR / "best_model.pt", map_location="cpu",
                            weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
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
    folder = OUT_DIR / "inference"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"b{beam_width}_s{simulations}"
    done = set().union(*(_done(p) for p in folder.glob(f"{stem}*.jsonl")))
    out_path = folder / (f"{stem}_shard{shard}.jsonl" if num_shards > 1 else f"{stem}.jsonl")
    with out_path.open("a") as log:
        for index, nodes in enumerate(evaluation):
            if index in done or index % num_shards != shard:
                continue
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            start = perf_counter()
            # _solve_with_executor skips solve()'s check that simulations >= 1.
            result = solver_module._solve_with_executor(
                costs, model, "cpu", simulations, EVAL_SEED + 200_000 + index,
                None, EXACT_THRESHOLD, None,
            )
            row = {
                "index": index, "beam_width": beam_width,
                "simulations": simulations, "cost": result.cost,
                "sweeps": result.sweeps, "encoder_calls": result.encoder_calls,
                "tsp_searches": result.tsp_searches,
                "state_evaluations": result.state_evaluations,
                "seconds": perf_counter() - start,
            }
            print(json.dumps(row), file=log, flush=True)
            print(f"{stem}: instance {index + 1}/{len(evaluation)} "
                  f"cost {result.cost:.3f}", flush=True)


# --------------------------------------------------------------------------
# VROOM's 2-opt operators only, started from a finished solution
# --------------------------------------------------------------------------

CAPACITY = 13


def vroom_two_opt_descent(matrix, routes, capacity=CAPACITY, cost=route_cost):
    """Best-improvement local search with VROOM's three 2-opt operators.

    pyvroom cannot restrict VROOM to chosen operators, so the operators are
    re-implemented as VROOM defines them (cut after position i of route s and
    after position j of route t; -1 cuts before the first customer):

    - intra 2-opt: reverse the segment s[i..k] of one route;
    - 2-opt: s[:i+1] + t[j+1:] and t[:j+1] + s[i+1:] (tails exchanged);
    - reverse 2-opt: s[:i+1] + reversed(t[:j+1]) and
      reversed(s[i+1:]) + t[j+1:].

    Every route keeps at most ``capacity`` customers (unit demand). Returns
    the final routes and the number of accepted moves per operator.
    """
    routes = [tuple(r) for r in routes]
    counts = {"intra_2opt": 0, "2opt": 0, "reverse_2opt": 0}
    while True:
        best_gain, best = 1e-9, None
        for a, route in enumerate(routes):
            base = cost(matrix, route)
            for i in range(len(route) - 1):
                for k in range(i + 1, len(route)):
                    new = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
                    gain = base - cost(matrix, new)
                    if gain > best_gain:
                        best_gain, best = gain, ("intra_2opt", {a: new})
        for a in range(len(routes)):
            for b in range(len(routes)):
                if a == b:
                    continue
                s, t = routes[a], routes[b]
                base = cost(matrix, s) + cost(matrix, t)
                for i in range(-1, len(s)):
                    for j in range(-1, len(t)):
                        moves = [("reverse_2opt",
                                  s[:i + 1] + t[:j + 1][::-1],
                                  s[i + 1:][::-1] + t[j + 1:])]
                        if a < b:  # the tail exchange is symmetric
                            moves.append(("2opt", s[:i + 1] + t[j + 1:],
                                          t[:j + 1] + s[i + 1:]))
                        for name, new_s, new_t in moves:
                            if len(new_s) > capacity or len(new_t) > capacity:
                                continue
                            if new_s == s and new_t == t:
                                continue
                            gain = base - cost(matrix, new_s) - cost(matrix, new_t)
                            if gain > best_gain:
                                best_gain, best = gain, (name, {a: new_s, b: new_t})
        if best is None:
            return routes, counts
        name, changes = best
        counts[name] += 1
        for index, route in changes.items():
            routes[index] = route


def run_vroom_two_opt(matrix, evaluation, out_path):
    """Apply the 2-opt-only search to the end point of every method."""
    trained = {r["index"]: r for r in _jsonl_rows(RUN_DIR / "evaluation.jsonl")}
    vroom = json.loads(DEFAULT_DATASET_PATH.with_name(
        "samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json").read_text())["instances"]
    ablations = {}
    for method in ("untrained", "two_opt", "exact"):
        for path in OUT_DIR.glob(f"{method}*.jsonl"):
            for r in _jsonl_rows(path):
                ablations[(method, r["index"])] = r["routes"]
    with out_path.open("w") as log:
        for index, nodes in enumerate(evaluation):
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            starts = {
                "initial": initial_routes(costs),
                "trained": trained[index]["routes"],
                "untrained": ablations[("untrained", index)],
                "two_opt": ablations[("two_opt", index)],
                "exact": ablations[("exact", index)],
                "vroom1": list(vroom[index]["levels"]["1"]["routes"].values()),
                "vroom5": list(vroom[index]["levels"]["5"]["routes"].values()),
            }
            for name, routes in starts.items():
                routes = [tuple(r) for r in routes if len(r)]
                before = sum(route_cost(costs, r) for r in routes)
                start = perf_counter()
                final, counts = vroom_two_opt_descent(costs, routes)
                row = {"index": index, "start": name, "cost_before": before,
                       "cost_after": sum(route_cost(costs, r) for r in final),
                       "moves": counts, "seconds": perf_counter() - start,
                       "routes": [list(map(int, r)) for r in final]}
                print(json.dumps(row), file=log, flush=True)
            print(f"vroom_two_opt: instance {index + 1}/{len(evaluation)}", flush=True)


def best_single_moves(matrix, routes, capacity=CAPACITY, cost=route_cost):
    """Largest cost decrease of one move, for each of VROOM's operators.

    Operators (Figure lr_vroom_moves plus intra-route 2-opt): relocate one
    customer to its best position in another route; exchange two customers
    between routes in place; Or-opt: move two consecutive customers (either
    orientation) to another route; cross-exchange: swap two-customer
    segments (either orientation) between routes; 2-opt and reverse 2-opt
    between routes; intra-route 2-opt. A gain of 0 means no improving move
    exists, i.e. the solution is a local minimum for that operator.
    """
    routes = [tuple(r) for r in routes]
    rc = [cost(matrix, r) for r in routes]
    gain = dict.fromkeys(("relocate", "exchange", "or_opt", "cross_exchange",
                          "2opt", "reverse_2opt", "intra_2opt"), 0.0)

    def update(name, value):
        if value > gain[name]:
            gain[name] = value

    for a, s in enumerate(routes):
        for i in range(len(s) - 1):
            for k in range(i + 1, len(s)):
                update("intra_2opt",
                       rc[a] - cost(matrix, s[:i] + s[i:k + 1][::-1] + s[k + 1:]))
        for b, t in enumerate(routes):
            if a == b:
                continue
            base = rc[a] + rc[b]
            if len(t) < capacity:
                for i in range(len(s)):
                    ns = s[:i] + s[i + 1:]
                    for q in range(len(t) + 1):
                        update("relocate", base - cost(matrix, ns)
                               - cost(matrix, t[:q] + (s[i],) + t[q:]))
            if len(t) + 2 <= capacity:
                for i in range(len(s) - 1):
                    ns = s[:i] + s[i + 2:]
                    for chain in (s[i:i + 2], s[i:i + 2][::-1]):
                        for q in range(len(t) + 1):
                            update("or_opt", base - cost(matrix, ns)
                                   - cost(matrix, t[:q] + chain + t[q:]))
            for i in range(-1, len(s)):
                for j in range(-1, len(t)):
                    ns, nt = s[:i + 1] + t[:j + 1][::-1], s[i + 1:][::-1] + t[j + 1:]
                    if len(ns) <= capacity and len(nt) <= capacity:
                        update("reverse_2opt", base - cost(matrix, ns) - cost(matrix, nt))
                    if a < b:
                        ns, nt = s[:i + 1] + t[j + 1:], t[:j + 1] + s[i + 1:]
                        if len(ns) <= capacity and len(nt) <= capacity:
                            update("2opt", base - cost(matrix, ns) - cost(matrix, nt))
            if a < b:
                for i, x in enumerate(s):
                    for j, y in enumerate(t):
                        update("exchange", base
                               - cost(matrix, s[:i] + (y,) + s[i + 1:])
                               - cost(matrix, t[:j] + (x,) + t[j + 1:]))
                for i in range(len(s) - 1):
                    for j in range(len(t) - 1):
                        for cs in (s[i:i + 2], s[i:i + 2][::-1]):
                            for ct in (t[j:j + 2], t[j:j + 2][::-1]):
                                update("cross_exchange", base
                                       - cost(matrix, s[:i] + ct + s[i + 2:])
                                       - cost(matrix, t[:j] + cs + t[j + 2:]))
    total = sum(rc)
    return {name: 100 * value / total if value > 1e-9 else 0.0
            for name, value in gain.items()}


def run_operator_check(matrix, evaluation, out_path):
    """Best single move per VROOM operator from every method's end point."""
    rows = _jsonl_rows(OUT_DIR / "vroom_two_opt.jsonl")  # holds all start points
    starts = {}
    trained = {r["index"]: r for r in _jsonl_rows(RUN_DIR / "evaluation.jsonl")}
    vroom = json.loads(DEFAULT_DATASET_PATH.with_name(
        "samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json").read_text())["instances"]
    for index in range(len(evaluation)):
        starts[("trained", index)] = trained[index]["routes"]
        for level in ("1", "5"):
            starts[(f"vroom{level}", index)] = list(
                vroom[index]["levels"][level]["routes"].values())
    for method in ("untrained", "two_opt", "exact"):
        for path in OUT_DIR.glob(f"{method}*.jsonl"):
            for r in _jsonl_rows(path):
                starts[(method, r["index"])] = r["routes"]
    del rows
    with out_path.open("w") as log:
        for (start, index), routes in sorted(starts.items()):
            costs = matrix[np.ix_(evaluation[index], evaluation[index])] / COST_UNITS
            routes = [tuple(r) for r in routes if len(r)]
            row = {"start": start, "index": index,
                   "gain_percent": best_single_moves(costs, routes)}
            print(json.dumps(row), file=log, flush=True)


def run_partition_eval(matrix, evaluation, out_path):
    """Keep each method's partition and solve every route once, exactly.

    This is the evaluation protocol for the partitions: the method decides
    which customers each vehicle serves, and a classical exact TSP solver
    (Held-Karp; optimal for routes of at most 13 customers) orders each
    route once. Afterwards, the local-minimum check is repeated.
    """
    trained = {r["index"]: r for r in _jsonl_rows(RUN_DIR / "evaluation.jsonl")}
    vroom = json.loads(DEFAULT_DATASET_PATH.with_name(
        "samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json").read_text())["instances"]
    starts = {}
    for index, nodes in enumerate(evaluation):
        costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
        starts[("initial", index)] = initial_routes(costs)
        starts[("trained", index)] = trained[index]["routes"]
        for level in ("1", "5"):
            starts[(f"vroom{level}", index)] = list(
                vroom[index]["levels"][level]["routes"].values())
    for method in ("untrained", "two_opt", "exact"):
        for path in OUT_DIR.glob(f"{method}*.jsonl"):
            for r in _jsonl_rows(path):
                starts[(method, r["index"])] = r["routes"]
    with out_path.open("w") as log:
        for (start, index), routes in sorted(starts.items()):
            costs = matrix[np.ix_(evaluation[index], evaluation[index])] / COST_UNITS
            routes = [tuple(r) for r in routes if len(r)]
            t0 = perf_counter()
            solved = [held_karp(costs, r) for r in routes]
            seconds = perf_counter() - t0
            row = {"start": start, "index": index,
                   "cost": sum(route_cost(costs, r) for r in routes),
                   "tsp_cost": sum(route_cost(costs, r) for r in solved),
                   "tsp_seconds": seconds,
                   "gain_percent_after_tsp": best_single_moves(costs, solved),
                   "routes_tsp": [list(map(int, r)) for r in solved]}
            print(json.dumps(row), file=log, flush=True)


def _jsonl_rows(path):
    return [json.loads(line) for line in Path(path).open()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True,
                        choices=("untrained", "two_opt", "exact", "posthoc", "training_reference", "critic_accuracy", "inference", "vroom_two_opt", "operator_check", "partition_eval"))
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=SIMULATIONS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split the instances over processes (index %% n)")
    args = parser.parse_args()
    matrix, _, evaluation = load_or_create_dataset(DEFAULT_DATASET_PATH)
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"{args.method}.jsonl"
    if args.method == "partition_eval":
        run_partition_eval(matrix, evaluation, out_path)
    elif args.method == "operator_check":
        run_operator_check(matrix, evaluation, out_path)
    elif args.method == "vroom_two_opt":
        run_vroom_two_opt(matrix, evaluation, out_path)
    elif args.method == "inference":
        run_inference_sweep(matrix, evaluation, args.beam_width,
                            args.simulations, args.shard, args.num_shards)
    elif args.method == "critic_accuracy":
        run_critic_accuracy(matrix, evaluation, out_path)
    elif args.method == "training_reference":
        run_training_reference(matrix, out_path)
    elif args.method == "posthoc":
        run_posthoc(matrix, evaluation, out_path)
    else:
        run_solver_method(args.method, matrix, evaluation, out_path,
                          args.shard, args.num_shards)


if __name__ == "__main__":
    main()
