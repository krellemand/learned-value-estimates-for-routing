"""Budget-limited route search: an exploratory follow-up to Experiment 4.

Hypothesis tested: when a route search may evaluate only K complete
orderings of a candidate route, the critic-guided construction, which builds
a route from the depot and ignores the incumbent order, finds better routes
than 2-opt, which improves the incumbent order step by step. And if so, is
the advantage due to the learned values or to construction from scratch?

Budget unit: one *route evaluation* is the exact cost of one complete
ordering of a candidate route. The incumbent's cost is known to every method
for free (the framework already computes it when it preselects the moves).
Not counted: the value-head evaluations and the edge costs of partial routes
that the construction uses. These are reported separately, so the experiment
measures evaluation efficiency, not computational efficiency.

Route searches compared, each returning the cheapest ordering it evaluated:

- ``2opt_bi``: best-improvement directed 2-opt, the thesis's 2-opt variant
  (same move order), stopped after K evaluations;
- ``2opt_fi``: first-improvement 2-opt, moves scanned in a random order;
- ``reloc2opt_fi``: first-improvement 2-opt plus relocation of one customer
  (the intra-route moves that VROOM also has), random scan order;
- ``trained`` / ``untrained`` / ``zero``: the thesis beam/MCTS construction
  with the selected critic, the critic at its initialisation, and the zero
  critic of Experiment 3 (predicts 0 remaining cost: no learning, the search
  compares known partial costs). K <= 4: a beam of width K; K > 4: the beam
  of width 4 and K - 4 MCTS simulations, as in the thesis (8 simulations
  is K = 12). Exact suffix enumeration is off so that every complete
  ordering is counted.

Parts (run from the project root):

    python -m Analysis4.exp4_budget collect          # sample route problems
    python -m Analysis4.exp4_budget routes --shard 0 --num-shards 8
    python -m Analysis4.exp4_budget verify           # framework reproduces 2-opt
    python -m Analysis4.exp4_budget solver --method 2opt_fi --budget 12

Two budget units are used. In the ``solver`` part, one *route search* (one
tree search, one 2-opt descent or one Held-Karp solve of a candidate route)
is one evaluation of the outer framework; the cost after every pair visit is
logged against the cumulative number of route searches, and against the
number of 2-opt moves, so that 2-opt can also be charged per move. In the
``routes`` part, K counts complete orderings inside one route search.

``collect`` records the candidate-route problems that the 2-opt variant of
the Experiment 4 solver meets on the 20 evaluation instances (context nodes
and incumbent order) and samples 15 per instance. ``routes`` runs every route
search on every sampled problem from six initial orderings: the solver's own
incumbent, the optimal order (Held-Karp), the optimal order after 1, 3 and 6
random swaps, and a random order. ``solver`` runs the full exchange solver
with every route search limited to K route evaluations and logs the solution
cost after every pair visit. Results go to ``experiment4_budget/``.
"""

import argparse
import json
import random
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import BEAM_WIDTH, MAX_EXCHANGE_ROUNDS, MODEL_NUM_NODES
from .exp4_evaluation import (
    EVAL_SEED, INIT_SEED, RUN_DIR, ClassicalPairSearch, held_karp,
)
from .samples import COST_UNITS, DEFAULT_DATASET_PATH, load_or_create_dataset
from . import solver as solver_module
from .solver import (
    PairSearch, _perturb_routes, exchange_candidates, initial_routes,
    route_cost, select_exchange_nodes,
)

OUT_DIR = Path("experiment4_budget")
PROBLEMS_PER_INSTANCE = 15
K_GRID = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
K_MAX = K_GRID[-1]
UNLIMITED = 10 ** 9
CLASSICAL = ("2opt_bi", "2opt_fi", "reloc2opt_fi")
CRITICS = ("trained", "untrained", "zero")
INITS = ("solver", "optimal", "swap1", "swap3", "swap6", "random")


# --------------------------------------------------------------------------
# Classical route searches with a budget of complete route evaluations
# --------------------------------------------------------------------------

def _cost(weights, route):
    total, previous = 0.0, 0
    for node in route:
        total += weights[previous][node]
        previous = node
    return total + weights[previous][0]


def _two_opt_moves(n):
    return [("rev", i, k) for i in range(n - 1) for k in range(i + 1, n)]


def _relocate_moves(n):
    # |i - j| = 1 is an adjacent swap, already a 2-opt move of length 2.
    return [("rel", i, j) for i in range(n) for j in range(n) if abs(i - j) >= 2]


def _apply(route, move):
    kind, i, j = move
    if kind == "rev":
        return route[:i] + route[i:j + 1][::-1] + route[j + 1:]
    rest = route[:i] + route[i + 1:]
    return rest[:j] + (route[i],) + rest[j:]


def classical_search(weights, route, method, budget, rng=None):
    """Run a classical route search with at most ``budget`` evaluations.

    Returns ``(trace, best_route, evaluations, converged)``; ``trace[e - 1]``
    is the cheapest cost found after ``e`` evaluations (incumbent included).
    """
    route = tuple(route)
    current = _cost(weights, route)
    n = len(route)
    moves = _two_opt_moves(n)
    if method == "reloc2opt_fi":
        moves = moves + _relocate_moves(n)
    trace = []
    if n < 2:
        return trace, route, 0, True
    used = 0
    if method == "2opt_bi":  # the thesis's two_opt, cut after ``budget``
        while used < budget:
            best_cost, best_route = current, None
            for move in moves:
                if used >= budget:
                    break
                candidate = _apply(route, move)
                cost = _cost(weights, candidate)
                used += 1
                if cost < best_cost - 1e-9:
                    best_cost, best_route = cost, candidate
                trace.append(best_cost)
            if best_route is None:
                return trace, route, used, used < budget or len(trace) % len(moves) == 0
            route, current = best_route, best_cost
        return trace, route, used, False
    order = list(range(len(moves)))
    (rng or random.Random(0)).shuffle(order)
    position = failures = 0
    while used < budget and failures < len(order):
        candidate = _apply(route, moves[order[position]])
        position = (position + 1) % len(order)
        cost = _cost(weights, candidate)
        used += 1
        if cost < current - 1e-9:
            route, current, failures = candidate, cost, 0
        else:
            failures += 1
        trace.append(current)
    return trace, route, used, failures >= len(order)


# --------------------------------------------------------------------------
# Critic-guided construction with a budget of complete route evaluations
# --------------------------------------------------------------------------

class ZeroCritic:
    """Predicts a remaining cost of zero for every state (Experiment 3)."""

    def eval(self):
        return self

    def encode(self, state):
        import torch

        n = state["cost_matrix"].shape[-1]
        return torch.zeros(1, n, 1), torch.zeros(1, n, 1)

    def value_from_embeddings(self, state, *_):
        import torch

        k = state["current_node"].shape[0]
        return {"mean": torch.zeros(k), "std": torch.ones(k)}


def load_critic(name):
    import torch

    if name == "zero":
        return ZeroCritic()
    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model

    torch.manual_seed(INIT_SEED)
    model = create_model(MODELS["gaussian_rowcol"])
    if name == "trained":
        checkpoint = torch.load(RUN_DIR / "best_model.pt", map_location="cpu",
                                weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _settings(active, simulations, seed):
    from Analysis3.search import SearchConfig

    return SearchConfig(
        num_simulations=max(simulations, 1),
        max_tree_depth=len(active),
        max_children=None,
        max_state_evaluations=UNLIMITED,
        epsilon_rollout=0.15,
        epsilon_tree=0.10,
        seed=seed,
        active_nodes=active,
    )


def _beam(context, root, active, width):
    from Analysis3.search import _Node

    frontier = [root]
    for _ in active:
        successors = []
        for node in frontier:
            for action, (estimate, _, _) in context.score_children(node).items():
                child = _Node(node.path + (action,), node.bits | (1 << action),
                              node.g + context.weights[node.path[-1]][action])
                successors.append((estimate, child.path, child))
        frontier = [child for _, _, child in sorted(successors)[:width]]
    return [node.path for node in frontier]


def construct(evaluator, search_matrix, active, budget, seed, on_tour=None):
    """Beam (width min(K, 4)) plus K - 4 MCTS simulations, as in the thesis.

    Returns ``(tours, value_evaluations)``; ``tours`` lists the complete
    context tours in the order they were evaluated (one per evaluation).
    ``on_tour(tour, value_evaluations)`` is called after every evaluation
    of the MCTS phase (used for anytime traces).
    """
    from Analysis3.search import _Node, _SearchContext

    width = min(budget, BEAM_WIDTH)
    simulations = budget - width
    n = search_matrix.shape[-1]
    bits = ((1 << n) - 1) ^ sum(1 << node for node in active)
    root = _Node((0,), bits, 0.0)
    context = _SearchContext(evaluator, search_matrix, 1.0,
                             _settings(active, simulations, seed))
    tours = _beam(context, root, active, width)
    if on_tour is not None:
        on_tour(None, tours, context.budget_used)
    for _ in range(simulations):
        leaf, ancestors = context.select_expand(root)
        tour, cost = context.complete_rollout(leaf)
        tours.append(tour)
        for node in ancestors:
            node.visits += 1
            node.sum_cost += cost
            node.best_cost = min(cost, node.best_cost)
        if on_tour is not None:
            on_tour(tour, None, context.budget_used)
    return tours, context.budget_used


def _encode(critic, search_matrix, torch_seed):
    import torch

    from Analysis3.state_utils import make_state
    from .solver import _SearchEvaluator

    torch.manual_seed(torch_seed)
    start = torch.zeros(1, dtype=torch.long)
    state = make_state(search_matrix.unsqueeze(0), start, start,
                       torch.ones_like(search_matrix[:1], dtype=torch.bool))
    with torch.no_grad():
        embeddings = critic.encode(state)
    return _SearchEvaluator(critic, embeddings, "cpu")


def construction_trace(critic, weights, context_nodes, customers, seed):
    """Cheapest constructed route after K evaluations, for every K in K_GRID."""
    import torch

    local = {node: i for i, node in enumerate(context_nodes)}
    active = tuple(sorted(local[c] for c in customers))
    search_matrix = torch.tensor(
        [[weights[a][b] for b in context_nodes] for a in context_nodes],
        dtype=torch.float32,
    )

    def exact(tour):  # float64 cost of a context tour
        return _cost(weights, tuple(context_nodes[i] for i in tour[1:]))

    start = perf_counter()
    evaluator = _encode(critic, search_matrix, 10_000 + seed)
    best, value_evals, seconds = {}, {}, {}
    with torch.no_grad():
        for width in (1, 2, 3):
            tours, used = construct(evaluator, search_matrix, active, width, seed)
            best[width] = min(map(exact, tours))
            value_evals[width] = used
            seconds[width] = perf_counter() - start
        state = {"best": float("inf"), "k": 0}

        def on_tour(tour, beam_tours, used):
            if beam_tours is not None:
                state["best"] = min(map(exact, beam_tours))
                state["k"] = len(beam_tours)
            else:
                state["best"] = min(state["best"], exact(tour))
                state["k"] += 1
            if state["k"] in K_GRID:
                best[state["k"]] = state["best"]
                value_evals[state["k"]] = used
                seconds[state["k"]] = perf_counter() - start

        construct(evaluator, search_matrix, active, K_MAX, seed, on_tour)
    return best, value_evals, seconds


# --------------------------------------------------------------------------
# Part 1: sample route problems from the 2-opt variant of the solver
# --------------------------------------------------------------------------

def _instance_costs(matrix, nodes):
    return matrix[np.ix_(nodes, nodes)] / COST_UNITS


class _NoModel:
    def eval(self):
        return self


def run_collect(matrix, evaluation):
    from .exp4_evaluation import two_opt

    problems = []
    for index, nodes in enumerate(evaluation):
        recorded = []

        class Recorder(ClassicalPairSearch):
            def _solve_uncached(self, incumbent):
                recorded.append((self.nodes, tuple(int(c) for c in incumbent)))
                best = two_opt(self.raw_matrix, incumbent)
                best = min((tuple(incumbent), tuple(best)),
                           key=lambda r: (route_cost(self.raw_matrix, r), r))
                return best, {}, 0

        solver_module.PairSearch = Recorder
        costs = _instance_costs(matrix, nodes)
        result = solver_module.solve(costs, _NoModel(), "cpu", 1,
                                     EVAL_SEED + 200_000 + index)
        rng = np.random.default_rng(1_000 + index)
        chosen = rng.choice(len(recorded), PROBLEMS_PER_INSTANCE, replace=False)
        for pick in sorted(chosen.tolist()):
            context, incumbent = recorded[pick]
            optimal = held_karp(costs, incumbent)
            problems.append({
                "id": len(problems), "instance": index, "search_index": pick,
                "searches_in_run": len(recorded),
                "context": [int(c) for c in context],
                "incumbent": list(incumbent),
                "optimal": [int(c) for c in optimal],
                "optimal_cost": route_cost(costs, optimal),
                "incumbent_cost": route_cost(costs, incumbent),
            })
        print(f"collect: instance {index + 1}/20, {len(recorded)} route searches, "
              f"cost {result.cost:.3f}", flush=True)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "route_problems.json").write_text(json.dumps(problems, indent=1))


# --------------------------------------------------------------------------
# Part 2: route-level budget experiment
# --------------------------------------------------------------------------

def initial_orderings(problem):
    rng = np.random.default_rng([problem["id"], 7])
    optimal = tuple(problem["optimal"])
    inits = {"solver": tuple(problem["incumbent"]), "optimal": optimal}
    for swaps in (1, 3, 6):
        route = list(optimal)
        for _ in range(swaps):
            i, j = rng.choice(len(route), 2, replace=False)
            route[i], route[j] = route[j], route[i]
        inits[f"swap{swaps}"] = tuple(route)
    inits["random"] = tuple(rng.permutation(optimal).tolist())
    return inits


def _at_k(trace, start_cost, k):
    if k == 0 or not trace:
        return start_cost
    return trace[min(k, len(trace)) - 1]


def run_routes(matrix, evaluation, shard, num_shards):
    import torch

    torch.set_num_threads(1)
    problems = json.loads((OUT_DIR / "route_problems.json").read_text())
    critics = {name: load_critic(name) for name in CRITICS}
    out_path = OUT_DIR / f"routes_shard{shard}.jsonl"
    done = set()
    if out_path.is_file():
        done = {json.loads(line)["problem"] for line in out_path.open()}
    with out_path.open("a") as log:
        for problem in problems:
            if problem["id"] % num_shards != shard or problem["id"] in done:
                continue
            costs = _instance_costs(matrix, evaluation[problem["instance"]])
            weights = costs.tolist()
            optimum = problem["optimal_cost"]
            inits = initial_orderings(problem)
            rows = []
            for init, route in inits.items():
                start_cost = _cost(weights, route)
                for method in CLASSICAL:
                    t0 = perf_counter()
                    trace, _, used, converged = classical_search(
                        weights, route, method, UNLIMITED,
                        random.Random(problem["id"] * 100 + INITS.index(init)))
                    rows.append({
                        "method": method, "init": init, "start_cost": start_cost,
                        "cost_at_k": [_at_k(trace, start_cost, k) for k in K_GRID],
                        "converged_cost": _at_k(trace, start_cost, UNLIMITED),
                        "converged_evaluations": used, "converged": converged,
                        "seconds": perf_counter() - t0,
                    })
            for name, critic in critics.items():
                best, value_evals, seconds = construction_trace(
                    critic, weights, problem["context"], problem["incumbent"],
                    20_000 + problem["id"])
                for init, route in inits.items():
                    start_cost = _cost(weights, route)
                    rows.append({
                        "method": name, "init": init, "start_cost": start_cost,
                        "cost_at_k": [start_cost] + [min(start_cost, best[k])
                                                      for k in K_GRID[1:]],
                        "constructed_at_k": [None] + [best[k] for k in K_GRID[1:]],
                        "value_evaluations_at_k": [0] + [value_evals[k]
                                                         for k in K_GRID[1:]],
                        "seconds_at_k": [0.0] + [seconds[k] for k in K_GRID[1:]],
                    })
            for row in rows:
                row.update(problem=problem["id"], instance=problem["instance"],
                           size=len(problem["incumbent"]), optimal_cost=optimum,
                           k_grid=list(K_GRID))
                print(json.dumps(row), file=log)
            log.flush()
            print(f"routes[{shard}]: problem {problem['id']} done", flush=True)


# --------------------------------------------------------------------------
# Part 3: the exchange solver, logged after every pair visit
# --------------------------------------------------------------------------
# One *route search* (one tree search, one 2-opt descent or one Held-Karp
# solve of a candidate route) is one evaluation of the outer framework. The
# solver is deterministic and sequential, so the run cut after N route
# searches is a prefix of the full run: one logged run per method gives the
# whole cost-against-budget curve. The log also counts the complete
# orderings evaluated (2-opt moves; beam routes and rollouts) and the
# value-head evaluations.

class _Counter:
    def reset(self):
        self.route_searches = 0
        self.route_evaluations = 0
        self.value_evaluations = 0


COUNTER = _Counter()
COUNTER.reset()
WEIGHTS = {}


def classical_pair_search(method, budget):
    class BudgetClassicalPairSearch(ClassicalPairSearch):
        def _solve_uncached(self, incumbent):
            COUNTER.route_searches += 1
            if method == "exact":
                best = held_karp(self.raw_matrix, incumbent)
            else:
                _, best, used, _ = classical_search(
                    WEIGHTS["current"], tuple(incumbent), method, budget,
                    random.Random(COUNTER.route_searches))
                COUNTER.route_evaluations += used
            best = min((tuple(incumbent), tuple(best)),
                       key=lambda r: (route_cost(self.raw_matrix, r), r))
            return best, {}, 0

    return BudgetClassicalPairSearch


def critic_pair_search(budget):
    """The thesis tree search (budget 12 = beam 4 + 8 simulations)."""

    class BudgetCriticPairSearch(PairSearch):
        def _solve_uncached(self, incumbent):
            import torch

            COUNTER.route_searches += 1
            active = tuple(sorted(self.index[node] for node in incumbent))
            with torch.no_grad():
                tours, value_evals = construct(
                    self.search_evaluator, self.search_matrix, active,
                    budget, self.seed)
            COUNTER.route_evaluations += len(tours)
            COUNTER.value_evaluations += value_evals
            candidates = [tuple(incumbent)] + [
                tuple(self.nodes[i] for i in tour[1:]) for tour in tours]
            best = min(candidates,
                       key=lambda r: (route_cost(self.raw_matrix, r), r))
            return best, {}, value_evals

    return BudgetCriticPairSearch


def solve_logged(matrix, model, search_class, seed):
    """``solver._solve_with_executor`` without training, with a cost log.

    After every pair visit, logs (pair visits, route searches, complete
    orderings evaluated, value-head evaluations, solution cost, solution
    cost with every route solved exactly).
    """
    routes = initial_routes(matrix)
    model.eval()
    pairs = list(combinations(range(len(routes)), 2))
    exact_cache = {}

    def exact_cost(route):
        key = frozenset(route)
        if key not in exact_cache:
            exact_cache[key] = route_cost(matrix, held_karp(matrix, route))
        return exact_cache[key]

    def point(visits, rs):
        return (visits, COUNTER.route_searches, COUNTER.route_evaluations,
                COUNTER.value_evaluations,
                sum(route_cost(matrix, r) for r in rs),
                sum(exact_cost(r) for r in rs))

    log = [point(0, routes)]
    sweeps = visits = 0
    while True:
        improved = False
        sweeps += 1
        for a, b in pairs:
            left, right = routes[a], routes[b]
            if not (left or right):
                continue
            left_exchange, right_exchange = select_exchange_nodes(matrix, left, right)
            searches = [
                search_class(model, matrix, set(left) | set(right_exchange),
                             "cpu", 1, seed, None, 0, None),
                search_class(model, matrix, set(right) | set(left_exchange),
                             "cpu", 1, seed, None, 0, None),
            ]
            original_cost = route_cost(matrix, left) + route_cost(matrix, right)
            left = searches[0].solve(left)
            right = searches[1].solve(right)
            for _ in range(MAX_EXCHANGE_ROUNDS):
                best_cost = route_cost(matrix, left) + route_cost(matrix, right)
                best_pair = left, right
                candidates = list(exchange_candidates(
                    matrix, left, right, left_exchange, right_exchange))
                proposed_left = searches[0].solve_many([c[0] for c in candidates])
                proposed_right = searches[1].solve_many([c[1] for c in candidates])
                for candidate_left, candidate_right in zip(proposed_left, proposed_right):
                    cost = (route_cost(matrix, candidate_left)
                            + route_cost(matrix, candidate_right))
                    if cost < best_cost - 1e-9:
                        best_cost = cost
                        best_pair = candidate_left, candidate_right
                left, right = best_pair
            if route_cost(matrix, left) + route_cost(matrix, right) < original_cost - 1e-9:
                routes[a], routes[b] = left, right
                improved = True
            visits += 1
            log.append(point(visits, routes))
        if not improved:
            before = sum(route_cost(matrix, r) for r in routes)
            routes, after = _perturb_routes(matrix, routes, seed)
            break
    if (sorted(node for route in routes for node in route) != list(range(1, len(matrix)))
            or any(len(route) > 13 for route in routes)):
        raise RuntimeError("Invalid routes.")
    return routes, before, after, sweeps, log


def run_solver(matrix, evaluation, method, budget, shard, num_shards):
    import torch

    torch.set_num_threads(1)
    if method in CLASSICAL or method == "exact":
        search_class = classical_pair_search(method, budget)
        model = _NoModel()
    else:
        search_class = critic_pair_search(budget)
        model = load_critic(method)
    label = "inf" if budget >= UNLIMITED else str(budget)
    name = method if method == "exact" else f"{method}_k{label}"
    folder = OUT_DIR / "solver"
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / (f"{name}_shard{shard}.jsonl" if num_shards > 1
                         else f"{name}.jsonl")
    done = set()
    for path in [folder / f"{name}.jsonl", *folder.glob(f"{name}_shard*.jsonl")]:
        if path.is_file():
            done |= {json.loads(line)["index"] for line in path.open()}
    with out_path.open("a") as log:
        for index, nodes in enumerate(evaluation):
            if index in done or index % num_shards != shard:
                continue
            costs = _instance_costs(matrix, nodes)
            WEIGHTS["current"] = costs.tolist()
            COUNTER.reset()
            torch.manual_seed(30_000 + index)
            start = perf_counter()
            routes, before, after, sweeps, trajectory = solve_logged(
                costs, model, search_class, EVAL_SEED + 200_000 + index)
            row = {
                "index": index, "method": method,
                "budget": None if budget >= UNLIMITED else budget,
                "cost": after, "cost_before_perturbation": before,
                "cost_final_routing": sum(
                    route_cost(costs, held_karp(costs, r)) for r in routes),
                "sweeps": sweeps, "pair_visits": len(trajectory) - 1,
                "route_searches": COUNTER.route_searches,
                "route_evaluations": COUNTER.route_evaluations,
                "value_evaluations": COUNTER.value_evaluations,
                "seconds": perf_counter() - start,
                "trajectory_columns": ["pair_visits", "route_searches",
                                       "route_evaluations", "value_evaluations",
                                       "cost", "cost_exact_routing"],
                "trajectory": trajectory,
                "routes": [list(map(int, r)) for r in routes],
            }
            print(json.dumps(row), file=log, flush=True)
            print(f"{name}: instance {index + 1}/20 cost {after:.3f} "
                  f"({row['seconds']:.0f} s)", flush=True)


def run_verify(matrix, evaluation):
    """The logged solver must reproduce two_opt.jsonl and exact.jsonl."""
    for method, reference_file in (("2opt_bi", "two_opt"), ("exact", "exact")):
        reference = {}
        for line in Path(f"experiment4_eval/{reference_file}.jsonl").open():
            row = json.loads(line)
            reference[row["index"]] = row
        search_class = classical_pair_search(method, UNLIMITED)
        identical = 0
        for index, nodes in enumerate(evaluation):
            costs = _instance_costs(matrix, nodes)
            WEIGHTS["current"] = costs.tolist()
            COUNTER.reset()
            routes, _, after, _, _ = solve_logged(
                costs, _NoModel(), search_class, EVAL_SEED + 200_000 + index)
            same = (abs(after - reference[index]["cost"]) < 1e-9
                    and [list(r) for r in routes] == reference[index]["routes"])
            identical += same
            print(f"verify {method}: instance {index}: {after:.4f} vs "
                  f"{reference[index]['cost']:.4f} {'ok' if same else 'MISMATCH'}",
                  flush=True)
        print(f"verify {method}: {identical}/20 identical", flush=True)


# --------------------------------------------------------------------------
# Part 4: one evaluation per candidate route, at the root state
# --------------------------------------------------------------------------
# A perfect value model needs no tree: its prediction at the root state (the
# depot, all customers of a candidate route unvisited) is the optimal cost of
# that route, whatever the order. Here every candidate route is evaluated
# once, by one of these estimators:
#
# - exact: Held-Karp optimum (the perfect value model);
# - trained / untrained: the critic's root prediction (one value-head
#   evaluation; the context is encoded once per pair visit, as in the solver);
# - trained_avg8: the trained critic averaged over 8 encodings (MatNet's
#   initial embedding is random);
# - inplace: the cost of the candidate in its given order (customers swapped
#   in place, or inserted at the cheapest position), as VROOM scores a move;
# - nn: the cost of a nearest-neighbour route from the depot.
#
# The framework is the thesis's, with the current routes ordered exactly at
# every pair visit, as the exact variant does; so with ``exact`` the run is
# the thesis's exact variant (before its perturbation step). Moves are
# accepted by the estimator alone; the partition is scored by its exact
# routing. The ``exact`` run also scores all estimators on its own pair
# visits (identical decisions for every estimator).

ROOT_ESTIMATORS = ("exact", "trained", "untrained", "trained_avg8", "inplace", "nn")
MAX_ROOT_SWEEPS = 20


def _context_nodes(matrix, customers):
    nodes = (0, *sorted(customers))
    nodes += tuple(c for c in range(1, len(matrix)) if c not in customers)[
        :MODEL_NUM_NODES - len(nodes)]
    return nodes


class RootEstimators:
    def __init__(self, matrix, names):
        import torch

        self.matrix = matrix
        self.weights = matrix.tolist()
        self.critics = {}
        for name in names:
            if name in ("trained", "untrained", "trained_avg8"):
                self.critics[name] = load_critic(name.split("_")[0])
        self.exact_cache = {}
        self.value_evaluations = 0
        torch.set_num_threads(1)

    def exact(self, route):
        key = frozenset(route)
        if key not in self.exact_cache:
            best = held_karp(self.matrix, tuple(route))
            self.exact_cache[key] = (tuple(best), route_cost(self.matrix, best))
        return self.exact_cache[key]

    def nearest_neighbour(self, route):
        remaining, current, total = set(route), 0, 0.0
        while remaining:
            nxt = min(remaining, key=lambda c: (self.weights[current][c], c))
            total += self.weights[current][nxt]
            remaining.remove(nxt)
            current = nxt
        return total + self.weights[current][0]

    def critic_roots(self, name, context, routes, encodes):
        import torch

        from Analysis3.state_utils import make_state

        critic = self.critics[name]
        local = {node: i for i, node in enumerate(context)}
        m = torch.tensor(self.matrix[np.ix_(context, context)], dtype=torch.float32)
        k = len(routes)
        masks = torch.ones(k, len(context), dtype=torch.bool)
        for i, route in enumerate(routes):
            masks[i, [local[c] for c in route]] = False
        zeros = torch.zeros(k, dtype=torch.long)
        state = make_state(m.unsqueeze(0).expand(k, -1, -1), zeros, zeros, masks)
        total = np.zeros(k)
        with torch.no_grad():
            for _ in range(encodes):
                start = torch.zeros(1, dtype=torch.long)
                row, col = critic.encode(make_state(
                    m.unsqueeze(0), start, start,
                    torch.ones_like(m[:1], dtype=torch.bool)))
                pred = critic.value_from_embeddings(
                    state, row.expand(k, -1, -1), col.expand(k, -1, -1))
                total += pred["mean"].reshape(-1).numpy()
        self.value_evaluations += k * encodes
        return list(total / encodes)

    def scores(self, name, context, routes):
        """One estimate per route (the routes of one vehicle context)."""
        if name == "exact":
            return [self.exact(r)[1] for r in routes]
        if name == "inplace":
            return [route_cost(self.matrix, r) for r in routes]
        if name == "nn":
            return [self.nearest_neighbour(r) for r in routes]
        encodes = 8 if name == "trained_avg8" else 1
        return self.critic_roots(name, context, routes, encodes)


def _spearman(x, y):
    from scipy.stats import spearmanr

    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def solve_root(matrix, estimator, est, seed, diagnose=()):
    """Exchange framework in which ``estimator`` alone evaluates candidates."""
    routes = initial_routes(matrix)
    pairs = list(combinations(range(len(routes)), 2))

    def partition_cost(rs):
        return sum(est.exact(r)[1] for r in rs if r)

    trajectory = [(0, 0, partition_cost(routes))]
    decisions = []
    sweeps = visits = evaluations = 0
    while sweeps < MAX_ROOT_SWEEPS:
        improved = False
        sweeps += 1
        for a, b in pairs:
            left, right = routes[a], routes[b]
            if not (left or right):
                continue
            left_exchange, right_exchange = select_exchange_nodes(matrix, left, right)
            original_cost = route_cost(matrix, left) + route_cost(matrix, right)
            left, right = est.exact(left)[0], est.exact(right)[0]  # exact orders
            contexts = (_context_nodes(matrix, set(left) | set(right_exchange)),
                        _context_nodes(matrix, set(right) | set(left_exchange)))
            candidates = list(exchange_candidates(
                matrix, left, right, left_exchange, right_exchange))
            sides = ([left] + [c[0] for c in candidates],
                     [right] + [c[1] for c in candidates])

            def pair_scores(name):
                ls = est.scores(name, contexts[0], sides[0])
                rs = est.scores(name, contexts[1], sides[1])
                return np.array(ls) + np.array(rs)

            score = pair_scores(estimator)
            evaluations += 2 * (len(candidates) + 1)
            best, best_index = score[0], 0
            for i in range(1, len(score)):
                if score[i] < best - 1e-9:
                    best, best_index = score[i], i
            if best_index:
                left, right = (est.exact(sides[0][best_index])[0],
                               est.exact(sides[1][best_index])[0])
            if route_cost(matrix, left) + route_cost(matrix, right) < original_cost - 1e-9:
                improved = True
            routes[a], routes[b] = left, right
            visits += 1
            trajectory.append((visits, evaluations, partition_cost(routes)))
            if diagnose and len(candidates):
                truth = pair_scores("exact")
                record = {"visit": visits, "candidates": len(candidates),
                          "current": float(truth[0]),
                          "best_candidate": float(truth[1:].min())}
                for name in diagnose:
                    sc = truth if name == "exact" else pair_scores(name)
                    chosen = 1 + int(np.argmin(sc[1:]))
                    record[name] = {
                        "chosen_true": float(truth[chosen]),
                        "accepts": bool(sc[chosen] < sc[0] - 1e-9),
                        "spearman": _spearman(sc[1:], truth[1:]),
                    }
                decisions.append(record)
        if not improved:
            break
    return routes, sweeps, visits, evaluations, trajectory, decisions


def run_root(matrix, evaluation, estimator, shard, num_shards):
    diagnose = ROOT_ESTIMATORS if estimator == "exact" else ()
    folder = OUT_DIR / "root"
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / (f"{estimator}_shard{shard}.jsonl" if num_shards > 1
                         else f"{estimator}.jsonl")
    done = set()
    for path in [folder / f"{estimator}.jsonl", *folder.glob(f"{estimator}_shard*.jsonl")]:
        if path.is_file():
            done |= {json.loads(line)["index"] for line in path.open()}
    with out_path.open("a") as log:
        for index, nodes in enumerate(evaluation):
            if index in done or index % num_shards != shard:
                continue
            import torch

            costs = _instance_costs(matrix, nodes)
            est = RootEstimators(costs, set(diagnose) | {estimator})
            torch.manual_seed(40_000 + index)
            start = perf_counter()
            routes, sweeps, visits, evaluations, trajectory, decisions = solve_root(
                costs, estimator, est, EVAL_SEED + 200_000 + index, diagnose)
            row = {
                "index": index, "estimator": estimator,
                "cost_final_routing": sum(est.exact(r)[1] for r in routes if r),
                "sweeps": sweeps, "hit_sweep_cap": sweeps >= MAX_ROOT_SWEEPS,
                "pair_visits": visits, "route_evaluations": evaluations,
                "value_evaluations": est.value_evaluations,
                "seconds": perf_counter() - start,
                "trajectory": trajectory, "decisions": decisions,
                "routes": [list(map(int, r)) for r in routes],
            }
            print(json.dumps(row), file=log, flush=True)
            print(f"root {estimator}: instance {index + 1}/20 "
                  f"partition {row['cost_final_routing']:.3f} ({row['seconds']:.0f} s)",
                  flush=True)


# --------------------------------------------------------------------------
# Part 5: time of one prediction (prediction head only) against route searches
# --------------------------------------------------------------------------
# For the first pair visit (routes 0 and 1 of the initial solution) of every
# evaluation instance: one encoding of the 20-node context; one batched head
# call for the root states of the current route and all candidate routes of
# that context (as in the root test); one single-state head call; the thesis
# tree search (beam 4 + 8 simulations) of the current route; a 2-opt descent
# and a Held-Karp solve of that route. One CPU thread, as in the experiments;
# per-instance medians over repeats, then the median over instances.

TIMING_REPEATS = 50
TIMING_TREE_REPEATS = 5


def run_timing(matrix, evaluation):
    import os
    import platform

    import torch

    from Analysis3.state_utils import make_state

    torch.set_num_threads(1)
    critic = load_critic("trained")

    def median_time(fn, repeats=TIMING_REPEATS):
        fn()  # warm-up
        times = []
        for _ in range(repeats):
            start = perf_counter()
            fn()
            times.append(perf_counter() - start)
        return float(np.median(times))

    rows = []
    for index, nodes in enumerate(evaluation):
        costs = _instance_costs(matrix, nodes)
        left, right = initial_routes(costs)[:2]
        left_exchange, right_exchange = select_exchange_nodes(costs, left, right)
        candidates = list(exchange_candidates(
            costs, left, right, left_exchange, right_exchange))
        context = _context_nodes(costs, set(left) | set(right_exchange))
        side = [left] + [c[0] for c in candidates]
        local = {node: i for i, node in enumerate(context)}
        m = torch.tensor(costs[np.ix_(context, context)], dtype=torch.float32)
        k = len(side)
        masks = torch.ones(k, len(context), dtype=torch.bool)
        for i, route in enumerate(side):
            masks[i, [local[c] for c in route]] = False
        zeros = torch.zeros(k, dtype=torch.long)
        batch_state = make_state(m.unsqueeze(0).expand(k, -1, -1), zeros, zeros, masks)
        one_state = make_state(m.unsqueeze(0), zeros[:1], zeros[:1], masks[:1])
        start = torch.zeros(1, dtype=torch.long)
        full = make_state(m.unsqueeze(0), start, start,
                          torch.ones_like(m[:1], dtype=torch.bool))
        active = tuple(sorted(local[c] for c in left))
        with torch.no_grad():
            torch.manual_seed(70_000 + index)
            row, col = critic.encode(full)
            encode = median_time(lambda: critic.encode(full))
            batch = median_time(lambda: critic.value_from_embeddings(
                batch_state, row.expand(k, -1, -1), col.expand(k, -1, -1)))
            single = median_time(lambda: critic.value_from_embeddings(one_state, row, col))
            evaluator = _encode(critic, m, 80_000 + index)
            tree_seconds, tree_evaluations = [], []
            for r in range(TIMING_TREE_REPEATS):
                start_time = perf_counter()
                _, used = construct(evaluator, m, active, 12, 90_000 + 10 * index + r)
                tree_seconds.append(perf_counter() - start_time)
                tree_evaluations.append(used)
        weights = costs.tolist()
        rows.append({
            "index": index, "customers": len(left), "states_per_call": k,
            "encode_s": encode, "head_batch_s": batch, "head_single_s": single,
            "head_per_state_s": batch / k,
            "tree_search_s": float(np.median(tree_seconds)),
            "tree_search_value_evaluations": float(np.median(tree_evaluations)),
            "two_opt_s": median_time(
                lambda: classical_search(weights, left, "2opt_bi", UNLIMITED)),
            "held_karp_s": median_time(lambda: held_karp(costs, tuple(left))),
        })
        print(f"timing: instance {index + 1}/20", flush=True)
    keys = [key for key in rows[0] if key not in ("index",)]
    summary = {key: float(np.median([r[key] for r in rows])) for key in keys}
    result = {
        "machine": platform.platform(), "processor": platform.processor(),
        "torch_threads": torch.get_num_threads(), "load_average": os.getloadavg(),
        "repeats": TIMING_REPEATS, "tree_repeats": TIMING_TREE_REPEATS,
        "median_over_instances": summary, "instances": rows,
    }
    (OUT_DIR / "head_timing.json").write_text(json.dumps(result, indent=1))
    for key, value in summary.items():
        print(f"{key:32s} {value:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("collect", "routes", "solver", "verify", "root",
                                         "timing"))
    parser.add_argument("--method", choices=CLASSICAL + CRITICS + ROOT_ESTIMATORS)
    parser.add_argument("--budget", type=int, default=UNLIMITED,
                        help="Route evaluations per route search (default: unlimited)")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    matrix, _, evaluation = load_or_create_dataset(DEFAULT_DATASET_PATH)
    OUT_DIR.mkdir(exist_ok=True)
    if args.part == "collect":
        run_collect(matrix, evaluation)
    elif args.part == "routes":
        run_routes(matrix, evaluation, args.shard, args.num_shards)
    elif args.part == "verify":
        run_verify(matrix, evaluation)
    elif args.part == "root":
        run_root(matrix, evaluation, args.method, args.shard, args.num_shards)
    elif args.part == "timing":
        run_timing(matrix, evaluation)
    else:
        if args.method is None:
            parser.error("solver needs --method")
        run_solver(matrix, evaluation, args.method, args.budget,
                   args.shard, args.num_shards)


if __name__ == "__main__":
    main()
