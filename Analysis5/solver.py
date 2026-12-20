"""Pairwise exchange search with a shared Gaussian critic embedding."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np
import torch

from Analysis3.search import SearchConfig, _Node, _SearchContext
from Analysis3.state_utils import make_state
from Analysis3.training_utils import collect_completion_targets, gaussian_nll
from Analysis3_VR_setting_free_jump.reward import free_jump_route_cost
from .config import (
    BEAM_WIDTH,
    MAX_EXCHANGE_CANDIDATES,
    MAX_EXCHANGE_ROUNDS,
    MODEL_NUM_NODES,
    NUM_VEHICLES,
    VEHICLE_CAPACITY,
)
from .samples import EXACT_COMPLETION_THRESHOLD


def route_cost(matrix, route):
    path = (0, *route, 0)
    edge_costs = [float(matrix[a, b]) for a, b in zip(path, path[1:])]
    return free_jump_route_cost(edge_costs)


def _update_minimum_targets(best_by_state, observations):
    """Keep only the lowest observed completion cost for each partial state."""
    for current, mask, cost, max_edge in observations:
        key = (current, mask, max_edge)
        if cost < best_by_state.get(key, float("inf")):
            best_by_state[key] = cost


def _update_targets_from_tours(best_by_state, matrix, tours, active_nodes):
    observations = collect_completion_targets(
        matrix, sorted(tours), None, None, active_nodes=active_nodes,
        free_jump=True,
    )
    _update_minimum_targets(best_by_state, observations)


def _exact_completion_tours(path, visited_bits, active_nodes, threshold):
    remaining = tuple(
        node for node in active_nodes if not (visited_bits >> node) & 1
    )
    if len(remaining) > threshold:
        return ()
    return tuple(tuple(path) + suffix for suffix in permutations(remaining))


class _CpuModelSnapshot:
    def __init__(self, model):
        self.model = deepcopy(model).cpu()
        self.model.eval()

    def value_from_embeddings(self, state, *embeddings):
        return self.model.value_from_embeddings(state.to("cpu"), *embeddings)


class _SearchEvaluator:
    def __init__(self, model, embeddings, device):
        self.embeddings = tuple(embedding.detach().to("cpu") for embedding in embeddings)
        self.model = (
            model
            if torch.device(device).type == "cpu"
            else _CpuModelSnapshot(model)
        )

    def encode(self, _state):
        return self.embeddings

    def value_from_embeddings(self, *args):
        return self.model.value_from_embeddings(*args)


def initial_routes(matrix):
    """Grow directed depot tours while distributing customers evenly."""
    size, extra = divmod(len(matrix) - 1, NUM_VEHICLES)
    if size + bool(extra) > VEHICLE_CAPACITY:
        raise ValueError("The fleet cannot fit the customer count.")
    remaining = set(range(1, len(matrix)))
    routes = []
    for vehicle in range(NUM_VEHICLES):
        route = []
        current = 0
        for _ in range(size + (vehicle < extra)):
            current = min(remaining, key=lambda node: (matrix[current, node], node))
            route.append(current)
            remaining.remove(current)
        routes.append(tuple(route))
    return routes


def select_exchange_nodes(matrix, left, right):
    """Choose the largest symmetric exchange sets that fit both contexts."""
    if not left or not right:
        return (), ()
    overlap_count = min(
        len(left),
        len(right),
        MODEL_NUM_NODES - 1 - len(left),
        MODEL_NUM_NODES - 1 - len(right),
    )
    if overlap_count < 1:
        return (), ()
    swaps = []
    for a in left:
        for b in right:
            new_left = tuple(b if node == a else node for node in left)
            new_right = tuple(a if node == b else node for node in right)
            swaps.append((route_cost(matrix, new_left) + route_cost(matrix, new_right), a, b))
    left_shared = set()
    right_shared = set()
    for _, a, b in sorted(swaps):
        if len(left_shared) < overlap_count:
            left_shared.add(a)
        if len(right_shared) < overlap_count:
            right_shared.add(b)
        if len(left_shared) == overlap_count and len(right_shared) == overlap_count:
            break
    return tuple(sorted(left_shared)), tuple(sorted(right_shared))


def _cheapest_insertion(matrix, route, customer):
    best = None
    for position in range(len(route) + 1):
        candidate = route[:position] + (customer,) + route[position:]
        increase = route_cost(matrix, candidate) - route_cost(matrix, route)
        option = (increase, position, candidate)
        if best is None or option[:2] < best[:2]:
            best = option
    return best[2]


def exchange_candidates(matrix, left, right, left_shared, right_shared):
    """Rank selected swaps and one-way relocations within the pair contexts."""
    relocations = []
    for customer in left_shared:
        if customer in left and len(right) < VEHICLE_CAPACITY:
            new_left = tuple(node for node in left if node != customer)
            new_right = _cheapest_insertion(matrix, right, customer)
            relocations.append(
                (
                    route_cost(matrix, new_left) + route_cost(matrix, new_right),
                    new_left,
                    new_right,
                )
            )
    for customer in right_shared:
        if customer in right and len(left) < VEHICLE_CAPACITY:
            new_right = tuple(node for node in right if node != customer)
            new_left = _cheapest_insertion(matrix, left, customer)
            relocations.append(
                (
                    route_cost(matrix, new_left) + route_cost(matrix, new_right),
                    new_left,
                    new_right,
                )
            )

    swap_moves = []
    if left_shared and right_shared:
        for size in range(1, min(len(left_shared), len(right_shared)) + 1):
            for outgoing in combinations(left_shared, size):
                if any(node not in left for node in outgoing):
                    continue
                for incoming in combinations(right_shared, size):
                    if any(node not in right for node in incoming):
                        continue
                    left_replacement = dict(zip(outgoing, incoming))
                    right_replacement = dict(zip(incoming, outgoing))
                    new_left = tuple(left_replacement.get(node, node) for node in left)
                    new_right = tuple(right_replacement.get(node, node) for node in right)
                    rank = route_cost(matrix, new_left) + route_cost(matrix, new_right)
                    swap_moves.append((rank, new_left, new_right))

    relocation_slots = min(16, MAX_EXCHANGE_CANDIDATES)
    selected_relocations = sorted(relocations)[:relocation_slots]
    swap_slots = MAX_EXCHANGE_CANDIDATES - len(selected_relocations)
    selected_swaps = sorted(swap_moves)[:swap_slots]
    for _, new_left, new_right in (*selected_relocations, *selected_swaps):
        yield new_left, new_right


def _improve_by_relocations(matrix, routes):
    """Apply best-improving capacity-feasible relocations to a route set."""
    routes = [list(route) for route in routes]
    while True:
        best_gain = 1e-9
        best_move = None
        for source_index, source in enumerate(routes):
            for customer in source:
                shortened = tuple(node for node in source if node != customer)
                for destination_index, destination in enumerate(routes):
                    if source_index == destination_index or len(destination) >= VEHICLE_CAPACITY:
                        continue
                    current_cost = (
                        route_cost(matrix, source)
                        + route_cost(matrix, destination)
                    )
                    inserted = _cheapest_insertion(
                        matrix, tuple(destination), customer
                    )
                    candidate_cost = (
                        route_cost(matrix, shortened)
                        + route_cost(matrix, inserted)
                    )
                    gain = current_cost - candidate_cost
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (
                            source_index,
                            destination_index,
                            customer,
                            inserted,
                        )
        if best_move is None:
            return [tuple(route) for route in routes]
        source_index, destination_index, customer, inserted = best_move
        routes[source_index].remove(customer)
        routes[destination_index] = list(inserted)


def _perturb_routes(matrix, routes, seed):
    """Try seeded customer removals and cheap relocation descent."""
    best_routes = [tuple(route) for route in routes]
    best_cost = sum(route_cost(matrix, route) for route in best_routes)
    rng = np.random.default_rng(seed)
    customers = np.array([node for route in best_routes for node in route])

    for _ in range(4):
        candidate = [list(route) for route in best_routes]
        remove_count = int(rng.integers(2, min(5, len(customers)) + 1))
        removed = rng.choice(customers, size=remove_count, replace=False)
        removed_set = set(removed.tolist())
        for route in candidate:
            route[:] = [node for node in route if node not in removed_set]

        for customer in removed:
            customer = int(customer)
            best_insertion = None
            for route_index, route in enumerate(candidate):
                if len(route) >= VEHICLE_CAPACITY:
                    continue
                for position in range(len(route) + 1):
                    new_route = tuple(route[:position] + [customer] + route[position:])
                    increase = route_cost(matrix, new_route) - route_cost(matrix, route)
                    option = (increase, route_index, position)
                    if best_insertion is None or option < best_insertion:
                        best_insertion = option
            if best_insertion is None:
                raise RuntimeError("No capacity-feasible customer insertion exists.")
            _, route_index, position = best_insertion
            candidate[route_index].insert(position, customer)

        candidate = _improve_by_relocations(matrix, candidate)
        candidate_cost = sum(route_cost(matrix, route) for route in candidate)
        if candidate_cost < best_cost - 1e-9:
            best_routes = candidate
            best_cost = candidate_cost

    return best_routes, best_cost


class PairSearch:
    def __init__(
        self,
        model,
        matrix,
        customers,
        device,
        simulations,
        seed,
        optimizer,
        exact_completion_threshold,
        executor,
    ):
        self.model = model
        self.raw_matrix = matrix
        self.optimizer = optimizer
        self.executor = executor
        self.simulations = simulations
        self.seed = seed
        self.exact_completion_threshold = exact_completion_threshold
        self.nodes = (0, *sorted(customers))
        if len(self.nodes) > MODEL_NUM_NODES:
            raise ValueError("The pair context exceeds the configured node limit.")
        self.nodes += tuple(node for node in range(1, len(matrix))
                            if node not in customers)[:MODEL_NUM_NODES - len(self.nodes)]
        if len(self.nodes) != MODEL_NUM_NODES:
            raise ValueError("The sample does not contain enough distinct context nodes.")
        self.index = {node: i for i, node in enumerate(self.nodes)}
        self.matrix = torch.as_tensor(matrix[np.ix_(self.nodes, self.nodes)],
                                      device=device, dtype=torch.float32)
        start = torch.zeros(1, dtype=torch.long, device=device)
        state = make_state(self.matrix.unsqueeze(0), start, start,
                           torch.ones_like(self.matrix[:1], dtype=torch.bool))
        with torch.set_grad_enabled(optimizer is not None):
            self.embeddings = model.encode(state)
        self.search_matrix = self.matrix.detach().to("cpu")
        self.search_evaluator = _SearchEvaluator(model, self.embeddings, device)
        self.targets = {}
        self.evaluations = 0
        self.states_scored = 0
        self.routes = {}

    def value_from_embeddings(self, *args):
        return self.model.value_from_embeddings(*args)

    @torch.no_grad()
    def _solve_uncached(self, incumbent):
        active = tuple(sorted(self.index[node] for node in incumbent))
        initial_visited_bits = (
            (1 << len(self.nodes)) - 1
        ) ^ sum(1 << node for node in active)
        root = _Node((0,), initial_visited_bits, 0.0)
        # Seed observed completions with the incumbent and any exact suffixes.
        tours = {(0, *(self.index[node] for node in incumbent))}
        tours.update(
            _exact_completion_tours(
                root.path,
                root.bits,
                active,
                self.exact_completion_threshold,
            )
        )
        states_scored = 0
        if len(active) > self.exact_completion_threshold:
            settings = SearchConfig(
                num_simulations=self.simulations,
                max_tree_depth=len(active),
                max_children=None,
                max_state_evaluations=len(active) * 2 ** (len(active) - 1),
                epsilon_rollout=0.15,
                epsilon_tree=0.10,
                seed=self.seed,
                active_nodes=active,
                free_jump=True,
            )
            context = _SearchContext(
                self.search_evaluator, self.search_matrix, 1.0, settings
            )
            frontier = [root]
            for _ in active:
                successors = []
                for node in frontier:
                    for action, (estimate, _, _) in context.score_children(node).items():
                        edge = context.weights[node.path[-1]][action]
                        max_edge = max(node.max_edge, edge)
                        child = _Node(node.path + (action,), node.bits | (1 << action),
                                      node.g + edge, max_edge)
                        successors.append((estimate, child.path, child))
                frontier = [child for _, _, child in sorted(successors)[:BEAM_WIDTH]]
            tours.update(node.path for node in frontier)

            for _ in range(settings.num_simulations):
                leaf, ancestors = context.select_expand(root)
                tour, cost = context.complete_rollout(leaf)
                tours.add(tour)
                tours.update(
                    _exact_completion_tours(
                        leaf.path,
                        leaf.bits,
                        active,
                        self.exact_completion_threshold,
                    )
                )
                for node in ancestors:
                    node.visits += 1
                    node.sum_cost += cost
                    node.best_cost = min(cost, node.best_cost)
            states_scored = context.budget_used

        def global_route(tour):
            return tuple(self.nodes[node] for node in tour[1:])

        best = min((global_route(tour) for tour in tours),
                   key=lambda r: (route_cost(self.raw_matrix, r), r))
        targets = {}
        if self.optimizer is not None:
            _update_targets_from_tours(
                targets, self.search_matrix, tours, active
            )
        return best, targets, states_scored

    @torch.no_grad()
    def solve_many(self, incumbents):
        """Search independent candidate routes concurrently, then merge in order."""
        results = [None] * len(incumbents)
        pending = {}
        for index, incumbent in enumerate(incumbents):
            if not incumbent:
                results[index] = incumbent
                continue
            active = tuple(sorted(self.index[node] for node in incumbent))
            cached = self.routes.get(active)
            if cached is not None:
                results[index] = min(
                    (incumbent, cached),
                    key=lambda route: route_cost(self.raw_matrix, route),
                )
                continue
            pending.setdefault(active, (incumbent, []))[1].append(index)

        if self.executor is None:
            searches = (
                self._solve_uncached(incumbent)
                for incumbent, _ in pending.values()
            )
        else:
            searches = self.executor.map(
                self._solve_uncached,
                (incumbent for incumbent, _ in pending.values()),
            )
        for (active, (incumbent, indices)), (best, targets, states_scored) in zip(
            pending.items(), searches
        ):
            self.routes[active] = best
            if self.optimizer is not None:
                _update_minimum_targets(
                    self.targets,
                    (
                        (state[0], state[1], cost, state[2])
                        for state, cost in targets.items()
                    ),
                )
            self.evaluations += 1
            self.states_scored += states_scored
            for index in indices:
                results[index] = min(
                    (incumbents[index], best),
                    key=lambda route: route_cost(self.raw_matrix, route),
                )
        return results

    def solve(self, incumbent):
        return self.solve_many([incumbent])[0]

    @staticmethod
    @torch.enable_grad()
    def update_many(searches):
        searches = [search for search in searches if search.targets]
        if not searches:
            return None
        model = searches[0].model
        optimizer = searches[0].optimizer
        if any(search.model is not model or search.optimizer is not optimizer
               for search in searches):
            raise ValueError("Paired searches must share the same model and optimizer.")
        total_count = sum(len(search.targets) for search in searches)
        loss_sum = None
        for search in searches:
            current, masks, costs, max_edges = zip(*(
                (current, mask, cost, max_edge)
                for (current, mask, max_edge), cost in search.targets.items()
            ))
            count = len(costs)
            device = search.matrix.device
            state = make_state(
                search.matrix.unsqueeze(0).expand(count, -1, -1),
                torch.tensor(current, device=device),
                torch.zeros(count, dtype=torch.long, device=device),
                torch.tensor(masks, dtype=torch.bool, device=device),
                max_edge_so_far=search.matrix.new_tensor(max_edges),
            )
            prediction = search.value_from_embeddings(
                state,
                *(embedding.expand(count, -1, -1) for embedding in search.embeddings),
            )
            target = search.matrix.new_tensor(costs)
            prediction = {
                name: prediction[name].reshape_as(target)
                for name in ("mean", "std")
            }
            batch_loss = gaussian_nll(prediction, target).sum()
            loss_sum = batch_loss if loss_sum is None else loss_sum + batch_loss
        loss = loss_sum / total_count
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite free-jump completion training loss.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return loss.item()

    def update(self):
        return self.update_many([self])


@dataclass
class Result:
    routes: list
    cost: float
    sweeps: int
    encoder_calls: int
    tsp_searches: int
    state_evaluations: int
    optimizer_steps: int
    mean_loss: float | None
    cost_before_perturbation: float
    cost_after_perturbation: float


def solve(
    matrix,
    model,
    device,
    simulations,
    seed,
    optimizer=None,
    exact_completion_threshold=EXACT_COMPLETION_THRESHOLD,
    search_workers=1,
):
    if simulations < 1:
        raise ValueError("At least one MCTS simulation is required.")
    if (
        isinstance(exact_completion_threshold, bool)
        or not isinstance(exact_completion_threshold, int)
        or exact_completion_threshold < 0
    ):
        raise ValueError("exact_completion_threshold must be a non-negative integer.")
    if (
        isinstance(search_workers, bool)
        or not isinstance(search_workers, int)
        or search_workers < 1
    ):
        raise ValueError("search_workers must be a positive integer.")
    executor = (
        ThreadPoolExecutor(max_workers=search_workers)
        if search_workers > 1
        else None
    )
    try:
        return _solve_with_executor(
            matrix,
            model,
            device,
            simulations,
            seed,
            optimizer,
            exact_completion_threshold,
            executor,
        )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


def _solve_with_executor(
    matrix,
    model,
    device,
    simulations,
    seed,
    optimizer,
    exact_completion_threshold,
    executor,
):
    routes = initial_routes(matrix)
    model.eval()
    pairs = list(combinations(range(len(routes)), 2))
    sweeps = encodes = searches = states = 0
    losses = []
    cost_before_perturbation = None
    cost_after_perturbation = None
    while True:
        improved = False
        sweeps += 1
        for a, b in pairs:
            left, right = routes[a], routes[b]
            if not (left or right):
                continue
            left_exchange, right_exchange = select_exchange_nodes(
                matrix, left, right
            )
            left_search = PairSearch(
                model,
                matrix,
                set(left) | set(right_exchange),
                device,
                simulations,
                seed,
                optimizer,
                exact_completion_threshold,
                executor,
            )
            right_search = PairSearch(
                model,
                matrix,
                set(right) | set(left_exchange),
                device,
                simulations,
                seed,
                optimizer,
                exact_completion_threshold,
                executor,
            )
            encodes += 2
            original_cost = route_cost(matrix, left) + route_cost(matrix, right)
            left = left_search.solve(left)
            right = right_search.solve(right)
            for _ in range(MAX_EXCHANGE_ROUNDS):
                best_cost = route_cost(matrix, left) + route_cost(matrix, right)
                best_pair = left, right
                candidates = list(
                    exchange_candidates(
                        matrix, left, right, left_exchange, right_exchange
                    )
                )
                proposed_left = left_search.solve_many(
                    [candidate[0] for candidate in candidates]
                )
                proposed_right = right_search.solve_many(
                    [candidate[1] for candidate in candidates]
                )
                for index in range(len(candidates)):
                    candidate_left = proposed_left[index]
                    candidate_right = proposed_right[index]
                    cost = (
                        route_cost(matrix, candidate_left)
                        + route_cost(matrix, candidate_right)
                    )
                    if cost < best_cost - 1e-9:
                        best_cost = cost
                        best_pair = candidate_left, candidate_right
                left, right = best_pair
            if route_cost(matrix, left) + route_cost(matrix, right) < original_cost - 1e-9:
                routes[a], routes[b] = left, right
                improved = True
            loss = PairSearch.update_many([left_search, right_search])
            if loss is not None:
                losses.append(loss)
            searches += left_search.evaluations + right_search.evaluations
            states += left_search.states_scored + right_search.states_scored
        if not improved:
            cost_before_perturbation = sum(
                route_cost(matrix, route) for route in routes
            )
            routes, cost_after_perturbation = _perturb_routes(
                matrix, routes, seed
            )
            break

    if (sorted(node for route in routes for node in route) != list(range(1, len(matrix)))
            or any(len(route) > VEHICLE_CAPACITY for route in routes)):
        raise RuntimeError("The value search returned invalid routes.")
    return Result(
        routes,
        sum(route_cost(matrix, route) for route in routes),
        sweeps,
        encodes,
        searches,
        states,
        len(losses),
        sum(losses) / len(losses) if losses else None,
        cost_before_perturbation,
        cost_after_perturbation,
    )
