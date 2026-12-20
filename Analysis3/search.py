"""Critic-guided UCT-style ATSP search with complete Gaussian-guided rollouts.

No actor, action logits, policy gradients or learned action prior. Each
simulation ends in a complete, valid directed ATSP tour. The neural budget
counts evaluated *candidate successor states*, including rollout decisions.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from .state_utils import make_state, normalize_cost_matrix


@dataclass
class SearchConfig:
    num_simulations: int = 12
    max_tree_depth: int = 6
    max_children: int | None = 5  # None means no pruning
    max_state_evaluations: int = 2500
    epsilon_rollout: float = 0.15
    epsilon_tree: float = 0.05
    uncertainty_beta: float = 0.0
    uct_exploration: float = 2.0
    critic_prior_weight: float = 1.0
    start_node: int = 0
    seed: int | None = None
    active_nodes: tuple[int, ...] | None = None
    free_jump: bool = False

    def __post_init__(self):
        if self.num_simulations < 1 or self.max_tree_depth < 0:
            raise ValueError("num_simulations >= 1 and max_tree_depth >= 0 required.")
        if self.max_children is not None and self.max_children < 1:
            raise ValueError("max_children must be >= 1 or None.")
        if self.max_state_evaluations < 0:
            raise ValueError("max_state_evaluations cannot be negative.")
        if not (0 <= self.epsilon_rollout <= 1 and 0 <= self.epsilon_tree <= 1):
            raise ValueError("Epsilon probabilities must be in [0,1].")
        if self.uct_exploration < 0 or self.critic_prior_weight < 0:
            raise ValueError("UCT exploration and prior weight must be nonnegative.")
        if self.uncertainty_beta < 0:
            raise ValueError("uncertainty_beta must be nonnegative.")

    @classmethod
    def from_dict(cls, settings):
        return cls(**settings) if isinstance(settings, dict) else settings


class _Node:
    __slots__ = ("path", "bits", "g", "max_edge", "children", "expanded",
                 "visits", "sum_cost", "best_cost", "prior_cost", "prior_std")

    def __init__(
        self, path, bits, g, max_edge=0.0, prior_cost=0.0, prior_std=0.0
    ):
        self.path = path
        self.bits = bits
        self.g = g
        self.max_edge = max_edge
        self.children = {}
        self.expanded = False
        self.visits = 0
        self.sum_cost = 0.0
        self.best_cost = math.inf
        self.prior_cost = prior_cost
        self.prior_std = prior_std


class _SearchContext:
    def __init__(self, critic, normalized_matrix, scale, settings):
        self.critic = critic
        self.matrix = normalized_matrix
        self.n = normalized_matrix.shape[-1]
        self.weights = normalized_matrix.detach().cpu().tolist()
        self.scale = float(scale)
        self.settings = settings
        self.rng = random.Random(settings.seed)
        self.budget_used = 0
        self.forward_calls = 0
        self.cache_hits = 0
        self.gaussian_guided_evaluations = 0
        self.cache = {}
        n = self.n
        start = settings.start_node
        self.active_nodes = tuple(
            node for node in range(n) if node != start
        ) if settings.active_nodes is None else tuple(settings.active_nodes)
        if (
            not self.active_nodes
            or len(set(self.active_nodes)) != len(self.active_nodes)
            or start in self.active_nodes
            or any(node < 0 or node >= n for node in self.active_nodes)
        ):
            raise ValueError(
                "active_nodes must be a non-empty unique subset excluding start_node."
            )
        self.active_bits = sum(1 << node for node in self.active_nodes)
        self.initial_visited_bits = ((1 << n) - 1) ^ self.active_bits
        start_mask = torch.zeros(1, n, dtype=torch.bool, device=normalized_matrix.device)
        for node in range(n):
            if not (self.active_bits >> node) & 1:
                start_mask[0, node] = True
        td = make_state(
            normalized_matrix.unsqueeze(0),
            torch.tensor([start], device=normalized_matrix.device),
            torch.tensor([start], device=normalized_matrix.device),
            start_mask,
        )
        self.embeddings = critic.encode(td)  # one graph encoder pass per ATSP instance
        self.mean_edge = sum(
            self.weights[i][j] for i in range(n) for j in range(n) if i != j
        ) / max(n * (n - 1), 1)

    def _fallback_remaining(self, current, visited_bits, max_edge_so_far=0.0):
        """Complete a state via nearest-neighbor (cheap, nonlearned fallback)."""
        used = visited_bits
        total = 0.0
        largest_edge = max_edge_so_far
        while used & self.active_bits != self.active_bits:
            remaining = [
                node for node in self.active_nodes if not (used >> node) & 1
            ]
            j = min(remaining, key=lambda x: (self.weights[current][x], x))
            edge = self.weights[current][j]
            total += edge
            largest_edge = max(largest_edge, edge)
            current = j
            used |= 1 << j
        closing_edge = self.weights[current][self.settings.start_node]
        total += closing_edge
        largest_edge = max(largest_edge, closing_edge)
        if self.settings.free_jump:
            return total - max(0.0, largest_edge - max_edge_so_far)
        return total

    def score_children(self, node):
        """Score ALL legal next cities; use model only up to hard evaluation budget.

        Return {action: (predicted_total_cost, std, is_gaussian_prediction)}.
        Unscored states use deterministic nearest-neighbor completion (std=0).
        """
        available = [
            a for a in self.active_nodes if not (node.bits >> a) & 1
        ]
        out = {}
        pending = []
        for a in available:
            bits = node.bits | (1 << a)
            edge = self.weights[node.path[-1]][a]
            new_g = node.g + edge
            new_max_edge = max(node.max_edge, edge)
            prefix_cost = (
                new_g - new_max_edge if self.settings.free_jump else new_g
            )
            if bits & self.active_bits == self.active_bits:
                closing_edge = self.weights[a][self.settings.start_node]
                total = new_g + closing_edge
                if self.settings.free_jump:
                    total -= max(new_max_edge, closing_edge)
                out[a] = (total, 0.0, True)
            else:
                key = (a, bits, new_max_edge if self.settings.free_jump else 0.0)
                if key in self.cache:
                    mu, std = self.cache[key]
                    self.cache_hits += 1
                    out[a] = (prefix_cost + mu, std, True)
                else:
                    pending.append(
                        (a, bits, prefix_cost, new_g, new_max_edge)
                    )

        # A deterministic ordering allows a tight budget to prioritize cheap edges
        # without disabling random exploration later in tree selection.
        pending.sort(key=lambda e: self.weights[node.path[-1]][e[0]])
        remaining_budget = max(self.settings.max_state_evaluations - self.budget_used, 0)
        to_evaluate = pending[:remaining_budget]
        if to_evaluate:
            device = self.matrix.device
            k = len(to_evaluate)
            currents = torch.tensor(
                [a for a, _, _, _, _ in to_evaluate],
                dtype=torch.long,
                device=device,
            )
            starts = torch.full((k,), self.settings.start_node, dtype=torch.long, device=device)
            masks = torch.tensor([
                [(bits >> j) & 1 == 1 for j in range(self.n)]
                for _, bits, _, _, _ in to_evaluate
            ], dtype=torch.bool, device=device)
            max_edges = torch.tensor(
                [max_edge for _, _, _, _, max_edge in to_evaluate],
                dtype=self.matrix.dtype,
                device=device,
            )
            td = make_state(
                self.matrix.unsqueeze(0).expand(k, -1, -1),
                currents,
                starts,
                masks,
                max_edge_so_far=max_edges if self.settings.free_jump else None,
            )
            row, col = self.embeddings
            prediction = self.critic.value_from_embeddings(
                td, row.expand(k, -1, -1), col.expand(k, -1, -1)
            )
            mus = prediction["mean"].detach().cpu().tolist()
            sigmas = prediction["std"].detach().cpu().tolist()
            for (a, bits, prefix_cost, _, max_edge), mu, sigma in zip(
                to_evaluate, mus, sigmas
            ):
                if not (math.isfinite(mu) and math.isfinite(sigma) and sigma > 0):
                    raise FloatingPointError("Gaussian critic returned invalid mean/std.")
                key = (a, bits, max_edge if self.settings.free_jump else 0.0)
                self.cache[key] = (mu, sigma)
                out[a] = (prefix_cost + mu, sigma, True)
            self.budget_used += k
            self.forward_calls += 1
            if self.settings.uncertainty_beta:
                self.gaussian_guided_evaluations += k

        for a, bits, prefix_cost, _, max_edge in pending[len(to_evaluate):]:
            out[a] = (
                prefix_cost
                + self._fallback_remaining(a, bits, max_edge),
                0.0,
                False,
            )
        return out

    def _select_tree_child(self, node):
        children = list(node.children.values())
        if self.rng.random() < self.settings.epsilon_tree:
            return self.rng.choice(children)
        def score(child):
            w = self.settings.critic_prior_weight
            # Use empirical complete tour costs with prior regularization.
            q = ((w * child.prior_cost + child.sum_cost) / (w + child.visits)
                 if w + child.visits > 0 else child.prior_cost)
            exploration = self.settings.uct_exploration * self.mean_edge * math.sqrt(
                math.log1p(node.visits) / (1 + child.visits)
            )
            return (q - self.settings.uncertainty_beta * child.prior_std
                    / math.sqrt(1 + child.visits) - exploration)
        return min(children, key=score)

    def select_expand(self, root):
        path = [root]
        node = root
        while (
            (node.bits & self.active_bits) != self.active_bits
            and len(node.path) - 1 < self.settings.max_tree_depth
        ):
            if not node.expanded:
                candidate_scores = self.score_children(node)
                candidates = sorted(
                    candidate_scores,
                    key=lambda a: (candidate_scores[a][0]
                                   - self.settings.uncertainty_beta * candidate_scores[a][1], a),
                )
                limit = self.settings.max_children
                chosen = candidates[:limit] if limit is not None else candidates
                # Make sure search doesn't permanently prune every distant branch:
                # if epsilon_tree fires, swap one selected child for a random
                # alternative outside the top-k at this expansion.
                if len(chosen) < len(candidates) and self.rng.random() < self.settings.epsilon_tree:
                    alt = self.rng.choice(candidates[len(chosen):])
                    chosen = chosen[:-1] + [alt]
                for a in chosen:
                    total, std, _ = candidate_scores[a]
                    new_g = node.g + self.weights[node.path[-1]][a]
                    new_max_edge = max(
                        node.max_edge,
                        self.weights[node.path[-1]][a],
                    )
                    node.children[a] = _Node(node.path + (a,), node.bits | (1 << a),
                                             new_g, new_max_edge, total, std)
                node.expanded = True
                # Exactly one new expansion per simulation.
                child = self._select_tree_child(node)
                path.append(child)
                return child, path
            if not node.children:
                break
            node = self._select_tree_child(node)
            path.append(node)
        return node, path

    def complete_rollout(self, node):
        tour = list(node.path)
        bits = node.bits
        g = node.g
        max_edge = node.max_edge
        while bits & self.active_bits != self.active_bits:
            current = tour[-1]
            possible = [
                a for a in self.active_nodes if not (bits >> a) & 1
            ]
            # Evaluate every legal successor even if epsilon subsequently
            # chooses a random move. The strict neural budget still applies.
            partial = _Node(tuple(tour), bits, g, max_edge)
            estimates = self.score_children(partial)
            if self.rng.random() < self.settings.epsilon_rollout:
                a = self.rng.choice(possible)
            else:
                a = min(possible, key=lambda j: (
                    estimates[j][0] - self.settings.uncertainty_beta * estimates[j][1], j
                ))
            edge = self.weights[current][a]
            g += edge
            max_edge = max(max_edge, edge)
            bits |= 1 << a
            tour.append(a)
        closing_edge = self.weights[tour[-1]][self.settings.start_node]
        total = g + closing_edge
        if self.settings.free_jump:
            total -= max(max_edge, closing_edge)
        return tuple(tour), float(total)


def search_atsp(critic, raw_cost_matrix, normalization="none", config=None):
    """Run one ATSP search and return complete solutions and search diagnostics.

    ``raw_cost_matrix`` must be [N,N], with a fixed start city in config.
    Every simulation returns a full Hamiltonian cycle; no optimizer step or
    backpropagation occurs inside MCTS. Model mode is restored afterwards.
    """
    cfg = SearchConfig.from_dict(config or {})
    if raw_cost_matrix.ndim != 2 or raw_cost_matrix.shape[0] != raw_cost_matrix.shape[1]:
        raise ValueError("raw_cost_matrix must be square [N,N].")
    n = raw_cost_matrix.size(0)
    if n < 2 or not (0 <= cfg.start_node < n):
        raise ValueError("ATSP requires n>=2 and 0 <= start_node < n.")
    if cfg.active_nodes is not None and (
        len(set(cfg.active_nodes)) != len(cfg.active_nodes)
        or any(node < 0 or node >= n for node in cfg.active_nodes)
        or cfg.start_node in cfg.active_nodes
        or not cfg.active_nodes
    ):
        raise ValueError("active_nodes must be a non-empty unique subset excluding start_node.")
    previous_training = critic.training
    critic.eval()
    try:
        with torch.no_grad():
            normalized, scale = normalize_cost_matrix(raw_cost_matrix.unsqueeze(0), normalization)
            ctx = _SearchContext(critic, normalized[0], scale[0].item(), cfg)
            root = _Node(
                (cfg.start_node,),
                ctx.initial_visited_bits,
                0.0,
            )
            tours, costs = [], []
            best_tour, best_cost = None, math.inf
            for _ in range(cfg.num_simulations):
                leaf, path = ctx.select_expand(root)
                tour, cost = ctx.complete_rollout(leaf)
                tours.append(tour)
                costs.append(cost)
                for ancestor in path:
                    ancestor.visits += 1
                    ancestor.sum_cost += cost
                    ancestor.best_cost = min(cost, ancestor.best_cost)
                if cost < best_cost:
                    best_tour, best_cost = tour, cost
            return {
                "tour": torch.tensor(best_tour, device=raw_cost_matrix.device, dtype=torch.long),
                "cost": best_cost * ctx.scale,
                "cost_normalized": best_cost,
                "rollout_tours": tours,
                "rollout_costs_normalized": costs,
                "rollout_costs": [c * ctx.scale for c in costs],
                "num_simulations": len(tours),
                "unique_tours": len(set(tours)),
                "model_evaluations": ctx.budget_used,
                "model_forward_calls": ctx.forward_calls,
                "cache_hits": ctx.cache_hits,
                "gaussian_guided_evaluations": ctx.gaussian_guided_evaluations,
                "root_visits": root.visits,
            }
    finally:
        critic.train(previous_training)
