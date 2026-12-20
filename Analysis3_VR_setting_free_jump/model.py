"""Analysis3 value critic with the local free-jump prefix feature."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GaussianFreeJumpValueCritic(nn.Module):
    """Predict free-jump cost-to-go using an Analysis3 Gaussian TSP critic.

    The base MatNet sees the ordinary partial-TSP state. A small residual head
    additionally sees the largest edge already used in the current route.
    """

    def __init__(self, base_critic: nn.Module, hidden_dim: int = 128):
        super().__init__()
        self.base_critic = base_critic
        self.min_std = float(base_critic.min_std)
        self.free_jump_head = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        nn.init.zeros_(self.free_jump_head[-1].weight)
        nn.init.zeros_(self.free_jump_head[-1].bias)

    def encode(self, state):
        return self.base_critic.encode({"cost_matrix": state["cost_matrix"]})

    def value_from_embeddings(self, state, row_embeddings, col_embeddings=None):
        base_prediction = self.base_critic.value_from_embeddings(
            state,
            row_embeddings,
            col_embeddings,
        )
        mean = base_prediction["mean"].reshape(-1)
        std = base_prediction["std"].reshape(-1)
        if "max_edge_so_far" in state.keys():
            max_edge = state["max_edge_so_far"].reshape(-1).to(mean.dtype)
        else:
            max_edge = torch.zeros_like(mean)
        progress = state["visited_mask"].to(mean.dtype).mean(dim=-1).reshape(-1)
        context = torch.stack((mean, std, max_edge, progress), dim=-1)
        correction = self.free_jump_head(context)

        stable_std = (std - self.min_std).clamp_min(1e-8)
        base_raw_std = torch.log(torch.expm1(stable_std))
        adjusted_std = F.softplus(base_raw_std + correction[:, 1]) + self.min_std
        return {
            "mean": (mean + correction[:, 0]).reshape_as(base_prediction["mean"]),
            "std": adjusted_std.reshape_as(base_prediction["std"]),
        }

    def forward(self, state):
        embeddings = self.encode(state)
        return self.value_from_embeddings(state, embeddings)
