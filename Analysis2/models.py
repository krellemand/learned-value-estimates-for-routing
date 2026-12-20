from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from rl4co.models.zoo.matnet.encoder import MatNetEncoder


class PartialTourValueCritic(nn.Module):
    """State-aware V(s) critic for expected remaining ATSP tour cost."""

    def __init__(self, embed_dim=256, num_encoder_layers=5, num_heads=16,
                 normalization="batch", feedforward_hidden=1024, bias=False,
                 pooling="row_col"):
        super().__init__()
        if pooling not in {"row", "row_col"}:
            raise ValueError("pooling must be 'row' or 'row_col'.")
        self.pooling = pooling
        self.encoder = MatNetEncoder(
            embed_dim=embed_dim, num_heads=num_heads,
            num_layers=num_encoder_layers, normalization=normalization,
            feedforward_hidden=feedforward_hidden, bias=bias,
            init_embedding_kwargs={"mode": "RandomOneHot"},
        )
        feature_dim = 3 * embed_dim + 1 if pooling == "row" else 6 * embed_dim + 1
        self.value_head = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def encode(self, state: TensorDict):
        if not isinstance(state, TensorDict):
            state = TensorDict(
                {"cost_matrix": state["cost_matrix"]},
                batch_size=[state["cost_matrix"].size(0)],
            )
        return self.encoder(state)[0]

    def value_from_embeddings(self, state, embeddings):
        row_emb, col_emb = embeddings
        num_graphs, num_steps = state["current_node"].shape[:2]
        current = state["current_node"].long().reshape(-1)
        start = state["start_node"].long().reshape(-1)
        visited = state["visited_mask"].bool().reshape(
            num_graphs * num_steps, -1
        )
        row_emb = row_emb.repeat_interleave(num_steps, dim=0)
        col_emb = col_emb.repeat_interleave(num_steps, dim=0)
        batch = torch.arange(
            num_graphs * num_steps, device=row_emb.device
        )
        remaining = ~visited
        denominator = remaining.sum(dim=1, keepdim=True).clamp_min(1).to(row_emb.dtype)
        remaining_row = (row_emb * remaining.unsqueeze(-1)).sum(dim=1) / denominator
        progress = visited.to(row_emb.dtype).sum(dim=1, keepdim=True) / visited.size(1)
        if self.pooling == "row":
            features = torch.cat([
                remaining_row, row_emb[batch, current], row_emb[batch, start], progress
            ], dim=-1)
        else:
            remaining_col = (col_emb * remaining.unsqueeze(-1)).sum(dim=1) / denominator
            features = torch.cat([
                remaining_row, remaining_col,
                row_emb[batch, current], col_emb[batch, current],
                row_emb[batch, start], col_emb[batch, start], progress,
            ], dim=-1)
        return self.value_head(features).squeeze(-1).reshape(
            num_graphs, num_steps
        )

    def forward(self, state: TensorDict):
        if not isinstance(state, TensorDict):
            state = dict(state)
        return self.value_from_embeddings(state, self.encode(state))


class GaussianPartialTourValueCritic(nn.Module):
    """State-aware V(s) critic predicting mean (mu) and uncertainty (std) of remaining ATSP cost."""

    def __init__(self, embed_dim=256, num_encoder_layers=5, num_heads=16,
                 normalization="batch", feedforward_hidden=1024, bias=False,
                 pooling="row_col", min_std=1e-3, beta=0.5):
        super().__init__()
        if pooling not in {"row", "row_col"}:
            raise ValueError("pooling must be 'row' or 'row_col'.")
        self.pooling = pooling
        self.min_std = min_std
        self.beta = beta

        self.encoder = MatNetEncoder(
            embed_dim=embed_dim, num_heads=num_heads,
            num_layers=num_encoder_layers, normalization=normalization,
            feedforward_hidden=feedforward_hidden, bias=bias,
            init_embedding_kwargs={"mode": "RandomOneHot"},
        )
        feature_dim = 3 * embed_dim + 1 if pooling == "row" else 6 * embed_dim + 1

        self.value_head = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 2),
        )

    def encode(self, state: TensorDict):
        if not isinstance(state, TensorDict):
            state = TensorDict(
                {"cost_matrix": state["cost_matrix"]},
                batch_size=[state["cost_matrix"].size(0)],
            )
        return self.encoder(state)[0]

    def value_from_embeddings(self, state, embeddings):
        row_emb, col_emb = embeddings
        num_graphs, num_steps = state["current_node"].shape[:2]
        current = state["current_node"].long().reshape(-1)
        start = state["start_node"].long().reshape(-1)
        visited = state["visited_mask"].bool().reshape(
            num_graphs * num_steps, -1
        )
        row_emb = row_emb.repeat_interleave(num_steps, dim=0)
        col_emb = col_emb.repeat_interleave(num_steps, dim=0)
        batch = torch.arange(
            num_graphs * num_steps, device=row_emb.device
        )
        remaining = ~visited
        denominator = remaining.sum(dim=1, keepdim=True).clamp_min(1).to(row_emb.dtype)
        remaining_row = (row_emb * remaining.unsqueeze(-1)).sum(dim=1) / denominator
        progress = visited.to(row_emb.dtype).sum(dim=1, keepdim=True) / visited.size(1)

        if self.pooling == "row":
            features = torch.cat([
                remaining_row, row_emb[batch, current], row_emb[batch, start], progress
            ], dim=-1)
        else:
            remaining_col = (col_emb * remaining.unsqueeze(-1)).sum(dim=1) / denominator
            features = torch.cat([
                remaining_row, remaining_col,
                row_emb[batch, current], col_emb[batch, current],
                row_emb[batch, start], col_emb[batch, start], progress,
            ], dim=-1)

        out = self.value_head(features)
        mu = out[..., 0].reshape(num_graphs, num_steps)

        raw_std = torch.clamp(out[..., 1], min=-10.0, max=5.0)
        std = (F.softplus(raw_std) + self.min_std).reshape(num_graphs, num_steps)

        return mu, std

    def forward(self, state: TensorDict):
        if not isinstance(state, TensorDict):
            state = dict(state)
        return self.value_from_embeddings(state, self.encode(state))
