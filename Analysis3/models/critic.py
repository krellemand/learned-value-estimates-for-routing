"""Gaussian MatNet value function for partial directed ATSP tours.

There is deliberately no actor or action-logit network.  The value model
predicts the *remaining* completion cost (including the return to the start)
and its positive standard deviation in the same units as its cost matrix.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from rl4co.models.zoo.matnet.encoder import MatNetEncoder


def _indices(x, name):
    if x.ndim == 2 and x.size(-1) == 1:
        x = x.squeeze(-1)
    if x.ndim != 1:
        raise ValueError(f"{name} must have shape [B] or [B,1].")
    return x.long()


def _gather(embeddings, indices):
    return embeddings[torch.arange(embeddings.size(0), device=embeddings.device), indices]


def _masked_mean(embeddings, mask):
    weights = mask.to(embeddings.dtype).unsqueeze(-1)
    return (embeddings * weights).sum(1) / weights.sum(1).clamp_min(1)


def _masked_max(embeddings, mask):
    result = embeddings.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
    empty = ~mask.any(1)
    if empty.any():
        result = result.clone()
        result[empty] = 0
    return result


class MatNetGaussianValue(nn.Module):
    """Predicts Gaussian parameters of ATSP completion cost from a partial state.

    ``value_head`` deliberately retains the previous mean-only critic's key
    names, enabling exact reuse of its encoder and mean head.  The new
    ``log_std_head`` is trained by Gaussian NLL on actual tour completions.
    A model with a mean-only checkpoint does *not* have pretrained uncertainty.
    """
    #This is outdated and should be removed. 

    def __init__(
        self,
        embed_dim=256,
        num_encoder_layers=5,
        num_heads=16,
        normalization="batch",
        feedforward_hidden=1024,
        bias=False,
        init_embedding_kwargs=None,
        pooling="row_col",
        value_hidden_dim=None,
        min_std=1e-2,
        max_std=None,
    ):
        super().__init__()
        if pooling not in {"row", "row_col", "mean_max"}:
            raise ValueError("pooling must be row, row_col or mean_max.")
        if min_std <= 0:
            raise ValueError("min_std must be positive.")
        if max_std is not None and max_std <= min_std:
            raise ValueError("max_std must exceed min_std.")
        if init_embedding_kwargs is None:
            init_embedding_kwargs = {"mode": "RandomOneHot"}
        hidden = value_hidden_dim or embed_dim
        self.pooling = pooling
        self.min_std = float(min_std)
        self.max_std = max_std
        self.encoder = MatNetEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_encoder_layers,
            normalization=normalization,
            feedforward_hidden=feedforward_hidden,
            bias=bias,
            init_embedding_kwargs=init_embedding_kwargs,
        )
        feature_dim = {"row": 3, "row_col": 6, "mean_max": 8}[pooling] * embed_dim + 1
        self.value_head = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.log_std_head = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        # Start with a non-negligible predicted std for mean-only checkpoint
        # initialization. This is not treated as calibrated uncertainty.
        nn.init.constant_(self.log_std_head[-1].bias, 0.5)

    def encode(self, td: TensorDict):
        embeddings, _ = self.encoder(td)
        return embeddings

    def features_from_embeddings(self, td, row_emb, col_emb):
        current = _indices(td["current_node"], "current_node")
        start = _indices(td["start_node"], "start_node") if "start_node" in td.keys() else current
        visited = td["visited_mask"].bool()
        remaining = ~visited
        cr, sr = _gather(row_emb, current), _gather(row_emb, start)
        rm = _masked_mean(row_emb, remaining)
        progress = visited.to(row_emb.dtype).mean(1, keepdim=True)
        if self.pooling == "row":
            return torch.cat([rm, cr, sr, progress], -1)
        cc, sc = _gather(col_emb, current), _gather(col_emb, start)
        cm = _masked_mean(col_emb, remaining)
        if self.pooling == "row_col":
            return torch.cat([rm, cm, cr, cc, sr, sc, progress], -1)
        return torch.cat([
            rm, _masked_max(row_emb, remaining), cm, _masked_max(col_emb, remaining),
            cr, cc, sr, sc, progress,
        ], -1)

    def value_from_embeddings(self, td, row_emb, col_emb):
        features = self.features_from_embeddings(td, row_emb, col_emb)
        mean = self.value_head(features).squeeze(-1)
        std = F.softplus(self.log_std_head(features).squeeze(-1)) + self.min_std
        if self.max_std is not None:
            std = std.clamp(max=self.max_std)
        return {"mean": mean, "std": std}

    def forward(self, td: TensorDict):
        row_emb, col_emb = self.encode(td)
        return self.value_from_embeddings(td, row_emb, col_emb)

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

    def value_from_embeddings(self, state, embeddings, col_emb=None):
        if col_emb is None:
            row_emb, col_emb = embeddings
        else:
            row_emb = embeddings
        current_nodes = state["current_node"]
        if current_nodes.ndim == 1:
            num_graphs, num_steps = current_nodes.size(0), 1
        elif current_nodes.ndim == 2:
            num_graphs, num_steps = current_nodes.shape
        else:
            raise ValueError("current_node must have shape [B] or [B,T].")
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

        if current_nodes.ndim == 1:
            mu = mu.squeeze(-1)
            std = std.squeeze(-1)
        return {"mean": mu, "std": std}

    def forward(self, state: TensorDict):
        if not isinstance(state, TensorDict):
            state = dict(state)
        return self.value_from_embeddings(state, self.encode(state))