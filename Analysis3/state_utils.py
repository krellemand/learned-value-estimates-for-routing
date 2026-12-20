from __future__ import annotations

import torch
from tensordict import TensorDict


def instance_mean_scale(cost_matrix: torch.Tensor) -> torch.Tensor:
    if cost_matrix.ndim != 3 or cost_matrix.size(1) != cost_matrix.size(2):
        raise ValueError("cost_matrix must have shape [B, N, N].")

    n = cost_matrix.size(1)
    mask = ~torch.eye(n, dtype=torch.bool, device=cost_matrix.device)
    scale = cost_matrix[:, mask].mean(dim=1)
    return scale.clamp_min(1e-8)


def normalize_cost_matrix(cost_matrix: torch.Tensor, normalization: str):
    if normalization == "none":
        scale = torch.ones(
            cost_matrix.size(0),
            dtype=cost_matrix.dtype,
            device=cost_matrix.device,
        )
        return cost_matrix, scale

    if normalization == "instance_mean":
        scale = instance_mean_scale(cost_matrix)
        return cost_matrix / scale[:, None, None], scale

    raise ValueError(f"Unknown normalization: {normalization!r}")


def make_state(
    model_cost_matrix,
    current_node,
    start_node,
    visited_mask,
    max_edge_so_far=None,
):
    state = {
        "cost_matrix": model_cost_matrix,
        "current_node": current_node,
        "start_node": start_node,
        "visited_mask": visited_mask,
    }
    if max_edge_so_far is not None:
        state["max_edge_so_far"] = max_edge_so_far
    return TensorDict(state, batch_size=[model_cost_matrix.size(0)])
