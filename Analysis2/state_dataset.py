from __future__ import annotations

import h5py
import torch
from torch.utils.data import Dataset


class PartialTourDataset(Dataset):
    """All partial-tour states for one graph with remaining-cost targets."""

    def __init__(self, file_path, indices, normalization="none"):
        self.file_path = file_path
        self.indices = list(indices)
        self.normalization = normalization
        self.h5_file = None
        with h5py.File(file_path, "r") as file:
            self.num_nodes = int(file["cost_matrix"].shape[1])
        self.states_per_graph = self.num_nodes - 1

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]
        if self.h5_file is None:
            self.h5_file = h5py.File(self.file_path, "r")

        matrix = torch.tensor(self.h5_file["cost_matrix"][source_index], dtype=torch.float32)
        tour = torch.tensor(self.h5_file["tour"][source_index], dtype=torch.long)
        step_costs = torch.tensor(self.h5_file["step_costs"][source_index], dtype=torch.float32)
        steps = self.states_per_graph
        start_node = tour[0].expand(steps)
        current_node = tour[:steps]
        visited_mask = torch.zeros(steps, self.num_nodes, dtype=torch.bool)
        for step in range(steps):
            visited_mask[step, tour[: step + 1]] = True

        scale = matrix[~torch.eye(self.num_nodes, dtype=torch.bool)].mean().clamp_min(1e-8)
        if self.normalization == "instance_mean":
            model_matrix, target_scale = matrix / scale, scale
        elif self.normalization == "none":
            model_matrix, target_scale = matrix, torch.ones(())
        else:
            raise ValueError(f"Unknown normalization: {self.normalization!r}")

        remaining_cost = torch.stack([
            step_costs[step:].sum() / target_scale
            for step in range(steps)
        ])
        return {
            "cost_matrix": model_matrix,
            "current_node": current_node,
            "start_node": start_node,
            "visited_mask": visited_mask,
            "target": remaining_cost,
        }
