import os
from typing import Optional

import h5py
import numpy as np


DEFAULT_NUM_NODES = 1 + 14 * 6


def _generate_cost_matrix(
    num_nodes: int,
    rng: np.random.Generator,
) -> np.ndarray:
    matrix = rng.uniform(
        low=0.0,
        high=1.0,
        size=(num_nodes, num_nodes),
    )

    np.fill_diagonal(matrix, 0.0)

    for k in range(num_nodes):
        matrix = np.minimum(
            matrix,
            matrix[:, [k]] + matrix[[k], :],
        )

    return matrix


def generate_cost_matrix(
    num_nodes: int = DEFAULT_NUM_NODES,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate a directed random cost matrix satisfying the triangle inequality."""
    if num_nodes < 1:
        raise ValueError("num_nodes must be greater than 0.")

    return _generate_cost_matrix(
        num_nodes=num_nodes,
        rng=np.random.default_rng(seed),
    )


def generate_cost_matrices(
    num_samples: int,
    num_nodes: int = DEFAULT_NUM_NODES,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate reproducible random cost matrices with metric closure applied."""
    if num_samples < 1:
        raise ValueError("num_samples must be greater than 0.")
    if num_nodes < 1:
        raise ValueError("num_nodes must be greater than 0.")

    rng = np.random.default_rng(seed)
    matrices = np.empty(
        (num_samples, num_nodes, num_nodes),
        dtype=np.float64,
    )

    for index in range(num_samples):
        matrices[index] = _generate_cost_matrix(
            num_nodes=num_nodes,
            rng=rng,
        )

    return matrices


def get_dataset_size(file_path: str) -> int:
    if not os.path.exists(file_path):
        return 0

    with h5py.File(file_path, "r") as file:
        if "cost_matrix" not in file:
            raise ValueError(
                f"{file_path} exists but does not contain 'cost_matrix'."
            )
        return len(file["cost_matrix"])


def validate_dataset(
    file_path: str,
    num_nodes: int,
    base_seed: Optional[int] = None,
) -> None:
    if not os.path.exists(file_path):
        return

    with h5py.File(file_path, "r") as file:
        if "cost_matrix" not in file:
            raise ValueError(
                f"{file_path} exists but does not contain 'cost_matrix'."
            )

        if "num_nodes" not in file.attrs or "base_seed" not in file.attrs:
            raise ValueError(f"{file_path} is missing dataset metadata.")

        stored_nodes = int(file.attrs["num_nodes"])
        if stored_nodes != num_nodes:
            raise ValueError(
                f"{file_path} contains n={stored_nodes}, "
                f"but config expects n={num_nodes}."
            )

        if base_seed is not None and int(file.attrs["base_seed"]) != base_seed:
            raise ValueError(
                f"{file_path} was generated with base_seed="
                f"{int(file.attrs['base_seed'])}, but config expects "
                f"base_seed={base_seed}."
            )

        if file["cost_matrix"].shape[1:] != (num_nodes, num_nodes):
            raise ValueError(
                f"{file_path} has an invalid cost_matrix shape "
                f"{file['cost_matrix'].shape}."
            )


def _append_cost_matrices(
    file_path: str,
    matrices: np.ndarray,
    num_nodes: int,
    base_seed: int,
) -> None:
    if len(matrices) == 0:
        return

    with h5py.File(file_path, "a") as file:
        if "cost_matrix" not in file:
            file.create_dataset(
                "cost_matrix",
                data=matrices,
                maxshape=(None, num_nodes, num_nodes),
                chunks=True,
                compression="gzip",
            )
            file.attrs["num_nodes"] = num_nodes
            file.attrs["base_seed"] = base_seed
            return

        dataset = file["cost_matrix"]
        old_size = dataset.shape[0]
        new_size = old_size + len(matrices)
        dataset.resize(new_size, axis=0)
        dataset[old_size:new_size] = matrices


def generate_and_save_data(
    num_samples: int,
    num_nodes: int,
    file_path: str,
    start_index: int = 0,
    base_seed: int = 42,
    save_batch_size: int = 100,
) -> None:
    """Generate and append deterministic cost matrices to an HDF5 dataset."""
    if num_samples < 0:
        raise ValueError("num_samples must not be negative.")
    if num_nodes < 1:
        raise ValueError("num_nodes must be greater than 0.")
    if start_index < 0:
        raise ValueError("start_index must not be negative.")
    if save_batch_size < 1:
        raise ValueError("save_batch_size must be greater than 0.")
    if num_samples == 0:
        return

    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    validate_dataset(file_path, num_nodes, base_seed)

    generated = 0
    while generated < num_samples:
        batch_count = min(save_batch_size, num_samples - generated)
        matrices = np.empty(
            (batch_count, num_nodes, num_nodes),
            dtype=np.float64,
        )

        for batch_index in range(batch_count):
            instance_index = start_index + generated + batch_index
            seed_sequence = np.random.SeedSequence(
                [base_seed, instance_index]
            )
            matrices[batch_index] = _generate_cost_matrix(
                num_nodes=num_nodes,
                rng=np.random.default_rng(seed_sequence),
            )

        _append_cost_matrices(
            file_path=file_path,
            matrices=matrices,
            num_nodes=num_nodes,
            base_seed=base_seed,
        )
        generated += batch_count
