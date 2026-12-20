"""Generate one directed metric and sample Experiment 3 instances on demand."""

from pathlib import Path

import numpy as np

MATRIX_NODES = 128
SAMPLE_NODES = 64
TRAIN_SAMPLES = 60
VALIDATION_SAMPLES = 4
EVALUATION_SAMPLES = 20
EXACT_COMPLETION_THRESHOLD = 7
DATA_SEED = 42
COST_UNITS = 1000
DEPOT_NODE = 0
DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent / "data" / "samples_fixed_depot.npz"
)


def generate_cost_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coordinates = rng.random((MATRIX_NODES, 2))
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=2)
    factors = rng.uniform(0.7, 1.5, (MATRIX_NODES, MATRIX_NODES))
    matrix = np.ceil(COST_UNITS * distances * factors).astype(np.int64)
    for k in range(MATRIX_NODES):
        np.minimum(matrix, matrix[:, k, None] + matrix[None, k, :], out=matrix)

    return matrix


def _draw_nodes(rng: np.random.Generator) -> np.ndarray:
    customers = rng.choice(
        np.arange(1, MATRIX_NODES),
        size=SAMPLE_NODES - 1,
        replace=False,
    )
    return np.concatenate(([DEPOT_NODE], np.sort(customers)))


def _location_set(nodes: np.ndarray) -> frozenset[int]:
    return frozenset(nodes.tolist())


def sample_evaluation_nodes(
    rng: np.random.Generator,
    count: int,
    reserved_nodes=(),
) -> np.ndarray:
    if count < 1:
        raise ValueError("At least one instance is required.")
    samples = []
    reserved = {_location_set(nodes) for nodes in reserved_nodes}
    while len(samples) < count:
        nodes = _draw_nodes(rng)
        locations = _location_set(nodes)
        if locations not in reserved:
            samples.append(nodes)
            reserved.add(locations)
    return np.stack(samples)


def load_or_create_dataset(
    path: Path,
    *,
    data_seed: int = DATA_SEED,
    validation_count: int = VALIDATION_SAMPLES,
    evaluation_count: int = EVALUATION_SAMPLES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a persistent matrix and fixed held-out location subsets."""
    if validation_count < 1 or evaluation_count < 1:
        raise ValueError("Validation and evaluation counts must be positive.")
    path = Path(path)
    if path.is_file():
        with np.load(path, allow_pickle=False) as archive:
            required = {
                "cost_matrix", "validation_nodes", "eval_nodes",
                "cost_units", "data_seed",
            }
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(
                    f"Dataset {path} is missing required arrays: {sorted(missing)}."
                )
            matrix = archive["cost_matrix"]
            validation = archive["validation_nodes"]
            evaluation = archive["eval_nodes"]
            cost_units = int(archive["cost_units"].item())
            saved_seed = int(archive["data_seed"].item())
        if saved_seed != data_seed:
            raise ValueError(
                f"Dataset {path} was generated with data seed {saved_seed}, "
                f"not {data_seed}. Choose another --dataset path to create a "
                "different fixed dataset."
            )
        if len(validation) != validation_count or len(evaluation) != evaluation_count:
            raise ValueError(
                f"Dataset {path} contains {len(validation)} validation and "
                f"{len(evaluation)} evaluation subsets; requested "
                f"{validation_count} and {evaluation_count}. Choose another "
                "--dataset path to create splits with different sizes."
            )
        _validate_dataset(matrix, validation, evaluation, cost_units)
        return matrix, validation, evaluation

    matrix = generate_cost_matrix(data_seed)
    validation_seed, evaluation_seed = np.random.SeedSequence(data_seed).spawn(2)
    validation = sample_evaluation_nodes(
        np.random.default_rng(validation_seed), validation_count
    )
    evaluation = sample_evaluation_nodes(
        np.random.default_rng(evaluation_seed),
        evaluation_count,
        reserved_nodes=validation,
    )
    _validate_dataset(matrix, validation, evaluation, COST_UNITS)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        cost_matrix=matrix,
        validation_nodes=validation,
        eval_nodes=evaluation,
        cost_units=COST_UNITS,
        data_seed=data_seed,
    )
    return matrix, validation, evaluation


def _validate_dataset(
    matrix: np.ndarray,
    validation: np.ndarray,
    evaluation: np.ndarray,
    cost_units: int,
) -> None:
    if matrix.shape != (MATRIX_NODES, MATRIX_NODES) or not np.issubdtype(
        matrix.dtype, np.integer
    ):
        raise ValueError(
            f"cost_matrix must be an integer {MATRIX_NODES} x {MATRIX_NODES} array."
        )
    if cost_units != COST_UNITS:
        raise ValueError(f"Dataset cost_units must equal {COST_UNITS}.")
    if not np.all(matrix[:, None, :] <= matrix[:, :, None] + matrix[None, :, :]):
        raise ValueError("Dataset cost_matrix does not satisfy the triangle inequality.")
    for name, instances in (("validation", validation), ("evaluation", evaluation)):
        if (
            instances.ndim != 2
            or instances.shape[1] != SAMPLE_NODES
            or not np.issubdtype(instances.dtype, np.integer)
            or np.any(instances < 0)
            or np.any(instances >= MATRIX_NODES)
            or any(len(set(nodes.tolist())) != SAMPLE_NODES for nodes in instances)
        ):
            raise ValueError(
                f"{name}_nodes must contain 64 distinct valid matrix node IDs per instance."
            )
        if not np.all(instances[:, 0] == DEPOT_NODE):
            raise ValueError(
                f"Every {name}_nodes instance must use global node "
                f"{DEPOT_NODE} as its depot."
            )
    all_subsets = [
        _location_set(nodes) for nodes in np.concatenate((validation, evaluation))
    ]
    if len(set(all_subsets)) != len(all_subsets):
        raise ValueError("Validation and evaluation location subsets must be distinct.")


def iter_training_nodes(rng: np.random.Generator, count: int, reserved_nodes: np.ndarray):
    """Draw each training instance on demand, skipping held-out location sets."""
    reserved = {_location_set(nodes) for nodes in reserved_nodes}
    for _ in range(count):
        nodes = _draw_nodes(rng)
        while _location_set(nodes) in reserved:
            nodes = _draw_nodes(rng)
        yield nodes
