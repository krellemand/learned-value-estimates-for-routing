import os

from .data_config import DATASETS, DATA_DIR
from .data_generation import (
    generate_and_save_data,
    get_dataset_size,
    validate_dataset,
)


def ensure_dataset(config: dict, data_dir: str = DATA_DIR) -> None:
    name = config["name"]
    num_nodes = config["num_nodes"]
    target_samples = config["target_samples"]
    file_path = os.path.join(data_dir, f"{name}.h5")

    base_seed = config.get("base_seed", 42)
    validate_dataset(file_path, num_nodes, base_seed)
    current_samples = get_dataset_size(file_path)

    print(f"\nDataset: {name}")
    print(f"Path: {file_path}")
    print(f"Current samples: {current_samples}")
    print(f"Target samples:  {target_samples}")

    if current_samples >= target_samples:
        print("Dataset already satisfies the requested size.")
        return

    missing = target_samples - current_samples
    print(f"Generating {missing} missing instances...")
    generate_and_save_data(
        num_samples=missing,
        num_nodes=num_nodes,
        file_path=file_path,
        start_index=current_samples,
        save_batch_size=config.get("save_batch_size", 100),
        base_seed=base_seed,
    )

    final_samples = get_dataset_size(file_path)
    print(f"Finished: {final_samples} total instances.")


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    for config in DATASETS:
        if config.get("enabled", True):
            ensure_dataset(config)


if __name__ == "__main__":
    main()
