import os

from .data_config import (
    DATASETS,
    DATA_DIR,
)

from .data_generation import (
    get_dataset_size,
    validate_dataset,
    generate_and_solve_atsp_data,
)


def ensure_dataset(config):

    name = config["name"]

    num_nodes = config[
        "num_nodes"
    ]

    target_samples = config[
        "target_samples"
    ]

    file_path = os.path.join(
        DATA_DIR,
        f"{name}.h5",
    )

    # --------------------------------------------------------
    # Validate existing file
    # --------------------------------------------------------

    validate_dataset(
        file_path=file_path,
        num_nodes=num_nodes,
    )

    current_samples = (
        get_dataset_size(
            file_path
        )
    )

    print()
    print(
        f"Dataset: {name}"
    )

    print(
        f"Path: {file_path}"
    )

    print(
        f"Current samples: "
        f"{current_samples}"
    )

    print(
        f"Target samples:  "
        f"{target_samples}"
    )

    # --------------------------------------------------------
    # Already enough
    # --------------------------------------------------------

    if (
        current_samples
        >= target_samples
    ):

        print(
            "✓ Dataset already satisfies "
            "the requested size."
        )

        if (
            current_samples
            > target_samples
        ):

            print(
                f"  Note: file contains "
                f"{current_samples - target_samples} "
                f"more instances than requested."
            )

        return

    # --------------------------------------------------------
    # Generate only what is missing
    # --------------------------------------------------------

    missing = (
        target_samples
        - current_samples
    )

    print(
        f"Generating {missing} "
        f"missing instances..."
    )

    generate_and_solve_atsp_data(
        num_samples=missing,

        num_nodes=num_nodes,

        file_path=file_path,

        # Important:
        start_index=current_samples,

        time_limit_ms=config.get(
            "time_limit_ms",
            100,
        ),

        save_batch_size=config.get(
            "save_batch_size",
            100,
        ),

        base_seed=config.get(
            "base_seed",
            42,
        ),
    )

    # --------------------------------------------------------
    # Verify
    # --------------------------------------------------------

    final_samples = (
        get_dataset_size(
            file_path
        )
    )

    print(
        f"✓ {name}: "
        f"{final_samples} total instances"
    )


def main():

    os.makedirs(
        DATA_DIR,
        exist_ok=True,
    )

    for config in DATASETS:

        if not config.get(
            "enabled",
            True,
        ):
            continue

        ensure_dataset(
            config
        )


if __name__ == "__main__":
    main()