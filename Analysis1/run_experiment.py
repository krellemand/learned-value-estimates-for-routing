import argparse
import copy
import json
import os

import h5py
import torch
from torch.utils.data import DataLoader, Subset

from . import models
from .dataset import ATSPDataset
from .experiment_config import (
    DATASETS,
    EXPERIMENTS,
    EXPERIMENT_ROOT,
    MODELS,
    VAL_SAMPLES,
    TEST_SAMPLES,
    TRAIN_START,
)
from .experiment_utils import (
    create_experiment_dir,
    evaluate_model,
    get_device,
    load_checkpoint,
    save_json,
    set_seed,
    train_model,
)
DEFAULT_SPLIT = {
    "val_start": 0,
    "val_samples": VAL_SAMPLES,

    "test_start": VAL_SAMPLES,
    "test_samples": TEST_SAMPLES,

    "train_start": TRAIN_START,
}


# ============================================================
# Configuration helpers
# ============================================================


def get_experiment_by_name(run_name):
    """Return one experiment configuration by run name."""

    matches = [
        experiment
        for experiment in EXPERIMENTS
        if experiment["run_name"] == run_name
    ]

    if not matches:
        raise ValueError(
            f"Unknown run_name: '{run_name}'."
        )

    if len(matches) > 1:
        raise ValueError(
            f"Duplicate run_name found: '{run_name}'. "
            "Every experiment must have a unique run_name."
        )

    return matches[0]


def validate_config_references(experiment):
    """Check that dataset and model references exist."""

    dataset_name = experiment["dataset"]
    model_name = experiment["model"]

    if dataset_name not in DATASETS:
        raise ValueError(
            f"Experiment '{experiment['run_name']}' refers to "
            f"unknown dataset '{dataset_name}'."
        )

    if model_name not in MODELS:
        raise ValueError(
            f"Experiment '{experiment['run_name']}' refers to "
            f"unknown model '{model_name}'."
        )


# def build_resolved_config(experiment):
#     """
#     Build the self-contained config saved with an experiment.
#     """

#     validate_config_references(experiment)

#     dataset_name = experiment["dataset"]
#     model_name = experiment["model"]

#     return {
#         "run_name": experiment["run_name"],
#         "dataset_name": dataset_name,
#         "dataset": copy.deepcopy(DATASETS[dataset_name]),
#         "model_name": model_name,
#         "model": copy.deepcopy(MODELS[model_name]),
#         "training": {
#             "train_samples": experiment["train_samples"],
#             "val_samples": experiment["val_samples"],
#             "test_samples": experiment["test_samples"],
#             "normalization": experiment["normalization"],
#             "learning_rate": experiment["learning_rate"],
#             "batch_size": experiment["batch_size"],
#             "epochs": experiment["epochs"],
#             "seed": experiment["seed"],
#         },
#     }
def build_resolved_config(experiment):
    """
    Build a self-contained configuration that records the
    experiment, dataset definition, model definition, and
    fixed data split.
    """

    validate_config_references(experiment)

    dataset_name = experiment["dataset"]
    model_name = experiment["model"]

    return {
        "run_name": experiment["run_name"],

        "dataset_name": dataset_name,
        "dataset": copy.deepcopy(
            DATASETS[dataset_name]
        ),

        "model_name": model_name,
        "model": copy.deepcopy(
            MODELS[model_name]
        ),

        # Fixed split, unless the experiment gives its own
        # (used by the second replicate).
        "split": copy.deepcopy(
            experiment.get("split", DEFAULT_SPLIT)
        ),

        "training": {
            "train_samples":
                experiment["train_samples"],

            "normalization":
                experiment["normalization"],

            "learning_rate":
                experiment["learning_rate"],

            "batch_size":
                experiment["batch_size"],

            "epochs":
                experiment["epochs"],

            "seed":
                experiment["seed"],
        },
    }


def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def config_without_epochs(config):
    """Copy config and remove only the epoch target."""

    config_copy = copy.deepcopy(config)
    config_copy["training"].pop("epochs", None)
    return config_copy


def find_config_differences(old, new, prefix=""):
    """Recursively report configuration differences."""

    differences = []

    if isinstance(old, dict) and isinstance(new, dict):
        keys = sorted(set(old.keys()) | set(new.keys()))

        for key in keys:
            path = f"{prefix}.{key}" if prefix else key

            if key not in old:
                differences.append(f"{path}: added {new[key]!r}")
                continue

            if key not in new:
                differences.append(f"{path}: removed (was {old[key]!r})")
                continue

            differences.extend(
                find_config_differences(
                    old[key],
                    new[key],
                    path,
                )
            )

        return differences

    if old != new:
        differences.append(
            f"{prefix}: {old!r} -> {new!r}"
        )

    return differences


def check_resume_config(saved_config, current_config):
    """
    Only the epoch target may change for an existing run_name.
    """

    saved_without_epochs = config_without_epochs(saved_config)
    current_without_epochs = config_without_epochs(current_config)

    if saved_without_epochs == current_without_epochs:
        return

    differences = find_config_differences(
        saved_without_epochs,
        current_without_epochs,
    )

    difference_text = "\n".join(
        f"  - {item}"
        for item in differences
    )

    raise ValueError(
        "\nExperiment configuration has changed.\n\n"
        "Only 'epochs' may be changed for an existing run_name.\n"
        "Create a new run_name for this experiment instead.\n\n"
        "Changed settings:\n"
        f"{difference_text}"
    )


# ============================================================
# Dataset helpers
# ============================================================


def validate_dataset_size(
    file_path,
    train_samples,
    val_samples,
    test_samples,
):
    """Ensure the HDF5 file contains enough examples."""

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset does not exist: {file_path}"
        )

    with h5py.File(file_path, "r") as f:
        if "cost_matrix" not in f:
            raise ValueError(
                f"{file_path} does not contain 'cost_matrix'."
            )

        available = len(f["cost_matrix"])

    required = train_samples + val_samples + test_samples

    if available < required:
        raise ValueError(
            "\nNot enough data for experiment.\n\n"
            f"Dataset:           {file_path}\n"
            f"Available samples: {available}\n"
            f"Required samples:  {required}\n"
            f"  Train:           {train_samples}\n"
            f"  Validation:      {val_samples}\n"
            f"  Test:            {test_samples}\n"
            f"Missing:           {required - available}"
        )

    return available


def create_experiment_dataloaders(
    file_path,
    train_samples,
    batch_size,
    split=None,
):
    """
    Fixed split:

    Validation:
        0 - 499

    Test:
        500 - 999

    Training:
        1000 onward
    """

    if split is None:
        split = DEFAULT_SPLIT

    val_start = split["val_start"]
    val_samples = split["val_samples"]
    test_start = split["test_start"]
    test_samples = split["test_samples"]
    train_start = split["train_start"]

    required_samples = max(
        val_start + val_samples,
        test_start + test_samples,
        train_start + train_samples,
    )

    # --------------------------------------------------------
    # Check available data
    # --------------------------------------------------------

    with h5py.File(
        file_path,
        "r",
    ) as f:

        available_samples = len(
            f["cost_matrix"]
        )

    if available_samples < required_samples:

        raise ValueError(
            "\nNot enough data for experiment.\n\n"
            f"Available samples: {available_samples}\n"
            f"Required samples:  {required_samples}\n"
            f"Training samples:  {train_samples}\n"
            f"Missing:           "
            f"{required_samples - available_samples}"
        )

    # --------------------------------------------------------
    # Base dataset
    # --------------------------------------------------------

    base_dataset = ATSPDataset(
        file_path=file_path,
        split="train",
        num_samples=required_samples,
        train_ratio=1.0,
        val_ratio=0.0,
    )

    # --------------------------------------------------------
    # Fixed indices
    # --------------------------------------------------------

    val_indices = range(
        val_start,
        val_start + val_samples,
    )

    test_indices = range(
        test_start,
        test_start + test_samples,
    )

    train_indices = range(
        train_start,
        train_start + train_samples,
    )

    # --------------------------------------------------------
    # Subsets
    # --------------------------------------------------------

    train_dataset = Subset(
        base_dataset,
        train_indices,
    )

    val_dataset = Subset(
        base_dataset,
        val_indices,
    )

    test_dataset = Subset(
        base_dataset,
        test_indices,
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
    )


# ============================================================
# Model creation
# ============================================================


def create_model(model_config):
    """
    Instantiate a model defined in experiment_config.py.

    The class only needs to be exported by models/__init__.py.
    """

    class_name = model_config["class_name"]
    kwargs = model_config.get("kwargs", {})

    if not hasattr(models, class_name):
        raise ValueError(
            f"Model class '{class_name}' is not exported "
            "from models/__init__.py."
        )

    model_class = getattr(models, class_name)
    return model_class(**kwargs)


# ============================================================
# One experiment
# ============================================================


def run_experiment(experiment, run_test=False):
    """Run, resume, or skip one configured experiment."""

    resolved_config = build_resolved_config(experiment)

    run_name = resolved_config["run_name"]
    training_config = resolved_config["training"]
    dataset_config = resolved_config["dataset"]
    model_config = resolved_config["model"]

    print()
    print("=" * 70)
    print(f"Experiment: {run_name}")
    print("=" * 70)

    experiment_dir = create_experiment_dir(
        run_name=run_name,
        root_dir=EXPERIMENT_ROOT,
    )

    config_path = os.path.join(experiment_dir, "config.json")
    last_model_path = os.path.join(experiment_dir, "last_model.pt")
    best_model_path = os.path.join(experiment_dir, "best_model.pt")
    metrics_path = os.path.join(experiment_dir, "metrics.csv")
    test_metrics_path = os.path.join(experiment_dir, "test_metrics.json")

    # --------------------------------------------------------
    # Protect existing experiments
    # --------------------------------------------------------

    if os.path.exists(config_path):
        saved_config = load_json(config_path)

        check_resume_config(
            saved_config=saved_config,
            current_config=resolved_config,
        )

    else:
        # Do not trust orphaned checkpoints/metrics whose config
        # is unknown.
        if (
            os.path.exists(last_model_path)
            or os.path.exists(best_model_path)
            or os.path.exists(metrics_path)
        ):
            raise RuntimeError(
                f"Experiment directory '{experiment_dir}' contains "
                "training artifacts but no config.json. Use a new "
                "run_name or clean the directory."
            )

    # Save the current resolved config. If resuming, only the
    # requested epoch target can have changed.
    save_json(
        resolved_config,
        config_path,
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    file_path = dataset_config[
        "file_path"
    ]

    train_samples = training_config[
        "train_samples"
    ]

    # Number of samples currently stored
    with h5py.File(
        file_path,
        "r",
    ) as f:

        available_samples = len(
            f["cost_matrix"]
        )


    print(
        f"Dataset: {file_path}"
    )

    print(
        f"Available samples: "
        f"{available_samples}"
    )

    print(
        f"Split:"
    )

    split = resolved_config["split"]

    print(
        f"  Validation: {split['val_start']}-"
        f"{split['val_start'] + split['val_samples'] - 1} "
        f"({split['val_samples']})"
    )

    print(
        f"  Test:       {split['test_start']}-"
        f"{split['test_start'] + split['test_samples'] - 1} "
        f"({split['test_samples']})"
    )

    print(
        f"  Train:      {split['train_start']}-"
        f"{split['train_start'] + train_samples - 1} "
        f"({train_samples})"
    )


    train_loader, val_loader, test_loader = (
        create_experiment_dataloaders(
            file_path=file_path,
            train_samples=train_samples,
            batch_size=training_config[
                "batch_size"
            ],
            split=split,
        )
    )
    # --------------------------------------------------------
    # Seed, model, optimizer
    # --------------------------------------------------------

    set_seed(training_config["seed"])

    device = get_device()

    model = create_model(
        model_config
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    requested_epochs = training_config["epochs"]

    start_epoch = 1
    best_val_mae = float("inf")

    # --------------------------------------------------------
    # Resume if possible
    # --------------------------------------------------------

    if os.path.exists(last_model_path):
        checkpoint = load_checkpoint(
            file_path=last_model_path,
            model=model,
            optimizer=optimizer,
            device=device,
        )

        completed_epoch = int(checkpoint["epoch"])

        best_val_mae = float(
            checkpoint.get(
                "best_val_mae",
                float("inf"),
            )
        )

        start_epoch = completed_epoch + 1

        print(
            f"Found checkpoint at epoch {completed_epoch}."
        )

        if completed_epoch >= requested_epochs:
            print(
                f"Training already complete for requested epoch "
                f"{requested_epochs}. Skipping training."
            )
        else:
            print(
                f"Resuming training at epoch {start_epoch}."
            )

    else:
        print(
            "No checkpoint found. Starting from scratch."
        )

    # --------------------------------------------------------
    # Train if needed
    # --------------------------------------------------------

    if start_epoch <= requested_epochs:
        train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            epochs=requested_epochs,
            experiment_dir=experiment_dir,
            device=device,
            normalization=training_config["normalization"],
            start_epoch=start_epoch,
            best_val_mae=best_val_mae,
            config=resolved_config,
        )

    # --------------------------------------------------------
    # Optional test evaluation
    # --------------------------------------------------------

    if run_test:
        if not os.path.exists(best_model_path):
            raise FileNotFoundError(
                f"Cannot test '{run_name}': best_model.pt does not exist."
            )

        load_checkpoint(
            file_path=best_model_path,
            model=model,
            optimizer=None,
            device=device,
        )

        test_metrics = evaluate_model(
            model=model,
            dataloader=test_loader,
            device=device,
            normalization=training_config["normalization"],
        )

        save_json(
            test_metrics,
            test_metrics_path,
        )

        print()
        print("Test results")
        print("-" * 30)
        print(f"MSE:  {test_metrics['mse']:.6f}")
        print(f"RMSE: {test_metrics['rmse']:.6f}")
        print(f"MAE:  {test_metrics['mae']:.6f}")
        print(f"R²:   {test_metrics['r2']:.6f}")

        if "relative_mae_percent" in test_metrics:
            print(
                "Relative MAE: "
                f"{test_metrics['relative_mae_percent']:.2f}%"
            )


# ============================================================
# CLI
# ============================================================


def list_experiments():
    print("Configured experiments:")
    print()

    for experiment in EXPERIMENTS:
        print(f"  {experiment['run_name']}")


def validate_unique_run_names():
    run_names = [
        experiment["run_name"]
        for experiment in EXPERIMENTS
    ]

    duplicates = sorted({
        name
        for name in run_names
        if run_names.count(name) > 1
    })

    if duplicates:
        raise ValueError(
            "Duplicate run_name values in experiment_config.py: "
            + ", ".join(duplicates)
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run configured ATSP value-model experiments."
        )
    )

    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help=(
            "Run one experiment by run_name. "
            "If omitted, all configured experiments run."
        ),
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help=(
            "After training/skipping, evaluate the best checkpoint "
            "on the test set."
        ),
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List configured experiment names and exit.",
    )

    args = parser.parse_args()

    validate_unique_run_names()

    if args.list:
        list_experiments()
        return

    if args.run is not None:
        experiment = get_experiment_by_name(args.run)

        run_experiment(
            experiment,
            run_test=args.test,
        )
        return

    # No --run specified: run all configured experiments.
    for experiment in EXPERIMENTS:
        run_experiment(
            experiment,
            run_test=args.test,
        )


if __name__ == "__main__":
    main()
