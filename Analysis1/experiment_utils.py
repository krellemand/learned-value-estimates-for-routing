import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import h5py

from tensordict import TensorDict


# ============================================================
# Device
# ============================================================

def get_device():
    """
    Select the best available PyTorch device.

    Priority:
        CUDA -> MPS -> CPU
    """

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    """
    Set random seeds for Python, NumPy, and PyTorch.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Model information
# ============================================================

def count_parameters(model):
    """
    Number of trainable parameters in a model.
    """

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


# ============================================================
# Batch preparation
# ============================================================

def prepare_full_tour_batch(
    batch,
    device,
    normalization="none",
):
    """
    Prepare a batch for full-tour-cost prediction.

    Returns
    -------
    dict containing:
        model_input
        target
        raw_target
        prediction_scale
    """

    cost_matrix = batch[
        "cost_matrix"
    ].to(device)

    step_costs = batch[
        "step_costs"
    ].to(device)

    # Original tour cost
    raw_target = step_costs.sum(
        dim=1
    )

    batch_size, num_nodes, _ = (
        cost_matrix.shape
    )

    # ========================================================
    # No normalization
    # ========================================================

    if normalization == "none":

        model_matrix = cost_matrix

        target = raw_target

        prediction_scale = torch.ones(
            batch_size,
            device=device,
        )

    # ========================================================
    # Instance-level normalization
    # ========================================================

    elif normalization == "instance_mean":

        diagonal_sum = (
            cost_matrix
            .diagonal(
                dim1=1,
                dim2=2,
            )
            .sum(dim=1)
        )

        total_sum = cost_matrix.sum(
            dim=(1, 2)
        )

        off_diagonal_sum = (
            total_sum
            - diagonal_sum
        )

        mean_edge_cost = (
            off_diagonal_sum
            / (
                num_nodes
                * (num_nodes - 1)
            )
        )

        mean_edge_cost = (
            mean_edge_cost.clamp_min(
                1e-8
            )
        )

        model_matrix = (
            cost_matrix
            / mean_edge_cost[
                :,
                None,
                None,
            ]
        )

        target = (
            raw_target
            / mean_edge_cost
        )

        prediction_scale = (
            mean_edge_cost
        )

    # ========================================================
    # Invalid normalization
    # ========================================================

    else:

        raise ValueError(
            f"Unknown normalization: "
            f"{normalization}"
        )

    # ========================================================
    # TensorDict given to model
    # ========================================================

    model_input = TensorDict(
        {
            "cost_matrix":
                model_matrix,
        },
        batch_size=[
            batch_size
        ],
        device=device,
    )

    # IMPORTANT:
    # this return must be outside the if/elif blocks
    return {
        "model_input":
            model_input,

        "target":
            target,

        "raw_target":
            raw_target,

        "prediction_scale":
            prediction_scale,
    }

def validate_dataset_size(
    file_path,
    train_samples,
    val_samples,
    test_samples,
):
    """
    Check that the HDF5 file contains enough instances
    for the requested experiment split.
    """

    with h5py.File(
        file_path,
        "r"
    ) as f:

        available = len(
            f["cost_matrix"]
        )

    required = (
        train_samples
        + val_samples
        + test_samples
    )

    if available < required:

        raise ValueError(
            "\nNot enough data for experiment.\n"
            f"Dataset: {file_path}\n"
            f"Available samples: {available}\n"
            f"Required samples:  {required}\n"
            f"  Train: {train_samples}\n"
            f"  Val:   {val_samples}\n"
            f"  Test:  {test_samples}\n"
            f"Missing: {required - available}"
        )

    return available

    # --------------------------------------------------------
    # No normalization
    # --------------------------------------------------------

    if normalization == "none":

        model_matrix = cost_matrix
        target = raw_target

        prediction_scale = torch.ones(
            batch_size,
            device=device,
        )

    # --------------------------------------------------------
    # Per-instance cost-scale normalization
    # --------------------------------------------------------

    elif normalization == "instance_mean":

        diagonal_sum = (
            cost_matrix
            .diagonal(
                dim1=1,
                dim2=2,
            )
            .sum(dim=1)
        )

        total_sum = cost_matrix.sum(
            dim=(1, 2)
        )

        off_diagonal_sum = (
            total_sum
            - diagonal_sum
        )

        mean_edge_cost = (
            off_diagonal_sum
            / (
                num_nodes
                * (num_nodes - 1)
            )
        )

        mean_edge_cost = (
            mean_edge_cost.clamp_min(
                1e-8
            )
        )

        model_matrix = (
            cost_matrix
            / mean_edge_cost[:, None, None]
        )

        target = (
            raw_target
            / mean_edge_cost
        )

        prediction_scale = (
            mean_edge_cost
        )

    else:

        raise ValueError(
            f"Unknown normalization: "
            f"{normalization}"
        )

    model_input = TensorDict(
        {
            "cost_matrix":
                model_matrix
        },
        batch_size=[
            batch_size
        ],
        device=device,
    )

    return {
        "model_input":
            model_input,

        "target":
            target,

        "raw_target":
            raw_target,

        "prediction_scale":
            prediction_scale,
    }


# ============================================================
# Prediction helper
# ============================================================

def get_prediction(
    model,
    prepared_batch,
):
    """
    Run the model and return both normalized/model-space
    prediction and raw-cost prediction.
    """

    prediction = model(
        prepared_batch[
            "model_input"
        ]
    )

    # Support both:
    # (batch, 1)
    # and
    # (batch,)
    prediction = prediction.squeeze(-1)

    raw_prediction = (
        prediction
        * prepared_batch[
            "prediction_scale"
        ]
    )

    return (
        prediction,
        raw_prediction,
    )


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(
    model,
    dataloader,
    device,
    normalization="none",
    batch_preparer=prepare_full_tour_batch,
):
    """
    Evaluate a model in ORIGINAL cost units.

    Returns
    -------
    dict containing:
        mse
        rmse
        mae
        relative_mae_percent
        r2
        num_samples
    """

    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():

        for batch in dataloader:

            prepared = batch_preparer(
                batch=batch,
                device=device,
                normalization=normalization,
            )

            _, raw_prediction = (
                get_prediction(
                    model,
                    prepared,
                )
            )

            predictions.append(
                raw_prediction.cpu()
            )

            targets.append(
                prepared[
                    "raw_target"
                ].cpu()
            )

    predictions = torch.cat(
        predictions
    )

    targets = torch.cat(
        targets
    )

    errors = (
        predictions
        - targets
    )

    mse = (
        errors
        .pow(2)
        .mean()
        .item()
    )

    rmse = (
        errors
        .pow(2)
        .mean()
        .sqrt()
        .item()
    )

    mae = (
        errors
        .abs()
        .mean()
        .item()
    )

    relative_mae = (
        errors.abs()
        / targets.abs().clamp_min(
            1e-8
        )
    ).mean().item()

    # --------------------------------------------------------
    # R²
    # --------------------------------------------------------

    ss_res = (
        (targets - predictions)
        .pow(2)
        .sum()
    )

    ss_tot = (
        (
            targets
            - targets.mean()
        )
        .pow(2)
        .sum()
    )

    if ss_tot > 0:

        r2 = (
            1
            - ss_res / ss_tot
        ).item()

    else:
        r2 = float("nan")

    return {
        "mse":
            mse,

        "rmse":
            rmse,

        "mae":
            mae,

        "relative_mae_percent":
            relative_mae * 100,

        "r2":
            r2,

        "num_samples":
            len(targets),
    }


# ============================================================
# Experiment directory
# ============================================================

def create_experiment_dir(
    run_name,
    root_dir="experiments_analysis1",
):
    """
    Create and return the directory for an experiment.
    """

    experiment_dir = os.path.join(
        root_dir,
        run_name,
    )

    os.makedirs(
        experiment_dir,
        exist_ok=True,
    )

    return experiment_dir


# ============================================================
# JSON
# ============================================================

def save_json(
    data,
    file_path,
):
    """
    Save dictionary as formatted JSON.
    """

    with open(
        file_path,
        "w",
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
        )


# ============================================================
# CSV metrics
# ============================================================

METRIC_COLUMNS = [
    "epoch",

    "train_loss",
    "train_mse",
    "train_mae",

    "val_mse",
    "val_rmse",
    "val_mae",
    "val_relative_mae_percent",
    "val_r2",

    "learning_rate",
]


def initialize_metrics_file(
    file_path,
):
    """
    Create metrics.csv if it does not already exist.
    """

    if os.path.exists(
        file_path
    ):
        return

    with open(
        file_path,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=METRIC_COLUMNS,
        )

        writer.writeheader()


def append_metrics(
    file_path,
    metrics,
):
    """
    Append one epoch to metrics.csv.
    """

    with open(
        file_path,
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=METRIC_COLUMNS,
        )

        writer.writerow(
            metrics
        )


# ============================================================
# Checkpoints
# ============================================================

def save_checkpoint(
    file_path,
    model,
    optimizer,
    epoch,
    best_val_mae,
    config=None,
    scheduler=None,
):
    """
    Save training checkpoint.
    """

    checkpoint = {
        "epoch":
            epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "best_val_mae":
            best_val_mae,
    }

    if config is not None:

        checkpoint[
            "config"
        ] = config

    if scheduler is not None:

        checkpoint[
            "scheduler_state_dict"
        ] = scheduler.state_dict()

    torch.save(
        checkpoint,
        file_path,
    )


def load_checkpoint(
    file_path,
    model,
    optimizer=None,
    scheduler=None,
    device=None,
):
    """
    Load a previously saved checkpoint.

    Returns
    -------
    dict containing at least:
        epoch
        best_val_mae
    """

    if device is None:
        device = get_device()

    checkpoint = torch.load(
        file_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    if optimizer is not None:

        optimizer.load_state_dict(
            checkpoint[
                "optimizer_state_dict"
            ]
        )

    if (
        scheduler is not None
        and
        "scheduler_state_dict"
        in checkpoint
    ):

        scheduler.load_state_dict(
            checkpoint[
                "scheduler_state_dict"
            ]
        )

    return checkpoint


# ============================================================
# Training
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    experiment_dir,
    device=None,
    normalization="none",
    start_epoch=1,
    best_val_mae=float("inf"),
    scheduler=None,
    criterion=None,
    batch_preparer=prepare_full_tour_batch,
    grad_clip_norm=None,
    config=None,
):
    """
    Train a scalar-value model.

    Parameters
    ----------
    model
        Any model following:

            prediction = model(tensordict)

        and returning shape:

            (batch_size, 1)

        or:

            (batch_size,)

    epochs : int
        FINAL epoch number.

        Example:
            start_epoch = 51
            epochs = 100

        trains epochs 51 ... 100.

    normalization : str
        Current options:
            "none"
            "instance_mean"

    start_epoch : int
        First epoch to train.

    best_val_mae : float
        Best validation MAE from previous training,
        useful when resuming.

    scheduler
        Optional PyTorch learning-rate scheduler.

    criterion
        Loss function.
        Defaults to MSELoss.

    grad_clip_norm
        Optional gradient clipping threshold.
    """

    if device is None:
        device = get_device()

    if criterion is None:
        criterion = nn.MSELoss()

    model = model.to(
        device
    )

    metrics_path = os.path.join(
        experiment_dir,
        "metrics.csv",
    )

    best_model_path = os.path.join(
        experiment_dir,
        "best_model.pt",
    )

    last_model_path = os.path.join(
        experiment_dir,
        "last_model.pt",
    )

    initialize_metrics_file(
        metrics_path
    )

    # --------------------------------------------------------
    # Nothing to train
    # --------------------------------------------------------

    if start_epoch > epochs:

        print(
            f"Training already completed "
            f"through epoch "
            f"{start_epoch - 1}."
        )

        return

    print(
        f"Device: {device}"
    )

    print(
        f"Trainable parameters: "
        f"{count_parameters(model):,}"
    )

    print(
        f"Normalization: "
        f"{normalization}"
    )

    print(
        f"Training epochs "
        f"{start_epoch} -> {epochs}"
    )

    # ========================================================
    # Epoch loop
    # ========================================================

    for epoch in range(
        start_epoch,
        epochs + 1,
    ):

        model.train()

        total_loss = 0.0
        total_squared_error = 0.0
        total_absolute_error = 0.0

        total_samples = 0

        # ----------------------------------------------------
        # Training batches
        # ----------------------------------------------------

        for batch in train_loader:

            prepared = batch_preparer(
                batch=batch,
                device=device,
                normalization=normalization,
            )

            target = prepared[
                "target"
            ]

            raw_target = prepared[
                "raw_target"
            ]

            optimizer.zero_grad()

            prediction, raw_prediction = (
                get_prediction(
                    model,
                    prepared,
                )
            )

            loss = criterion(
                prediction,
                target,
            )

            loss.backward()

            if grad_clip_norm is not None:

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip_norm,
                )

            optimizer.step()

            batch_size = (
                raw_target.size(0)
            )

            total_samples += (
                batch_size
            )

            # Loss is in model/normalized target space
            total_loss += (
                loss.item()
                * batch_size
            )

            # Metrics are ALWAYS in original cost units
            raw_error = (
                raw_prediction.detach()
                - raw_target
            )

            total_squared_error += (
                raw_error
                .pow(2)
                .sum()
                .item()
            )

            total_absolute_error += (
                raw_error
                .abs()
                .sum()
                .item()
            )

        # ----------------------------------------------------
        # Training metrics
        # ----------------------------------------------------

        train_loss = (
            total_loss
            / total_samples
        )

        train_mse = (
            total_squared_error
            / total_samples
        )

        train_mae = (
            total_absolute_error
            / total_samples
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            device=device,
            normalization=normalization,
            batch_preparer=batch_preparer,
        )

        val_mae = val_metrics[
            "mae"
        ]

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if val_mae < best_val_mae:

            best_val_mae = (
                val_mae
            )

            save_checkpoint(
                file_path=best_model_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_mae=best_val_mae,
                config=config,
                scheduler=scheduler,
            )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        if scheduler is not None:

            if isinstance(
                scheduler,
                torch.optim.lr_scheduler
                .ReduceLROnPlateau,
            ):

                scheduler.step(
                    val_mae
                )

            else:

                scheduler.step()

        # ----------------------------------------------------
        # Current LR
        # ----------------------------------------------------

        learning_rate = (
            optimizer
            .param_groups[0][
                "lr"
            ]
        )

        # ----------------------------------------------------
        # Save last checkpoint
        # ----------------------------------------------------

        save_checkpoint(
            file_path=last_model_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_val_mae=best_val_mae,
            config=config,
            scheduler=scheduler,
        )

        # ----------------------------------------------------
        # Log
        # ----------------------------------------------------

        epoch_metrics = {
            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "train_mse":
                train_mse,

            "train_mae":
                train_mae,

            "val_mse":
                val_metrics["mse"],

            "val_rmse":
                val_metrics["rmse"],

            "val_mae":
                val_metrics["mae"],

            "val_relative_mae_percent":
                val_metrics[
                    "relative_mae_percent"
                ],

            "val_r2":
                val_metrics["r2"],

            "learning_rate":
                learning_rate,
        }

        append_metrics(
            metrics_path,
            epoch_metrics,
        )

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Train MAE: "
            f"{train_mae:.4f} | "
            f"Val MAE: "
            f"{val_mae:.4f} | "
            f"Val R²: "
            f"{val_metrics['r2']:.4f} | "
            f"LR: "
            f"{learning_rate:.2e}"
        )

    print()
    print(
        f"Training finished."
    )

    print(
        f"Best validation MAE: "
        f"{best_val_mae:.6f}"
    )