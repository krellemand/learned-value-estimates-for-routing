from __future__ import annotations

import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .state_dataset import PartialTourDataset


class BetaGaussianNLLLoss(nn.Module):
    """Beta-NLL for a model returning (mean, standard deviation)."""

    def __init__(self, beta=0.5, eps=1e-6):
        super().__init__()
        if beta < 0:
            raise ValueError("beta must be non-negative.")
        self.beta = beta
        self.eps = eps

    def forward(self, prediction, target):
        mean, std = prediction
        variance = std.square().clamp_min(self.eps)
        nll = 0.5 * ((target - mean).square() / variance + variance.log())
        return (nll * variance.detach().pow(self.beta)).mean()


def prediction_mean(prediction):
    """Return the predictive mean for scalar or Gaussian model outputs."""
    return prediction[0] if isinstance(prediction, tuple) else prediction


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_dataloaders(
    file_path,
    train_samples,
    batch_size,
    normalization,
    num_workers=4,
):
    train = PartialTourDataset(file_path, range(1000, 1000 + train_samples), normalization)
    val = PartialTourDataset(file_path, range(0, 500), normalization)
    test = PartialTourDataset(file_path, range(500, 1000), normalization)
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs.update(
            persistent_workers=True,
            prefetch_factor=2,
        )
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, **loader_kwargs),
        DataLoader(val, batch_size=batch_size, shuffle=False, **loader_kwargs),
        DataLoader(test, batch_size=batch_size, shuffle=False, **loader_kwargs),
    )


def evaluate_model(model, dataloader, device):
    model.eval()
    errors = []
    targets = []
    with torch.no_grad():
        for batch in dataloader:
            state = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key != "target"
            }
            target = batch["target"].to(device, non_blocking=True)
            errors.append((prediction_mean(model(state)) - target).reshape(-1).cpu())
            targets.append(target.reshape(-1).cpu())
    errors = torch.cat(errors)
    targets = torch.cat(targets)
    mse = errors.pow(2).mean()
    percentage_error = (
        errors.abs() / targets.abs().clamp_min(1e-8) * 100
    ).mean()
    return {
        "mse": float(mse),
        "rmse": float(mse.sqrt()),
        "mae": float(errors.abs().mean()),
        "percentage_error": float(percentage_error),
    }


def save_checkpoint(path, model, optimizer, epoch, best_val_mae):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_mae": best_val_mae,
            "best_metric": "percentage_error",
        },
        path,
    )


def load_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    epochs,
    device,
    experiment_dir,
    start_epoch=1,
    best_val_mae=float("inf"),
):
    os.makedirs(experiment_dir, exist_ok=True)
    path = os.path.join(experiment_dir, "metrics.csv")
    if start_epoch == 1:
        with open(path, "w", newline="") as file:
            csv.writer(file).writerow(
                [
                    "epoch",
                    "train_loss",
                    "train_mae",
                    "train_percentage_error",
                    "val_mse",
                    "val_rmse",
                    "val_mae",
                    "val_percentage_error",
                ]
            )
    criterion = (
        BetaGaussianNLLLoss(beta=model.beta)
        if hasattr(model, "beta")
        else nn.MSELoss()
    )
    print(
        f"Training {len(train_loader.dataset):,} graphs "
        f"({len(train_loader.dataset) * train_loader.dataset.states_per_graph:,} states), "
        f"validating {len(val_loader.dataset):,} graphs on {device}.",
        flush=True,
    )
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        losses, errors, percentage_errors = [], [], []
        total_batches = len(train_loader)
        print(f"Starting epoch {epoch}/{epochs}.", flush=True)
        for batch_number, batch in enumerate(train_loader, start=1):
            state = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key != "target"
            }
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(state)
            mean_prediction = prediction_mean(prediction)
            loss = criterion(prediction, target)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().cpu())
            detached_error = mean_prediction.detach() - target
            errors.append(detached_error.abs().reshape(-1).cpu())
            percentage_errors.append(
                (
                    detached_error.abs()
                    / target.abs().clamp_min(1e-8)
                    * 100
                ).reshape(-1).cpu()
            )
            if batch_number == 1 or batch_number % 100 == 0 or batch_number == total_batches:
                print(
                    f"  batch {batch_number}/{total_batches}",
                    flush=True,
                )
        val = evaluate_model(model, val_loader, device)
        train_percentage_error = float(torch.cat(percentage_errors).mean())
        row = [
            epoch,
            float(torch.stack(losses).mean()),
            float(torch.cat(errors).mean()),
            train_percentage_error,
            val["mse"],
            val["rmse"],
            val["mae"],
            val["percentage_error"],
        ]
        with open(path, "a", newline="") as file:
            csv.writer(file).writerow(row)
        if val["percentage_error"] < best_val_mae:
            best_val_mae = val["percentage_error"]
            save_checkpoint(
                os.path.join(experiment_dir, "best_model.pt"),
                model,
                optimizer,
                epoch,
                best_val_mae,
            )
        save_checkpoint(
            os.path.join(experiment_dir, "last_model.pt"),
            model,
            optimizer,
            epoch,
            best_val_mae,
        )
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Train MAE: {row[2]:.4f} | Val MAE: {row[5]:.4f}",
            f" | Train % off: {row[3]:.2f}% | "
            f"Val % off: {row[7]:.2f}%",
            flush=True,
        )
