from __future__ import annotations

import argparse
import os

import torch

from .experiment_config import EXPERIMENTS, EXPERIMENT_ROOT
from .experiment_utils import (
    create_dataloaders,
    evaluate_model,
    get_device,
    load_checkpoint,
    set_seed,
    train_model,
)
from .models import GaussianPartialTourValueCritic, PartialTourValueCritic


def run_experiment(experiment, run_test=False):
    set_seed(experiment["seed"])
    device = get_device()
    print(
        f"Starting {experiment['run_name']} on {device} "
        f"(train instances: {experiment['train_samples']}, "
        f"epochs: {experiment['epochs']}).",
        flush=True,
    )
    experiment_root = experiment.get("experiment_root", EXPERIMENT_ROOT)
    directory = os.path.join(experiment_root, experiment["run_name"])
    train, val, test = create_dataloaders(
        experiment["file_path"], experiment["train_samples"],
        experiment["batch_size"], experiment["normalization"],
        num_workers=experiment.get("num_workers", 4),
    )
    model_type = experiment.get("model_type", "deterministic")
    if model_type == "gaussian":
        model = GaussianPartialTourValueCritic(**experiment["model"]).to(device)
        model.beta = experiment.get("beta", 0.5)
    elif model_type == "deterministic":
        model = PartialTourValueCritic(**experiment["model"]).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")
    optimizer = torch.optim.Adam(model.parameters(), lr=experiment["learning_rate"])
    last_path = os.path.join(directory, "last_model.pt")
    start_epoch = 1
    best_val_mae = float("inf")
    if os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("best_metric") == "percentage_error":
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_val_mae = float(checkpoint.get("best_val_mae", float("inf")))
            print(
                f"Resuming after epoch {start_epoch - 1}; "
                f"best validation % off: {best_val_mae:.2f}%.",
                flush=True,
            )
        else:
            print(
                "Existing checkpoint uses the previous MAE metric; "
                "starting a fresh run with percentage-error tracking.",
                flush=True,
            )
    else:
        print("Model initialized; beginning training.", flush=True)
    if start_epoch <= experiment["epochs"]:
        train_model(
            model, train, val, optimizer, experiment["epochs"], device,
            directory, start_epoch=start_epoch, best_val_mae=best_val_mae,
        )
    if run_test:
        best_path = os.path.join(directory, "best_model.pt")
        if not os.path.exists(best_path):
            raise FileNotFoundError(f"Best checkpoint not found: {best_path}")
        load_checkpoint(best_path, model, None, device)
        print("Best-checkpoint test metrics:", evaluate_model(model, test, device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    selected = [item for item in EXPERIMENTS if args.run_name is None or item["run_name"] == args.run_name]
    if not selected:
        raise ValueError(f"Unknown run name: {args.run_name!r}")
    for experiment in selected:
        run_experiment(experiment, run_test=args.test)


if __name__ == "__main__":
    main()
