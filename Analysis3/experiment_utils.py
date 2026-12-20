from __future__ import annotations

import csv
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from Analysis1.dataset import ATSPDataset


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_experiment_dir(run_name, root_dir):
    path = os.path.join(root_dir, run_name)
    os.makedirs(path, exist_ok=True)
    return path


def save_json(data, file_path):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _flatten(value, prefix=""):
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else key
            out.update(_flatten(item, child))
    else:
        out[prefix] = value
    return out


def check_resume_config(saved_config, current_config):
    saved = _flatten(deepcopy(saved_config))
    current = _flatten(deepcopy(current_config))
    ignore = {"training.epochs"}
    changes = []

    for key in sorted(set(saved) | set(current)):
        if key in ignore:
            continue
        if key not in saved:
            changes.append(f"{key}: added {current[key]!r}")
        elif key not in current:
            changes.append(f"{key}: removed (was {saved[key]!r})")
        elif saved[key] != current[key]:
            changes.append(f"{key}: {saved[key]!r} -> {current[key]!r}")

    if changes:
        raise ValueError(
            "\nExperiment configuration has changed.\n\n"
            "Only 'epochs' may be changed for an existing run_name.\n"
            "Create a new run_name instead.\n\nChanged settings:\n  - "
            + "\n  - ".join(changes)
        )


def create_dataloaders(file_path, train_samples, batch_size, val_samples, test_samples, train_start):
    required = train_start + train_samples
    with h5py.File(file_path, "r") as f:
        available = len(f["cost_matrix"])

    if available < required:
        raise ValueError(
            f"Not enough data: available={available}, required={required}."
        )

    base = ATSPDataset(
        file_path=file_path,
        split="train",
        num_samples=required,
        train_ratio=1.0,
        val_ratio=0.0,
    )

    train = Subset(base, range(train_start, train_start + train_samples))
    val = Subset(base, range(0, val_samples))
    test = Subset(base, range(val_samples, val_samples + test_samples))

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(val, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )


def save_checkpoint(file_path, model, optimizer, epoch, best_val_gap, config):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_gap_percent": best_val_gap,
            "config": config,
        },
        file_path,
    )


def load_checkpoint(file_path, model, optimizer, device):
    checkpoint = torch.load(file_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def append_metrics_csv(file_path, row):
    path = Path(file_path)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
