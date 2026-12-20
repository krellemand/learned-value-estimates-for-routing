"""Per-state predictions of selected Experiment 2 checkpoints.

Writes one CSV per (run, split) with one row per partial-tour state:
instance index, partial-tour length k (visited cities, 1..N-1), target, and
for each of ``N_DRAWS`` forward passes the predicted mean ``mean_<d>`` and
(Gaussian runs) predicted standard deviation ``std_<d>``. Targets and
predictions are in the run's own units (normalised runs are divided by the
instance's mean off-diagonal cost; see ``state_dataset.py``).

MatNet's initial column embedding (``RandomOneHot`` in rl4co) is drawn at
random on every forward pass, so a single prediction is a random draw. Draw
``d`` uses ``torch.manual_seed(SEED + d)`` on the CPU, which makes the cache
reproducible. Draw 0 corresponds to a single evaluation as logged during
training; averaging the draws is MatNet-style test-time augmentation.

Run from the project root:
    python -m Analysis2.state_predictions            # selected runs
    python -m Analysis2.state_predictions --all      # all 12 runs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .experiment_config import EXPERIMENTS, EXPERIMENT_ROOT
from .experiment_utils import load_checkpoint
from .models import GaussianPartialTourValueCritic, PartialTourValueCritic
from .state_dataset import PartialTourDataset

OUTPUT_DIR = Path(EXPERIMENT_ROOT) / "state_predictions"
N_DRAWS = 16
SEED = 0
SPLITS = {"val": range(0, 500), "test": range(500, 1000)}

# Lowest validation percentage error per model type (Section "Analysis" of
# Experiment 2); selection uses validation data only.
SELECTED_RUNS = (
    "n20_train4000_baseline_none_lr0.0001",
    "n20_train4000_rowcol_none_lr0.0001",
    "n20_train4000_gaussian_rowcol_none_lr0.0001",
)


def _experiment(run_name: str) -> dict:
    for experiment in EXPERIMENTS:
        if experiment["run_name"] == run_name:
            return experiment
    raise ValueError(f"Unknown run: {run_name}")


def predict_run(run_name: str, split: str, n_draws: int = N_DRAWS, batch_size: int = 100) -> pd.DataFrame:
    experiment = _experiment(run_name)
    device = torch.device("cpu")
    gaussian = experiment.get("model_type") == "gaussian"
    model_cls = GaussianPartialTourValueCritic if gaussian else PartialTourValueCritic
    model = model_cls(**experiment["model"]).to(device)
    checkpoint = load_checkpoint(
        Path(EXPERIMENT_ROOT) / run_name / "best_model.pt", model, None, device
    )
    model.eval()
    indices = list(SPLITS[split])
    dataset = PartialTourDataset(experiment["file_path"], indices, experiment["normalization"])
    items = [dataset[i] for i in range(len(dataset))]
    batch_all = {key: torch.stack([item[key] for item in items]) for key in items[0]}
    target = batch_all.pop("target")
    steps = target.shape[1]
    frame = pd.DataFrame({
        "instance": np.repeat(indices, steps),
        "k": np.tile(np.arange(1, steps + 1), len(indices)),
        "target": target.reshape(-1).numpy(),
    })
    with torch.no_grad():
        for draw in range(n_draws):
            torch.manual_seed(SEED + draw)
            means, stds = [], []
            for start in range(0, len(indices), batch_size):
                batch = {key: value[start:start + batch_size] for key, value in batch_all.items()}
                output = model(batch)
                mean, std = output if gaussian else (output, None)
                means.append(mean)
                if std is not None:
                    stds.append(std)
            frame[f"mean_{draw}"] = torch.cat(means).reshape(-1).numpy()
            if stds:
                frame[f"std_{draw}"] = torch.cat(stds).reshape(-1).numpy()
    frame["run_name"] = run_name
    frame["split"] = split
    frame["checkpoint_epoch"] = int(checkpoint["epoch"])
    return frame


def load_predictions(run_name: str, split: str, force: bool = False) -> pd.DataFrame:
    """Return cached predictions, computing them if absent or ``force``."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{run_name}_{split}.csv"
    checkpoint = Path(EXPERIMENT_ROOT) / run_name / "best_model.pt"
    if path.exists() and not force and path.stat().st_mtime >= checkpoint.stat().st_mtime:
        return pd.read_csv(path)
    frame = predict_run(run_name, split)
    frame.to_csv(path, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="all configured runs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runs = [e["run_name"] for e in EXPERIMENTS] if args.all else SELECTED_RUNS
    for run_name in runs:
        for split in SPLITS:
            frame = load_predictions(run_name, split, force=args.force)
            cols = [c for c in frame if c.startswith("mean_")]
            single = frame[cols].sub(frame["target"], axis=0).abs()
            averaged = (frame[cols].mean(axis=1) - frame["target"]).abs()
            pe = single.div(frame["target"], axis=0).mean() * 100
            print(f"{run_name} {split}: single-draw % error {pe.mean():.2f} "
                  f"(sd {pe.std():.2f}), {len(cols)}-draw average "
                  f"{(averaged / frame['target']).mean() * 100:.2f}")


if __name__ == "__main__":
    main()
