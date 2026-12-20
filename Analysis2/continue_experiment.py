"""Copy an experiment and continue training from its last checkpoint.

The source run in ``EXPERIMENT_ROOT`` is left unchanged; its checkpoints and
metrics are copied to ``CONTINUED_ROOT/<run name>`` and training continues
there with the configured settings, up to ``--epochs`` in total. Running the
same command again resumes an interrupted continuation. ``--target-root``
writes elsewhere, e.g. to finish an interrupted run without touching an
earlier continuation of the same name in ``CONTINUED_ROOT``.

    python -m Analysis2.continue_experiment --run-name <run> --epochs 3000
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import torch

from .experiment_config import EXPERIMENTS, EXPERIMENT_ROOT
from .run_experiment import run_experiment


SOURCE_RUN = "n20_train4000_rowcol_none_lr0.0001"
CONTINUED_ROOT = "experiments_analysis2_continued"


def check_checkpoint(path: Path, experiment: dict, total_epochs: int) -> None:
    """Refuse a continuation that would not match how the run was trained.

    The optimizer has taken ceil(train_samples / batch_size) steps per epoch,
    so a different batch size, or a checkpoint that is not resumable, is
    caught before any training happens."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("best_metric") != "percentage_error":
        raise ValueError(f"{path} would not be resumed by run_experiment.")
    epoch = int(checkpoint["epoch"])
    if total_epochs <= epoch:
        raise ValueError(f"--epochs must exceed the checkpoint's {epoch} epochs.")
    state = checkpoint["optimizer_state_dict"]["state"]
    steps = int(next(iter(state.values()))["step"])
    batches = math.ceil(experiment["train_samples"] / experiment["batch_size"])
    if steps != batches * epoch:
        raise ValueError(
            f"Batch size {experiment['batch_size']} gives {batches * epoch} optimizer "
            f"steps after epoch {epoch}, but {path} has {steps}."
        )


def create_continued_experiment(total_epochs: int, run_name: str = SOURCE_RUN,
                                target_root: str | None = None) -> dict:
    experiment = next(
        (item.copy() for item in EXPERIMENTS if item["run_name"] == run_name),
        None,
    )
    if experiment is None:
        raise ValueError(f"Source run is not configured: {run_name}")
    source = Path(EXPERIMENT_ROOT) / run_name
    target_root = Path(target_root or CONTINUED_ROOT)
    target = target_root / run_name
    if not (source / "last_model.pt").exists():
        raise FileNotFoundError(f"Source checkpoint not found: {source / 'last_model.pt'}")
    if target.exists():
        if not (target / "last_model.pt").exists():
            raise FileNotFoundError(
                f"Existing target has no last checkpoint: {target / 'last_model.pt'}"
            )
        check_checkpoint(target / "last_model.pt", experiment, total_epochs)
        print(f"Continuing existing run in {target}.", flush=True)
    else:
        check_checkpoint(source / "last_model.pt", experiment, total_epochs)
        target.mkdir(parents=True)
        for filename in ("last_model.pt", "best_model.pt", "metrics.csv"):
            source_file = source / filename
            if source_file.exists():
                shutil.copy2(source_file, target / filename)
        print(f"Created continued run in {target}.", flush=True)

    experiment["epochs"] = total_epochs
    experiment["experiment_root"] = str(target_root)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=SOURCE_RUN)
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--target-root", default=None,
                        help=f"Folder for the continued run (default {CONTINUED_ROOT}).")
    args = parser.parse_args()
    experiment = create_continued_experiment(args.epochs, args.run_name, args.target_root)
    run_experiment(experiment)


if __name__ == "__main__":
    main()
