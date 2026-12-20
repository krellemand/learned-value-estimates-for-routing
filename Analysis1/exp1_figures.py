"""Thesis figures and summary numbers for Experiment 1.

Reads the run folders that ``python -m Analysis1.run_experiment`` writes to
``experiments_analysis1/``. The thesis reports the 48-run grid after 100
epochs: every run is truncated at ``MAX_EPOCH`` (the configured budget is
150 epochs, and some runs were trained for longer), and the second runs of
the four selected configurations (``*_rep2``) are kept out of the grid.
``mean_predictor`` reads ``data/atsp_n20.h5``; ``sixteen_pass_validation``
also needs the run's ``best_model.pt``.

Run from the project root to save the figures and print the tables:

    python -m Analysis1.exp1_figures --output figures/experiment1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment_config import (
    DATASETS,
    EXPERIMENT_ROOT,
    LR_NAMES,
    MODEL_NAMES,
    NORMALIZATION_NAMES,
    REPLICATE_SPLIT,
    SELECTED_CONFIGURATIONS,
    TRAIN_START,
    VAL_SAMPLES,
)
from .vis_utils import (
    load_experiment_results,
    plot_factor_comparison,
    plot_factor_heatmap,
    plot_training_curves,
)

MAX_EPOCH = 100
DATASET = "atsp_n20"
GRID_SIZE = 48
FACTORS = ("normalization", "model_name", "learning_rate", "train_samples")

# Slices of the grid shown in the appendix figures a2-a4.
HEATMAP_SLICE = {"train_samples": 1200, "normalization": "instance_mean"}
TRAIN_SIZE_SLICE = {
    "model_name": "matnet_baseline",
    "normalization": "instance_mean",
    "learning_rate": 1e-4,
}
# Main-text learning curves (a6_pair): best unnormalised and best normalised run.
PAIR_RUNS = {
    "n20_train2000_baseline_raw_lr1e-4": "Baseline, no normalisation, LR $10^{-4}$",
    "n20_train2000_rowcol_norm_lr1e-4": "Row+Col, instance-mean, LR $10^{-4}$",
}
BEST_RUN = "n20_train2000_baseline_raw_lr1e-4"


def load_results(experiment_root=EXPERIMENT_ROOT) -> pd.DataFrame:
    """Every n=20 run that reached ``MAX_EPOCH``, truncated at it."""
    results = load_experiment_results(
        experiment_root, dataset_name=DATASET, max_epoch=MAX_EPOCH
    )
    return results[
        (results["epochs_completed"] == MAX_EPOCH)
        & results["run_name"].str.startswith("n20_train")
    ].reset_index(drop=True)


def load_grid(experiment_root=EXPERIMENT_ROOT) -> pd.DataFrame:
    """The 48-run grid, without the second runs."""
    results = load_results(experiment_root)
    grid = results[~results["run_name"].str.endswith("_rep2")].reset_index(drop=True)
    if len(grid) != GRID_SIZE:
        raise ValueError(f"Expected the {GRID_SIZE}-run grid, found {len(grid)} runs.")
    return grid


def _grid(grid):
    return load_grid() if grid is None else grid


def best_runs(grid=None, n=15) -> pd.DataFrame:
    """The grid ranked by best validation MAE (Overall accuracy)."""
    columns = [
        "run_name", "model_name", "train_samples", "normalization",
        "learning_rate", "best_epoch", "best_val_mae", "val_r2_at_best_mae",
        "best_val_relative_mae_percent",
    ]
    return _grid(grid).sort_values("best_val_mae")[columns].head(n).reset_index(drop=True)


def best_by_train_size(grid=None) -> pd.DataFrame:
    """Best run at each training-set size."""
    grid = _grid(grid)
    best = grid.loc[grid.groupby("train_samples")["best_val_mae"].idxmin()]
    return best[["train_samples", "run_name", "best_val_mae"]].reset_index(drop=True)


def factor_summary(grid=None) -> pd.DataFrame:
    """Best validation MAE per factor level, averaged over the other factors."""
    grid = _grid(grid)
    frames = []
    for factor in FACTORS:
        summary = (
            grid.groupby(factor)
            .agg(
                runs=("run_name", "count"),
                mean_mae=("best_val_mae", "mean"),
                median_mae=("best_val_mae", "median"),
                std_mae=("best_val_mae", "std"),
                mean_r2=("val_r2_at_best_mae", "mean"),
                median_r2=("val_r2_at_best_mae", "median"),
            )
            .sort_values("median_mae")
        )
        frames.append(summary.rename_axis("level").reset_index().assign(factor=factor))
    table = pd.concat(frames, ignore_index=True)
    return table[["factor", "level"] + [c for c in table if c not in ("factor", "level")]]


def _paired(grid, factor, keys, treatment, reference):
    pairs = (
        grid.pivot_table(index=keys, columns=factor, values="best_val_mae", aggfunc="first")
        .dropna()
        .reset_index()
    )
    pairs["mae_difference"] = pairs[treatment] - pairs[reference]
    pairs["winner"] = np.where(pairs["mae_difference"] < 0, treatment, reference)
    return pairs.sort_values("mae_difference").reset_index(drop=True)


def normalisation_pairs(grid=None) -> pd.DataFrame:
    """instance_mean minus none for each matched model, size and learning rate."""
    return _paired(_grid(grid), "normalization",
                   ["model_name", "train_samples", "learning_rate"], "instance_mean", "none")


def architecture_pairs(grid=None) -> pd.DataFrame:
    """Row+Col minus Baseline for each matched size, normalisation and learning rate."""
    return _paired(_grid(grid), "model_name",
                   ["train_samples", "normalization", "learning_rate"],
                   "matnet_row_col", "matnet_baseline")


def plot_normalisation_pairs(grid=None):
    """Figure a1."""
    ordered = normalisation_pairs(grid)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, linewidth=1)
    ax.scatter(np.arange(len(ordered)), ordered["mae_difference"])
    ax.set_xlabel("Matched experiment pair")
    ax.set_ylabel("Normalized MAE - Raw MAE")
    ax.set_title("Effect of instance-mean normalization")
    return fig


def learning_rate_winners(grid=None) -> pd.DataFrame:
    """Best learning rate for each model, training size and normalisation."""
    grid = _grid(grid)
    keys = ["model_name", "train_samples", "normalization"]
    winners = grid.loc[grid.groupby(keys)["best_val_mae"].idxmin()]
    return winners[keys + ["learning_rate", "best_val_mae"]].sort_values(
        ["normalization", "train_samples", "model_name"]).reset_index(drop=True)


def _slice(grid, filters):
    mask = np.ones(len(grid), dtype=bool)
    for column, value in filters.items():
        mask &= grid[column] == value
    return grid[mask]


def learning_rate_slice(grid=None) -> pd.DataFrame:
    """Best validation MAE by learning rate and model for the slice of a2."""
    return _slice(_grid(grid), HEATMAP_SLICE).pivot_table(
        index="learning_rate", columns="model_name", values="best_val_mae", aggfunc="first")


def plot_heatmap(grid=None, metric="best_val_mae"):
    """Figure a2 (``best_val_mae``) or a3 (``val_r2_at_best_mae``)."""
    titles = {
        "best_val_mae": "Best validation MAE",
        "val_r2_at_best_mae": "Validation R² at best-MAE epoch",
    }
    fig, _, _ = plot_factor_heatmap(
        _grid(grid),
        row_factor="model_name",
        col_factor="learning_rate",
        metric=metric,
        dataset_name=DATASET,
        filters=dict(HEATMAP_SLICE),
        title=(
            f"{titles[metric]} — train={HEATMAP_SLICE['train_samples']}, "
            f"normalization={HEATMAP_SLICE['normalization']}"
        ),
    )
    return fig


def training_size_slice(grid=None) -> pd.DataFrame:
    """Best validation MAE by training size, instance-mean, learning rate 1e-4."""
    filters = {key: value for key, value in TRAIN_SIZE_SLICE.items() if key != "model_name"}
    return _slice(_grid(grid), filters).pivot_table(
        index="train_samples", columns="model_name", values="best_val_mae", aggfunc="first")


def plot_training_size(grid=None):
    """Figure a4."""
    fig, _ = plot_factor_comparison(
        _grid(grid),
        factor="train_samples",
        metric="best_val_mae",
        dataset_name=DATASET,
        filters=dict(TRAIN_SIZE_SLICE),
        title=(
            f"Training-size trend — {TRAIN_SIZE_SLICE['model_name']}, "
            f"{TRAIN_SIZE_SLICE['normalization']}, LR={TRAIN_SIZE_SLICE['learning_rate']}"
        ),
    )
    return fig


def best_epoch_summary(grid=None) -> pd.DataFrame:
    """Median best epoch and share of runs whose best epoch is the last one."""
    grid = _grid(grid).assign(
        best_at_last_epoch=lambda frame: frame["best_epoch"] >= frame["epochs_completed"])
    return (
        grid.groupby(["normalization", "learning_rate"])
        .agg(
            runs=("run_name", "count"),
            median_best_epoch=("best_epoch", "median"),
            final_epoch_best_rate=("best_at_last_epoch", "mean"),
        )
        .sort_values("final_epoch_best_rate", ascending=False)
    )


def plot_best_epochs(grid=None):
    """Figure a5."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(_grid(grid)["best_epoch"], bins=np.arange(0.5, MAX_EPOCH + 1.5, 1))
    ax.set_xlabel("Best epoch")
    ax.set_ylabel("Number of experiments")
    ax.set_title("When did experiments reach their best validation MAE?")
    return fig


def plot_best_curves(grid=None, n=5, experiment_root=EXPERIMENT_ROOT):
    """Figures a61-a65: learning curves of the ``n`` best runs, best first."""
    figures = []
    for run_name in _grid(grid).nsmallest(n, "best_val_mae")["run_name"]:
        fig, _ = plot_training_curves(
            run_name, experiment_root=experiment_root, metric="mae", max_epoch=MAX_EPOCH)
        figures.append(fig)
    return figures


def plot_curve_pair(experiment_root=EXPERIMENT_ROOT):
    """Figure a6_pair."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (run_name, title) in zip(axes, PAIR_RUNS.items()):
        plot_training_curves(run_name, experiment_root=experiment_root, metric="mae",
                             max_epoch=MAX_EPOCH, ax=ax, title=title)
    axes[1].set_ylabel("")
    for ax in axes:
        ax.set_ylim(0.05, 0.30)
    fig.tight_layout()
    return fig


def candidates_for_experiment2(grid=None) -> pd.DataFrame:
    """Best run for each model and normalisation."""
    grid = _grid(grid)
    best = grid.loc[grid.groupby(["model_name", "normalization"])["best_val_mae"].idxmin()]
    return best[[
        "run_name", "model_name", "train_samples", "normalization", "learning_rate",
        "best_epoch", "best_val_mae", "val_r2_at_best_mae",
    ]].sort_values("best_val_mae").reset_index(drop=True)


def _selected_run_name(model, normalization, learning_rate, suffix=""):
    return (
        f"n20_train2000_{MODEL_NAMES[model]}_{NORMALIZATION_NAMES[normalization]}_"
        f"lr{LR_NAMES[learning_rate]}{suffix}"
    )


def selected_models(experiment_root=EXPERIMENT_ROOT) -> pd.DataFrame:
    """Run 1 (grid) and run 2 (``*_rep2``) of the four selected configurations,
    sorted by their mean best validation MAE."""
    results = load_results(experiment_root).set_index("run_name")
    rows = []
    for model, normalization, learning_rate in SELECTED_CONFIGURATIONS:
        first = results.loc[_selected_run_name(model, normalization, learning_rate)]
        second = results.loc[_selected_run_name(model, normalization, learning_rate, "_rep2")]
        rows.append({
            "model_name": model,
            "normalization": normalization,
            "learning_rate": learning_rate,
            "run1_mae": first["best_val_mae"],
            "run2_mae": second["best_val_mae"],
            "mean_mae": (first["best_val_mae"] + second["best_val_mae"]) / 2,
            "mean_r2": (first["val_r2_at_best_mae"] + second["val_r2_at_best_mae"]) / 2,
        })
    return pd.DataFrame(rows).sort_values("mean_mae").reset_index(drop=True)


def pooled_run_sd(table=None) -> float:
    """Pooled standard deviation between the two runs of a selected configuration."""
    table = selected_models() if table is None else table
    return float(np.sqrt(((table["run1_mae"] - table["run2_mae"]) ** 2 / 2).mean()))


def _tour_costs(file_path, start, count):
    with h5py.File(file_path, "r") as data:
        return data["step_costs"][start:start + count].astype(np.float64).sum(axis=1)


def mean_predictor(train_samples=2000) -> pd.DataFrame:
    """Validation MAE of a constant predictor that outputs the mean training
    tour cost, on the split of run 1 and on that of run 2."""
    file_path = DATASETS[DATASET]["file_path"]
    splits = {
        "run 1": (0, VAL_SAMPLES, TRAIN_START),
        "run 2": (REPLICATE_SPLIT["val_start"], REPLICATE_SPLIT["val_samples"],
                  REPLICATE_SPLIT["train_start"]),
    }
    rows = []
    for label, (val_start, val_samples, train_start) in splits.items():
        prediction = _tour_costs(file_path, train_start, train_samples).mean()
        targets = _tour_costs(file_path, val_start, val_samples)
        rows.append({"split": label, "val_mae": float(np.abs(targets - prediction).mean())})
    return pd.DataFrame(rows)


def sixteen_pass_validation(run_name=BEST_RUN, n_draws=16, seed=0, batch_size=100,
                            experiment_root=EXPERIMENT_ROOT) -> pd.DataFrame:
    """Validation MAE and R² of one forward pass and of the mean of ``n_draws``
    seeded passes on the CPU.

    MatNet draws its initial column embeddings at random on every forward pass,
    so one prediction is a random draw; Experiment 2 compares 16-pass averages
    (``Analysis2.state_predictions`` uses the same seeds)."""
    import torch

    from .experiment_utils import get_prediction, load_checkpoint, prepare_full_tour_batch
    from .run_experiment import create_model

    run_dir = Path(experiment_root) / run_name
    config = json.loads((run_dir / "config.json").read_text())
    device = torch.device("cpu")
    model = create_model(config["model"]).to(device)
    load_checkpoint(run_dir / "best_model.pt", model, device=device)
    model.eval()
    start, count = config["split"]["val_start"], config["split"]["val_samples"]
    with h5py.File(config["dataset"]["file_path"], "r") as data:
        instances = {
            key: torch.tensor(data[key][start:start + count], dtype=torch.float32)
            for key in ("cost_matrix", "step_costs")
        }
    draws = []
    with torch.no_grad():
        for draw in range(n_draws):
            torch.manual_seed(seed + draw)
            predictions = []
            for first in range(0, count, batch_size):
                batch = {key: value[first:first + batch_size] for key, value in instances.items()}
                prepared = prepare_full_tour_batch(
                    batch, device, normalization=config["training"]["normalization"])
                predictions.append(get_prediction(model, prepared)[1])
            draws.append(torch.cat(predictions).double().numpy())
    targets = instances["step_costs"].double().sum(dim=1).numpy()

    def metrics(prediction):
        residual = targets - prediction
        r2 = 1 - (residual ** 2).sum() / ((targets - targets.mean()) ** 2).sum()
        return {"val_mae": float(np.abs(residual).mean()), "val_r2": float(r2)}

    return pd.DataFrame([
        {"prediction": "one pass", **metrics(draws[0])},
        {"prediction": f"{n_draws}-pass average", **metrics(np.mean(draws, axis=0))},
    ])


def save_figures(output_dir="figures/experiment1", experiment_root=EXPERIMENT_ROOT):
    """Save figures a1-a5, a61-a65 and a6_pair as in the thesis."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grid = load_grid(experiment_root)
    figures = [
        ("a1.png", lambda: plot_normalisation_pairs(grid)),
        ("a2.png", lambda: plot_heatmap(grid, "best_val_mae")),
        ("a3.png", lambda: plot_heatmap(grid, "val_r2_at_best_mae")),
        ("a4.png", lambda: plot_training_size(grid)),
        ("a5.png", lambda: plot_best_epochs(grid)),
        ("a6_pair.png", lambda: plot_curve_pair(experiment_root)),
    ]
    for name, make in figures:
        fig = make()
        fig.savefig(output / name, dpi=300, bbox_inches="tight")
        plt.close(fig)
    for index, fig in enumerate(plot_best_curves(grid, experiment_root=experiment_root), start=1):
        fig.savefig(output / f"a6{index}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="figures/experiment1")
    parser.add_argument("--experiment-root", default=EXPERIMENT_ROOT)
    args = parser.parse_args()
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    grid = load_grid(args.experiment_root)
    selected = selected_models(args.experiment_root)
    tables = {
        "Best runs": best_runs(grid),
        "Best run per training size": best_by_train_size(grid),
        "Factor summary": factor_summary(grid),
        "Normalisation pairs": normalisation_pairs(grid),
        "Architecture pairs": architecture_pairs(grid),
        "Learning-rate winners": learning_rate_winners(grid),
        "Learning-rate slice (a2)": learning_rate_slice(grid),
        "Training-size slice (a4)": training_size_slice(grid),
        "Best epochs": best_epoch_summary(grid),
        "Candidates for Experiment 2": candidates_for_experiment2(grid),
        "Selected configurations, runs 1 and 2": selected,
        "Mean predictor": mean_predictor(),
    }
    for title, table in tables.items():
        print(f"\n{title}\n{table.to_string()}")
    print(f"\nPooled SD between runs: {pooled_run_sd(selected):.4f}")
    checkpoint = Path(args.experiment_root) / BEST_RUN / "best_model.pt"
    if checkpoint.is_file():
        print(f"\n16-pass validation of {BEST_RUN}\n"
              f"{sixteen_pass_validation(experiment_root=args.experiment_root).to_string()}")
    print(f"\nFigures saved to {save_figures(args.output, args.experiment_root)}")


if __name__ == "__main__":
    main()
