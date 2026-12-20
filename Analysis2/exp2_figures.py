"""Thesis figures and summary numbers for Experiment 2.

Used by ``visualization/experiment2.ipynb``. Predictions come from
``Analysis2.state_predictions`` (16 seeded forward passes per state, CPU).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .experiment_config import EXPERIMENT_ROOT
from .state_predictions import SELECTED_RUNS, load_predictions

# Default categorical slots (fixed order) from the dataviz reference palette.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"

# Figures are drawn near their printed size (text width about 6.3 in) so
# that 9 pt labels stay readable in the PDF.
THESIS_RC = {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
             "ytick.labelsize": 8, "legend.fontsize": 8}
plt.rcParams.update(THESIS_RC)
TEXT_SECONDARY = "#6b6b6b"

MODEL_STYLE = {
    "n20_train4000_baseline_none_lr0.0001": ("Baseline", BLUE, "o"),
    "n20_train4000_rowcol_none_lr0.0001": ("Row+Col", ORANGE, "s"),
    "n20_train4000_gaussian_rowcol_none_lr0.0001": ("Gaussian Row+Col", AQUA, "^"),
}
GAUSSIAN_RUN = "n20_train4000_gaussian_rowcol_none_lr0.0001"
CONTINUED_ROOT = "experiments_analysis2_continued"


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


def _mean_columns(frame):
    return [c for c in frame if c.startswith("mean_")]


def error_by_length(split="test") -> pd.DataFrame:
    """Per-k error of one forward pass (averaged over draws) and of the draw average."""
    rows = []
    for run in SELECTED_RUNS:
        f = load_predictions(run, split)
        cols = _mean_columns(f)
        single = f[cols].sub(f["target"], axis=0).abs()
        averaged = (f[cols].mean(axis=1) - f["target"]).abs()
        f = f.assign(
            mae_single=single.mean(axis=1),
            pe_single=single.div(f["target"], axis=0).mean(axis=1) * 100,
            mae_avg=averaged,
            pe_avg=averaged / f["target"] * 100,
            bias_avg=f[cols].mean(axis=1) - f["target"],
        )
        g = f.groupby("k")[["mae_single", "pe_single", "mae_avg", "pe_avg", "bias_avg"]].mean()
        g["target_mean"] = f.groupby("k")["target"].mean()
        g["run_name"] = run
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


def plot_partial_tour_accuracy(split="test", show_single=False):
    """Error of the 16-pass averaged prediction; optionally also one pass."""
    data = error_by_length(split)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for run, (label, color, marker) in MODEL_STYLE.items():
        g = data[data["run_name"] == run]
        for ax, metric in zip(axes, ("pe", "mae")):
            ax.plot(g["k"], g[f"{metric}_avg"], color=color, marker=marker,
                    markersize=3.5, linewidth=1.6, label=label if not show_single
                    else f"{label}, 16-pass average")
            if show_single:
                ax.plot(g["k"], g[f"{metric}_single"], color=color, marker=marker,
                        markersize=4.5, linewidth=1.5, linestyle="--",
                        markerfacecolor="white", label=f"{label}, one pass")
    axes[0].set(xlabel="Visited cities $k$", ylabel="Test percentage error (%)")
    axes[1].set(xlabel="Visited cities $k$", ylabel="Test MAE")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xticks([1, 5, 10, 15, 19])
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.16 if show_single else 0.09, 1, 1))
    return fig, data


def _best_trajectory(metrics: pd.DataFrame) -> pd.DataFrame:
    """One consistent trajectory through a metrics.csv that holds resumed or
    concurrently written runs (repeated epochs): the chain of consecutive
    epochs containing the best validation row, preceded by the earlier
    epochs of the first chain."""
    chains = []
    for i, epoch in enumerate(metrics["epoch"]):
        candidates = [c for c in chains if metrics["epoch"].iloc[c[-1]] == epoch - 1]
        if candidates:
            candidates[-1].append(i)
        else:
            chains.append([i])
    best = int(np.argmin(metrics["val_percentage_error"].to_numpy()))
    chain = next(c for c in chains if best in c)
    epoch_of = metrics["epoch"].to_numpy()
    first_epoch = epoch_of[chain[0]]
    rows = [i for i in chains[0] if epoch_of[i] < first_epoch] + chain
    # Follow a resumed continuation after the best chain ends.
    while True:
        last = epoch_of[rows[-1]]
        nexts = [c for c in chains if any(epoch_of[i] == last + 1 for i in c) and c[0] > rows[-1]]
        if not nexts:
            break
        rows += [i for i in max(nexts, key=len) if epoch_of[i] > last]
    return metrics.iloc[rows].reset_index(drop=True)


def _validation_metrics_path(root, continued_root, run_name):
    """A normalised run continued to 3,000 epochs (``Analysis2.continue_experiment``)
    is read from ``continued_root``. Unnormalised runs always come from ``root``:
    the continued folder also holds a 4,000-epoch continuation of Row+Col,
    none, which is not the run reported in the thesis table."""
    if continued_root is not None and "instance_mean" in run_name:
        path = Path(continued_root) / run_name / "metrics.csv"
        if path.exists():
            return path
    return Path(root) / run_name / "metrics.csv"


def plot_validation_curves(root=EXPERIMENT_ROOT, train_size=4000, window=25,
                           continued_root=CONTINUED_ROOT):
    """Validation curves of the four deterministic runs at one training size.
    Each configuration has its own colour and marker; normalised runs are dashed.
    A dotted line marks epoch 1,000 when a normalised run stops there."""
    configs = [
        ("baseline_none_lr0.0001", "Baseline, none", BLUE, "-", "o"),
        ("rowcol_none_lr0.0001", "Row+Col, none", ORANGE, "-", "s"),
        ("baseline_instance_mean_lr3e-05", "Baseline, instance mean", AQUA, "--", "^"),
        ("rowcol_instance_mean_lr0.0001", "Row+Col, instance mean", YELLOW, "--", "D"),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    budget_line = False
    for suffix, label, color, style, marker in configs:
        run_name = f"n20_train{train_size}_{suffix}"
        metrics = pd.read_csv(_validation_metrics_path(root, continued_root, run_name))
        run = _best_trajectory(metrics)
        if run["epoch"].max() < metrics["epoch"].max():
            # Two processes wrote this log at once (Baseline, none, 4,000
            # instances: identical to epoch 1,090, then interleaved to 2,701
            # and 3,000). Rows of the same epoch cannot be told apart, so the
            # curve averages them; the logged minimum is one of these rows.
            run = (metrics.drop_duplicates().groupby("epoch", as_index=False)
                   .mean(numeric_only=True))
            best_row = metrics.loc[metrics["val_percentage_error"].idxmin()]
        else:
            best_row = None
        if "instance_mean" in suffix and run["epoch"].max() <= 1000:
            budget_line = True
        smooth = run["val_percentage_error"].rolling(window, center=True, min_periods=1).median()
        ax.plot(run["epoch"], smooth, color=color, linestyle=style, linewidth=1.6,
                marker=marker, markevery=250, markersize=4.5, label=label)
        if best_row is None:
            best_row = run.loc[run["val_percentage_error"].idxmin()]
        ax.plot(best_row["epoch"], best_row["val_percentage_error"], marker=marker,
                markersize=7, color=color, markeredgecolor="black", markeredgewidth=0.8,
                linestyle="none")
    if budget_line:
        ax.axvline(1000, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    ax.set(xlabel="Epoch", ylabel="Validation percentage error (%)",
           ylim=(4, 16), xlim=(0, 3000))
    _style(ax)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def gaussian_calibration(split="test", num_bins=10, averaged=True):
    """Calibration of sigma. ``averaged``: per state, the mean of the 16 pass
    means and the root-mean-square of the 16 sigmas (the thesis default).
    Otherwise every pass is pooled as its own (residual, sigma) pair."""
    f = load_predictions(GAUSSIAN_RUN, split)
    draws = len(_mean_columns(f))
    std_cols = [f"std_{d}" for d in range(draws)]
    pooled = pd.DataFrame({
        "k": f["k"], "instance": f["instance"],
        "residual": f["target"] - f[_mean_columns(f)].mean(axis=1),
        "sigma": np.sqrt((f[std_cols] ** 2).mean(axis=1)),
    }) if averaged else pd.concat([
        pd.DataFrame({
            "k": f["k"], "instance": f["instance"],
            "residual": f["target"] - f[f"mean_{d}"], "sigma": f[f"std_{d}"],
        })
        for d in range(draws)
    ], ignore_index=True)
    z = pooled["residual"] / pooled["sigma"]
    within_k = [spearmanr(g["residual"].abs(), g["sigma"])[0] for _, g in pooled.groupby("k")]
    averaged_mean = f[_mean_columns(f)].mean(axis=1)
    draw_sd = f[_mean_columns(f)].std(axis=1)
    summary = {
        "split": split,
        "z_sd": float(z.std()),
        "coverage_1sigma": float((z.abs() < 1).mean()),
        "coverage_1.96sigma": float((z.abs() < 1.96).mean()),
        "spearman_abs_residual_sigma": float(spearmanr(pooled["residual"].abs(), pooled["sigma"])[0]),
        "median_within_k_spearman": float(np.median(within_k)),
        "mean_sigma": float(pooled["sigma"].mean()),
        "mean_draw_sd": float(draw_sd.mean()),
        "spearman_abs_avg_residual_draw_sd": float(
            spearmanr((f["target"] - averaged_mean).abs(), draw_sd)[0]),
    }
    pooled["bin"] = pd.qcut(pooled["sigma"], num_bins, labels=False)
    bins = pooled.groupby("bin").agg(
        sigma=("sigma", "mean"),
        rmse=("residual", lambda r: float(np.sqrt((r ** 2).mean()))),
    )
    by_k = pooled.groupby("k").agg(
        sigma=("sigma", "mean"),
        rmse=("residual", lambda r: float(np.sqrt((r ** 2).mean()))),
    )
    return summary, bins, by_k


def plot_gaussian_calibration(split="test", averaged=True):
    summary, bins, by_k = gaussian_calibration(split, averaged=averaged)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    ax = axes[0]
    lim = (0, max(bins["sigma"].max(), bins["rmse"].max()) * 1.1)
    ax.plot(lim, lim, color=TEXT_SECONDARY, linewidth=1, linestyle=":", label="Perfect calibration")
    ax.plot(bins["sigma"], bins["rmse"], color=AQUA, marker="o", markersize=4.5, linewidth=1.6,
            label="Deciles of predicted $\\sigma$")
    ax.set(xlim=lim, ylim=lim, xlabel="Mean predicted $\\sigma$ in decile",
           ylabel="RMSE of the mean in decile")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    ax.plot(by_k.index, by_k["sigma"], color=AQUA, marker="o", markersize=5, linewidth=2,
            label="Mean predicted $\\sigma$")
    ax.plot(by_k.index, by_k["rmse"], color=TEXT_SECONDARY, marker="s", markersize=5,
            linewidth=1.5, linestyle="--", markerfacecolor="white", label="RMSE of the mean")
    ax.set(xlabel="Visited cities $k$", ylabel="Remaining-cost scale", ylim=(0, None))
    ax.set_xticks([1, 5, 10, 15, 19])
    ax.legend(frameon=False, loc="lower left")
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    return fig, summary
