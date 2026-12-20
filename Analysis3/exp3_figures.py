"""Thesis figures and summary numbers for Experiment 3.

Used by ``visualization/experiment3.ipynb``. Training curves come from the
``metrics.csv`` of each run, the batching figure from ``analysis3_speed/``
and the held-out figures from ``Analysis3.exp3_evaluation`` (cached under
``experiments_analysis3_value/exp3_eval/``).
"""

from __future__ import annotations

import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .experiment_config import EXPERIMENT_ROOT

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd0"
TEXT_SECONDARY = "#6b6b6b"
ZERO_GREY = "#a8a8a8"
THESIS_RC = {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
             "ytick.labelsize": 8, "legend.fontsize": 8}
plt.rcParams.update(THESIS_RC)

EVAL_DIR = Path(EXPERIMENT_ROOT) / "exp3_eval"
WARMUP_EPOCHS = 10

# run -> (label, colour, marker, epoch offset of its first epoch)
# The two continuations start from the best Exp-2-initialised checkpoint
# (epoch 75), so they are drawn from search-training epoch 75 onwards.
RUNS = {
    "n20_gaussian_rowcol_scratch": ("From scratch (no labels)", PURPLE, "o", 0),
    "n20_gaussian_rowcol_pretrained_v2": ("Initialised from Exp. 2", BLUE, "s", 0),
    "n20_gaussian_rowcol_best_pretrained_24h_batch8": ("Continued, batch 8", YELLOW, "v", 75),
    "n20_gaussian_rowcol_best_pretrained_24h_batch32": ("Continued, batch 32", ORANGE, "^", 75),
}
EVAL_LABELS = {
    "nearest_neighbour": ("Nearest\nneighbour", TEXT_SECONDARY),
    "exp2_supervised": ("Exp. 2 model\n(no search\ntraining)", AQUA),
    "zero_critic": ("Zero critic\n(no learned\nvalues)", ZERO_GREY),
    "scratch": ("From\nscratch", PURPLE),
    "pretrained_v2": ("Initialised\nfrom Exp. 2", BLUE),
    "continued_batch8": ("Continued,\nbatch 8", YELLOW),
    "continued_batch32": ("Continued,\nbatch 32", ORANGE),
}


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


def load_metrics(run):
    return pd.read_csv(Path(EXPERIMENT_ROOT) / run / "metrics.csv")


def training_summary() -> pd.DataFrame:
    rows = []
    for run, (label, *_rest, offset) in RUNS.items():
        m = load_metrics(run)
        v = m.dropna(subset=["val_mean_gap_percent"])
        best = v.loc[v.val_mean_gap_percent.idxmin()]
        rows.append({
            "run": label, "epochs": int(m.epoch.max()), "start_epoch": offset,
            "first_val_gap": v.val_mean_gap_percent.iloc[0],
            "best_val_gap": best.val_mean_gap_percent, "best_epoch": int(best.epoch),
            "best_val_cost": best.val_mean_cost,
            "min_train_nll": m.train_gaussian_nll.min(),
            "hours": m["epoch_total_seconds"].sum() / 3600 if "epoch_total_seconds" in m else np.nan,
            "search_share": (m["epoch_search_seconds"].sum() / m["epoch_total_seconds"].sum()
                             if "epoch_total_seconds" in m else np.nan),
        })
    return pd.DataFrame(rows)


def plot_training_curves():
    """Validation search gap and training NLL on a common search-training axis."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0))
    for run, (label, color, marker, offset) in RUNS.items():
        m = load_metrics(run)
        v = m.dropna(subset=["val_mean_gap_percent"])
        axes[0].plot(v.epoch + offset, v.val_mean_gap_percent, color=color, marker=marker,
                     markersize=3, linewidth=1.4, label=label)
        axes[1].plot(m.epoch + offset, m.train_gaussian_nll, color=color, linewidth=1.2,
                     label=label)
        best = v.loc[v.val_mean_gap_percent.idxmin()]
        axes[0].plot(best.epoch + offset, best.val_mean_gap_percent, marker="D", markersize=6,
                     color=color, markeredgecolor="black", markeredgewidth=0.8, linestyle="none")
    for ax in axes:
        # Warm-up (rollouts from the root only) of the first runs and of the
        # continuations, which restart the 10-epoch warm-up.
        ax.axvspan(0, WARMUP_EPOCHS, color=TEXT_SECONDARY, alpha=0.12, linewidth=0)
        ax.axvspan(75, 75 + WARMUP_EPOCHS, color=TEXT_SECONDARY, alpha=0.12, linewidth=0)
        ax.set_xlabel("Search-training epoch")
        _style(ax)
    axes[0].set_title("(a) Validation search gap", fontsize=9)
    axes[1].set_title("(b) Training loss", fontsize=9)
    axes[0].set_ylabel("Validation gap to reference (%)")
    axes[1].set_ylabel("Training Gaussian NLL")
    axes[1].set_ylim(-0.7, 1.6)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    return fig


def batching_summary() -> pd.DataFrame:
    rows = []
    for f in glob.glob("analysis3_speed/batch_*/repeat_*/epoch_metrics.csv"):
        d = pd.read_csv(f)
        _, graph, _, partial = Path(f).parts[1].split("_")
        d["graph_batch"], d["partial_batch"] = int(graph), partial
        rows.append(d)
    d = pd.concat(rows)
    g = d.groupby(["graph_batch", "partial_batch"])
    out = g[["epoch_search_seconds", "epoch_training_seconds", "epoch_total_seconds"]].agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    out["optimizer_steps"] = np.ceil(2000 / out.index.get_level_values(0).values).astype(int)
    return out.reset_index()


def plot_batching():
    s = batching_summary()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw={"width_ratios": [1, 1.15]})
    a = s[s.partial_batch == "all"].sort_values("graph_batch")
    x = np.arange(len(a))
    other = a.epoch_total_seconds_mean - a.epoch_search_seconds_mean - a.epoch_training_seconds_mean
    axes[0].bar(x, a.epoch_search_seconds_mean, color=BLUE, width=0.6, label="Tree search")
    axes[0].bar(x, a.epoch_training_seconds_mean, bottom=a.epoch_search_seconds_mean,
                color=ORANGE, width=0.6, label="Gradient step")
    axes[0].bar(x, other, bottom=a.epoch_search_seconds_mean + a.epoch_training_seconds_mean,
                color=TEXT_SECONDARY, width=0.6, label="Other")
    for xi, (_, r) in zip(x, a.iterrows()):
        axes[0].text(xi, r.epoch_total_seconds_mean + 12, f"{r.epoch_total_seconds_mean:.0f} s",
                     ha="center", fontsize=7.5)
    axes[0].set_xticks(x, [str(b) for b in a.graph_batch])
    axes[0].set_xlabel("Graph batch size")
    axes[0].set_ylabel("Mean epoch time (s)")
    axes[0].set_ylim(0, 820)
    axes[0].legend(frameon=False, loc="lower right", fontsize=7)

    order = ["64", "256", "all"]
    colors = {"64": AQUA, "256": YELLOW, "all": ORANGE}
    width = 0.26
    for i, p in enumerate(order):
        b = s[s.partial_batch == p].sort_values("graph_batch")
        axes[1].bar(np.arange(3) + (i - 1) * width, b.epoch_training_seconds_mean, width,
                    yerr=b.epoch_training_seconds_std, color=colors[p], capsize=2,
                    label=f"{p} states per pass" if p != "all" else "all states in one pass")
    axes[1].set_yscale("log")
    axes[1].set_xticks(np.arange(3), ["1", "8", "32"])
    axes[1].set_xlabel("Graph batch size")
    axes[1].set_ylabel("Gradient-step time per epoch (s)")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    return fig


def load_test_search() -> pd.DataFrame:
    return pd.read_csv(EVAL_DIR / "test_search.csv")


def test_search_summary() -> pd.DataFrame:
    d = load_test_search()
    rows = []
    for label, g in d.groupby("label", sort=False):
        rows.append({"label": label, "mean_cost": g.cost.mean(),
                     "mean_gap": g.gap_percent.mean(), "median_gap": g.gap_percent.median(),
                     "aggregate_gap": (g.cost.sum() / g.reference.sum() - 1) * 100,
                     "at_or_below_reference_pct": (g.gap_percent <= 1e-6).mean() * 100,
                     "unique_tours": g.get("unique_tours", pd.Series(dtype=float)).mean(),
                     "checkpoint_epoch": g.get("checkpoint_epoch", pd.Series(dtype=float)).max()})
    return pd.DataFrame(rows)


def plot_test_search():
    d = load_test_search()
    labels = [l for l in EVAL_LABELS if l in set(d.label)]
    fig, ax = plt.subplots(figsize=(7, 2.9))
    rng = np.random.default_rng(0)
    for i, label in enumerate(labels):
        g = d[d.label == label].gap_percent.values
        name, color = EVAL_LABELS[label]
        ax.boxplot(g, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": color, "alpha": 0.35, "edgecolor": color},
                   medianprops={"color": color, "linewidth": 1.5},
                   whiskerprops={"color": color}, capprops={"color": color})
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(g)), g, s=3, color=color, alpha=0.35,
                   linewidths=0)
        ax.plot(i, g.mean(), marker="D", color="black", markersize=4)
        ax.text(i + 0.3, g.mean(), f"{g.mean():.1f}%", fontsize=7.5, va="center")
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    ax.set_xticks(range(len(labels)), [EVAL_LABELS[l][0] for l in labels])
    ax.set_ylabel("Test gap to reference (%)")
    _style(ax)
    fig.tight_layout()
    return fig


def load_test_states() -> pd.DataFrame:
    s = pd.read_csv(EVAL_DIR / "test_state_predictions.csv")
    s["prediction"] = s.filter(regex=r"^mean_").mean(axis=1)
    s["sigma"] = s.filter(regex=r"^std_").mean(axis=1)
    s["signed_pe"] = (s.prediction - s.target) / s.target * 100
    return s


def state_summary() -> pd.DataFrame:
    s = load_test_states()
    rank = (s.groupby(["label", "k"]).apply(
        lambda g: g.prediction.corr(g.target, method="spearman"), include_groups=False)
        .groupby("label").mean())
    out = s.groupby("label", sort=False).agg(
        abs_pe=("signed_pe", lambda x: x.abs().mean()), signed_pe=("signed_pe", "mean"),
        sigma=("sigma", "mean"))
    out["within_k_spearman"] = rank
    return out


def plot_state_bias():
    s = load_test_states()
    show = ["exp2_supervised", "scratch", "pretrained_v2", "continued_batch32"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    markers = {"exp2_supervised": "o", "scratch": "o", "pretrained_v2": "s",
               "continued_batch32": "^"}
    for label in show:
        g = s[s.label == label]
        name, color = EVAL_LABELS[label]
        name = name.replace("\n", " ")
        by_k = g.groupby("k").signed_pe.mean()
        axes[0].plot(by_k.index, by_k.values, color=color, marker=markers[label], markersize=3,
                     linewidth=1.5, label=name)
        rank = g.groupby("k").apply(lambda x: x.prediction.corr(x.target, method="spearman"),
                                    include_groups=False)
        axes[1].plot(rank.index, rank.values, color=color, marker=markers[label], markersize=3,
                     linewidth=1.5, label=name)
    axes[0].axhline(0, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    axes[0].set_ylabel("Mean signed error (%)")
    axes[0].set_ylim(-10, 165)
    axes[1].set_ylabel("Spearman correlation within $k$")
    axes[1].set_ylim(0.7, 1.0)
    for ax in axes:
        ax.set_xlabel("Visited cities $k$")
        ax.set_xticks([1, 5, 10, 15, 19])
        _style(ax)
    axes[0].legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    return fig
