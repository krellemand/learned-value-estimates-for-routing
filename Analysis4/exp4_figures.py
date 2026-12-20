"""Thesis figures and summary numbers for Experiment 4.

Used by ``visualization/experiment4.ipynb``. Training data come
from the logs of the two training runs; the held-out ablations and the
per-training-instance 2-opt reference from ``Analysis4.exp4_evaluation``
(cached under ``experiment4_eval/``).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd0"
GREY, TEXT_SECONDARY = "#9a9a9a", "#6b6b6b"
THESIS_RC = {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
             "ytick.labelsize": 8, "legend.fontsize": 8}
plt.rcParams.update(THESIS_RC)

OVERNIGHT = Path("experiment4_overnight_20261209_214456")
CONTINUED = Path("experiment4_continued_20261211_084005")
EVAL_DIR = Path("experiment4_eval")
VROOM_EVAL = Path("Analysis4/data/samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json")
OVERNIGHT_COUNT = 103

# The untrained critic (cached as ``untrained*.jsonl``) is left out of the thesis
# figures at the author's request (2026-12-20); the summaries still report it.
METHODS = {  # key -> (label, colour); the initial routes are in the table only
    "trained": ("Trained\ncritic", BLUE),
    "two_opt": ("2-opt", AQUA),
    "exact": ("Exact\n(Held–Karp)", YELLOW),
    "vroom5": ("VROOM\nlevel 5", ORANGE),
}
CONCURRENT = {"two_opt", "exact"}  # timed with other processes running


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


def _jsonl(path):
    return [json.loads(line) for line in Path(path).open()]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def load_training() -> pd.DataFrame:
    """Per-instance training log of both runs with the 2-opt reference."""
    ref = pd.DataFrame(_jsonl(EVAL_DIR / "training_reference.jsonl"))
    ref = ref.sort_values("cumulative").reset_index(drop=True)
    ref["gap_to_two_opt"] = 100 * (ref.model_cost / ref.two_opt_cost - 1)
    ref["initial_gap_to_two_opt"] = 100 * (ref.initial_cost / ref.two_opt_cost - 1)
    return ref


def load_validation() -> pd.DataFrame:
    rows = []
    for run, offset in ((OVERNIGHT, 0), (CONTINUED, OVERNIGHT_COUNT)):
        for r in _jsonl(run / "validation.jsonl"):
            rows.append({"run": run.name, "cumulative": offset + r["completed_instance"],
                         "mean_cost": r["mean_cost"],
                         "gap_vroom1": r["value_gap_percent_by_vroom_level"]["1"]})
    return pd.DataFrame(rows)


def training_summary() -> dict:
    t = load_training()
    v = load_validation()
    first, last = t.head(20), t.tail(20)
    return {
        "instances": len(t),
        "nll_first20": first.mean_loss.mean(), "nll_last20": last.mean_loss.mean(),
        "gap2opt_first20": first.gap_to_two_opt.mean(),
        "gap2opt_last20": last.gap_to_two_opt.mean(),
        "gap2opt_all": t.gap_to_two_opt.mean(),
        "model_worse_than_2opt": int((t.gap_to_two_opt > 1e-9).sum()),
        "model_better_than_2opt": int((t.gap_to_two_opt < -1e-9).sum()),
        "spearman_gap_vs_instance": t.gap_to_two_opt.rank().corr(t.cumulative.rank()),
        "model_seconds_mean": t.model_seconds.mean(),
        "two_opt_seconds_mean": t.two_opt_seconds.mean(),
        "val_first_cost": v.mean_cost.iloc[0], "val_best_cost": v.mean_cost.min(),
        "val_best_at": int(v.cumulative[v.mean_cost.idxmin()]),
        "val_last_cost": v.mean_cost.iloc[-1],
        "val_gap1_range": (v.gap_vroom1.min(), v.gap_vroom1.max()),
        "validations": len(v),
    }


def plot_training():
    t = load_training()
    v = load_validation()
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1.1, 0.8]})
    roll = dict(window=10, min_periods=1)

    ax = axes[0]
    ax.plot(t.cumulative, t.mean_loss, color=BLUE, alpha=0.35, lw=0.8,
            label="Per instance")
    ax.plot(t.cumulative, t.mean_loss.rolling(**roll).mean(), color=BLUE, lw=1.8,
            label="10-instance rolling mean")
    ax.set_ylabel("Gaussian NLL")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(a) Training loss on the best observed remaining costs",
                 loc="left", fontsize=9)

    ax = axes[1]
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.plot(t.cumulative, t.gap_to_two_opt, ".", color=BLUE, alpha=0.45, ms=4,
            label="Per instance")
    ax.plot(t.cumulative, t.gap_to_two_opt.rolling(**roll).mean(), color=BLUE, lw=1.8,
            label="10-instance rolling mean")
    ax.set_ylabel("Gap to 2-opt\nvariant (%)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("(b) Cost of the training solution relative to the 2-opt variant "
                 "on the same instance", loc="left", fontsize=9)

    ax = axes[2]
    ax.plot(v.cumulative, v.gap_vroom1, "o-", color=ORANGE, ms=3.5, lw=1.2)
    best = v.mean_cost.idxmin()
    ax.plot(v.cumulative[best], v.gap_vroom1[best], "o", ms=8, mfc="none",
            mec="black", label="Selected checkpoint")
    ax.set_ylabel("Validation gap to\nVROOM level 1 (%)")
    ax.set_xlabel("Training instance (both runs)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(c) Mean gap on the four validation instances",
                 loc="left", fontsize=9)

    for ax in axes:
        ax.axvline(OVERNIGHT_COUNT + 0.5, color=TEXT_SECONDARY, ls=":", lw=1)
        _style(ax)
    axes[0].text(OVERNIGHT_COUNT + 2, axes[0].get_ylim()[1] * 0.92,
                 "continuation", color=TEXT_SECONDARY, fontsize=7.5)
    fig.align_ylabels(axes)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Held-out evaluation
# --------------------------------------------------------------------------

def load_evaluation() -> pd.DataFrame:
    """One row per (instance, method) with cost, time and gaps to VROOM."""
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    trained = {r["index"]: r for r in _jsonl(CONTINUED / "evaluation.jsonl")}
    post = {r["index"]: r for r in _jsonl(EVAL_DIR / "posthoc.jsonl")}
    ablations = {}
    for method in ("untrained", "two_opt", "exact"):
        for path in EVAL_DIR.glob(f"{method}*.jsonl"):
            for r in _jsonl(path):
                ablations[(method, r["index"])] = r
    rows = []
    for i in range(len(vroom)):
        v1 = vroom[i]["levels"]["1"]
        v5 = vroom[i]["levels"]["5"]
        entries = {
            "initial": (post[i]["initial_cost"], np.nan),
            "trained": (trained[i]["cost"], trained[i]["seconds"]),
            "vroom1": (v1["cost"], v1["seconds"]),
            "vroom5": (v5["cost"], v5["seconds"]),
        }
        for method in ("untrained", "two_opt", "exact"):
            r = ablations.get((method, i))
            if r is not None:
                entries[method] = (r["cost"], r["seconds"])
        for method, (cost, seconds) in entries.items():
            rows.append({"index": i, "method": method, "cost": cost, "seconds": seconds,
                         "gap_vroom1": 100 * (cost / v1["cost"] - 1),
                         "gap_vroom5": 100 * (cost / v5["cost"] - 1)})
    return pd.DataFrame(rows)


def evaluation_summary() -> pd.DataFrame:
    df = load_evaluation()
    trained = df[df.method == "trained"].set_index("index").cost
    out = []
    order = ["initial", "untrained", "trained", "two_opt", "exact", "vroom1", "vroom5"]
    for method in order:
        d = df[df.method == method].set_index("index")
        if d.empty:
            continue
        diff = d.cost - trained.loc[d.index]
        out.append({
            "method": method, "n": len(d), "mean_cost": d.cost.mean(),
            "gap_vroom1": d.gap_vroom1.mean(), "gap_vroom5": d.gap_vroom5.mean(),
            "better_than_vroom1": int((d.gap_vroom1 < -1e-9).sum()),
            "better_than_trained": int((diff < -1e-9).sum()),
            "worse_than_trained": int((diff > 1e-9).sum()),
            "seconds_mean": d.seconds.mean(),
        })
    return pd.DataFrame(out)


def paired_tests() -> pd.DataFrame:
    """Wilcoxon signed-rank tests of each method against the trained critic."""
    from scipy.stats import wilcoxon

    df = load_evaluation().pivot(index="index", columns="method", values="cost")
    rows = []
    for method in ("untrained", "two_opt", "exact"):
        if method not in df or df[method].isna().any():
            continue
        diff = df[method] - df["trained"]
        rows.append({"method": method, "mean_diff": diff.mean(),
                     "p_wilcoxon": wilcoxon(df[method], df["trained"]).pvalue})
    return pd.DataFrame(rows)


def posthoc_summary() -> dict:
    p = pd.DataFrame(_jsonl(EVAL_DIR / "posthoc.jsonl"))
    gap = lambda a, b: (100 * (p[a] / p[b] - 1)).mean()  # noqa: E731
    return {
        "trained_gap_vroom1": gap("trained_cost", "vroom1_cost"),
        "trained_resequenced_gap_vroom1": gap("trained_resequenced_cost", "vroom1_cost"),
        "resequencing_gain_percent": -gap("trained_resequenced_cost", "trained_cost"),
        "vroom1_resequencing_gain_percent": -gap("vroom1_resequenced_cost", "vroom1_cost"),
        "vroom5_resequencing_gain_percent": -gap("vroom5_resequenced_cost", "vroom5_cost"),
        "vroom1_from_trained_gap_vroom1": gap("vroom1_from_trained_cost", "vroom1_cost"),
        "vroom5_from_trained_gap_vroom5": gap("vroom5_from_trained_cost", "vroom5_cost"),
        "vroom1_from_trained_cheaper": int((p.vroom1_from_trained_cost < p.vroom1_cost - 1e-9).sum()),
        "vroom5_from_trained_cheaper": int((p.vroom5_from_trained_cost < p.vroom5_cost - 1e-9).sum()),
    }


def plot_evaluation():
    df = load_evaluation()
    methods = [m for m in METHODS if m in set(df.method)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 3.0),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(0)
    for k, method in enumerate(methods):
        label, colour = METHODS[method]
        d = df[df.method == method]
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(d)), d.gap_vroom1, s=9,
                   color=colour, alpha=0.6, lw=0)
        ax.errorbar(k, d.gap_vroom1.mean(), fmt="_", color="black", ms=16, mew=1.6)
        ax.text(k + 0.28, d.gap_vroom1.mean(), f"{d.gap_vroom1.mean():.1f}",
                va="center", fontsize=7.5)
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([METHODS[m][0] for m in methods], fontsize=7)
    ax.set_ylabel("Gap to VROOM level 1 (%)")
    ax.set_title("(a) Cost on the 20 evaluation instances", loc="left", fontsize=9)
    _style(ax)

    timed = [m for m in methods if df[df.method == m].seconds.notna().all()]
    timed = timed + ["vroom1"]
    labels = {**{m: METHODS[m][0] for m in METHODS}, "vroom1": ("VROOM\nlevel 1")}
    colours = {**{m: METHODS[m][1] for m in METHODS}, "vroom1": ORANGE}
    means = [df[df.method == m].seconds.mean() for m in timed]
    bars = bx.barh(range(len(timed)), means, color=[colours[m] for m in timed])
    for bar, method in zip(bars, timed):
        if method in CONCURRENT:
            bar.set_hatch("////")
            bar.set_edgecolor("white")
    bx.set_xscale("log")
    bx.set_yticks(range(len(timed)))
    bx.set_yticklabels([labels[m].replace("\n", " ") for m in timed], fontsize=7)
    bx.invert_yaxis()
    for k, value in enumerate(means):
        text = f"{value:.0f} s" if value >= 10 else f"{value:.2g} s"
        bx.text(value * 1.15, k, text, va="center", fontsize=7)
    bx.set_xlim(right=max(means) * 12)
    bx.set_xlabel("Mean time per instance (s, log scale)")
    bx.set_title("(b) Time", loc="left", fontsize=9)
    _style(bx)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Critic accuracy against the exact remaining cost
# --------------------------------------------------------------------------

CHECKPOINT_POS = {  # model -> (training instance, label)
    "untrained": (0, "Untrained"),
    "overnight_best_8": (8, "8"),
    "overnight_last_103": (103, "103"),
    "continued_best_131": (131, "131 (selected)"),
    "continued_last_200": (200, "200"),
}


def critic_accuracy_summary() -> pd.DataFrame:
    """Per checkpoint: error of mu against V* and next-customer decisions.

    States are the partial routes along the exactly re-solved VROOM level-5
    routes of the 20 evaluation instances, with at least two customers left.
    A decision picks the successor minimising edge + mu; it is correct if it
    attains the optimal edge + V*. Regret is the relative excess of the
    chosen successor's edge + V* over the optimum.
    """
    from scipy.stats import spearmanr

    rows = _jsonl(EVAL_DIR / "critic_accuracy.jsonl")
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == model]
        mu = np.concatenate([r["mu"] for r in rs])
        v = np.concatenate([r["v_star"] for r in rs])
        out.append({
            "model": model,
            "decisions": len(rs), "states": len(mu),
            "mae": np.abs(mu - v).mean(),
            "mean_rel_error": 100 * np.mean((mu - v) / v),
            "within_state_spearman": np.nanmean([
                spearmanr(r["mu"], r["v_star"])[0] for r in rs if r["unvisited"] >= 3
            ]),
            "decision_accuracy": 100 * np.mean([
                r["model_choice_total"] <= r["optimal_total"] + 1e-9 for r in rs]),
            "nn_decision_accuracy": 100 * np.mean([
                r["nn_choice_total"] <= r["optimal_total"] + 1e-9 for r in rs]),
            "regret": np.mean([100 * (r["model_choice_total"] / r["optimal_total"] - 1)
                               for r in rs]),
            "nn_regret": np.mean([100 * (r["nn_choice_total"] / r["optimal_total"] - 1)
                                  for r in rs]),
        })
    return pd.DataFrame(out)


def plot_critic_accuracy():
    s = critic_accuracy_summary().set_index("model")
    a4 = s.loc[list(CHECKPOINT_POS)]
    x = [CHECKPOINT_POS[m][0] for m in a4.index]
    exp2 = s.loc["experiment2_supervised"] if "experiment2_supervised" in s.index else None
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.4))
    panels = [
        ("mae", "MAE of $\\mu$ against $V^*$", "(a) Remaining-cost error", None),
        ("within_state_spearman", "Spearman correlation", "(b) Successor ranking", None),
        ("decision_accuracy", "Optimal next customer (%)", "(c) Greedy decisions",
         "nn_decision_accuracy"),
    ]
    for ax, (col, ylabel, title, ref) in zip(axes, panels):
        ax.plot(x, a4[col], "o-", color=BLUE, ms=4, lw=1.4, label="Experiment 4 critic")
        ax.plot(131, a4.loc["continued_best_131", col], "o", ms=8, mfc="none", mec="black")
        if exp2 is not None:
            ax.axhline(exp2[col], color=AQUA, ls="--", lw=1.2, label="Experiment 2 model")
        if ref is not None:
            ax.axhline(a4[ref].iloc[0], color=TEXT_SECONDARY, ls=":", lw=1.2,
                       label="Nearest neighbour")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Training instance")
        ax.set_xticks([0, 50, 100, 150, 200])
        _style(ax)
    axes[1].axhline(0, color=TEXT_SECONDARY, lw=0.8)
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


# --------------------------------------------------------------------------
# Inference settings: speed against quality
# --------------------------------------------------------------------------

SWEEP_ORDER = ["b1_s0", "b4_s0", "b4_s2", "b4_s8", "b4_s16"]
SWEEP_LABELS = {"b1_s0": "Greedy", "b4_s0": "Beam 4", "b4_s2": "Beam 4 + 2 sim.",
                "b4_s8": "Beam 4 + 8 sim.", "b4_s16": "Beam 4 + 16 sim."}


def load_inference() -> pd.DataFrame:
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    rows = []
    for stem in SWEEP_ORDER:
        for path in (EVAL_DIR / "inference").glob(f"{stem}*.jsonl"):
            for r in _jsonl(path):
                v1 = vroom[r["index"]]["levels"]["1"]["cost"]
                rows.append({**r, "config": stem,
                             "gap_vroom1": 100 * (r["cost"] / v1 - 1)})
    return pd.DataFrame(rows)


def inference_summary() -> pd.DataFrame:
    df = load_inference()
    out = df.groupby("config").agg(
        n=("cost", "size"), mean_cost=("cost", "mean"),
        gap_vroom1=("gap_vroom1", "mean"), seconds=("seconds", "mean"),
        state_evaluations=("state_evaluations", "mean"),
        sweeps=("sweeps", "mean"))
    return out.loc[[c for c in SWEEP_ORDER if c in out.index]]


def plot_inference():
    """Quality against the number of value-head evaluations per instance."""
    s = inference_summary()
    ev = load_evaluation()
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ax.plot(s.state_evaluations / 1e6, s.gap_vroom1, "o-", color=BLUE, ms=5,
            lw=1.4, label="Trained critic")
    for config, row in s.iterrows():
        ax.annotate(SWEEP_LABELS[config], (row.state_evaluations / 1e6, row.gap_vroom1),
                    textcoords="offset points", xytext=(4, 6), fontsize=7)
    refs = {"two_opt": ("2-opt variant (no network)", AQUA, "--"),
            "exact": ("Exact variant", YELLOW, "-."),
            "vroom5": ("VROOM level 5", ORANGE, ":")}
    for method, (label, colour, style) in refs.items():
        ax.axhline(ev[ev.method == method].gap_vroom1.mean(), color=colour,
                   ls=style, lw=1.3, label=label)
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_xlabel("Value-head evaluations per instance (millions)")
    ax.set_ylabel("Gap to VROOM level 1 (%)")
    ax.set_xlim(left=0)
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=4,
              bbox_to_anchor=(0.5, -0.2))
    _style(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# VROOM's 2-opt operators from each method's end point
# --------------------------------------------------------------------------

TWO_OPT_STARTS = {"trained": ("Trained critic", BLUE),
                  "two_opt": ("2-opt variant", AQUA),
                  "exact": ("Exact variant", YELLOW),
                  "vroom1": ("VROOM level 1", ORANGE)}


def load_vroom_two_opt() -> pd.DataFrame:
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    df = pd.DataFrame(_jsonl(EVAL_DIR / "vroom_two_opt.jsonl"))
    v1 = df["index"].map(lambda i: vroom[i]["levels"]["1"]["cost"])
    df["gap_before"] = 100 * (df.cost_before / v1 - 1)
    df["gap_after"] = 100 * (df.cost_after / v1 - 1)
    df["gain"] = 100 * (1 - df.cost_after / df.cost_before)
    for op in ("intra_2opt", "2opt", "reverse_2opt"):
        df[op] = df.moves.map(lambda m: m[op])
    return df


def vroom_two_opt_summary() -> pd.DataFrame:
    df = load_vroom_two_opt()
    g = df.groupby("start", sort=False)
    return pd.DataFrame({
        "gap_before": g.gap_before.mean(), "gap_after": g.gap_after.mean(),
        "mean_gain": g.gain.mean(), "max_gain": g.gain.max(),
        "improved": g.gain.apply(lambda x: int((x > 1e-9).sum())),
        "intra_2opt": g.intra_2opt.mean(), "2opt": g["2opt"].mean(),
        "reverse_2opt": g.reverse_2opt.mean(), "seconds": g.seconds.mean(),
    })


def plot_vroom_two_opt():
    df = load_vroom_two_opt()
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    rng = np.random.default_rng(1)
    for k, (start, (label, colour)) in enumerate(TWO_OPT_STARTS.items()):
        d = df[df.start == start]
        x = k + rng.uniform(-0.12, 0.12, len(d))
        for xi, b, a in zip(x, d.gap_before, d.gap_after):
            ax.plot([xi - 0.18, xi + 0.18], [b, a], color=colour, alpha=0.35, lw=0.8)
        ax.plot(x - 0.18, d.gap_before, "o", color=colour, ms=3, alpha=0.6)
        ax.plot(x + 0.18, d.gap_after, "o", color=colour, ms=3, mfc="white")
        mb, ma = d.gap_before.mean(), d.gap_after.mean()
        ax.annotate("", xy=(k + 0.3, ma), xytext=(k - 0.3, mb),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.4))
        ax.text(k, max(d.gap_before.max(), d.gap_after.max()) + 0.6,
                f"{mb:.1f} → {ma:.1f}", ha="center", fontsize=7)
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_xticks(range(len(TWO_OPT_STARTS)))
    ax.set_xticklabels([v[0] for v in TWO_OPT_STARTS.values()], fontsize=7.5)
    ax.set_ylabel("Gap to VROOM level 1 (%)")
    ax.set_title("Before (filled) and after (open) VROOM's 2-opt operators",
                 loc="left", fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig
