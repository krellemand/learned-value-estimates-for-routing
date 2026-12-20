"""Thesis figures and summary numbers for Experiment 5.

Used by ``visualization/experiment5.ipynb``. All costs
are under the Experiment 5 objective (each route's edge sum minus its largest
edge). VROOM optimises the ordinary edge sum; its cached routes are re-scored
under the free-jump objective by ``Analysis5.exp5_evaluation``
(``--method posthoc`` and ``--method references``), which also produces the
untrained-critic run and the inference sweep (``--method untrained`` and
``--method inference``). Everything is cached under ``experiment5_eval/``.
The 2-opt variant (``two_opt.jsonl``) is deliberately not used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#257de0", "#f47230", "#00b894", "#f2a600", "#8e5bd0"
GREY, TEXT_SECONDARY = "#9a9a9a", "#6b6b6b"
THESIS_RC = {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
             "ytick.labelsize": 8, "legend.fontsize": 8}
plt.rcParams.update(THESIS_RC)

RUN = Path("experiment5_200_mps")
EVAL_DIR = Path("experiment5_eval")
EXP4_RUN = Path("experiment4_continued_20261211_084005")
VROOM_EVAL = Path("Analysis5/data/samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json")

SWEEP_ORDER = ["b1_s0", "b4_s0", "b4_s2", "b4_s8", "b4_s16"]
SWEEP_LABELS = {"b1_s0": "Greedy", "b4_s0": "Beam 4", "b4_s2": "Beam 4 + 2 sim.",
                "b4_s8": "Beam 4 + 8 sim.", "b4_s16": "Beam 4 + 16 sim."}


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)


def _jsonl(path):
    return [json.loads(line) for line in Path(path).open()]


def _rows(stem, folder=EVAL_DIR):
    """Rows of ``stem.jsonl`` and its shards, one per instance index."""
    rows = {}
    for path in sorted(folder.glob(f"{stem}.jsonl")) + sorted(folder.glob(f"{stem}_shard*.jsonl")):
        for r in _jsonl(path):
            rows[r["index"]] = r
    return [rows[i] for i in sorted(rows)]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def load_training() -> pd.DataFrame:
    """Per-instance training log with VROOM level 1 on the same instance."""
    t = pd.DataFrame(_jsonl(EVAL_DIR / "training_reference.jsonl"))
    t["instance"] = t["index"] + 1
    t["gap_vroom1"] = 100 * (t.model_cost / t.vroom1_cost - 1)
    t["initial_gap_vroom1"] = 100 * (t.initial_cost / t.vroom1_cost - 1)
    return t


def load_validation() -> pd.DataFrame:
    ref = json.loads((EVAL_DIR / "validation_reference.json").read_text())
    v1 = np.array([r["vroom1_cost"] for r in ref])
    v5 = np.array([r["vroom5_cost"] for r in ref])
    rows = []
    for r in _jsonl(RUN / "validation.jsonl"):
        c = np.array(r["instance_costs"])
        rows.append({"instance": r["completed_instance"], "mean_cost": r["mean_cost"],
                     "gap_vroom1": float(np.mean(100 * (c / v1 - 1))),
                     "gap_vroom5": float(np.mean(100 * (c / v5 - 1)))})
    return pd.DataFrame(rows)


def training_summary() -> dict:
    t = load_training()
    v = load_validation()
    first, last = t.head(20), t.tail(20)
    best = v.mean_cost.idxmin()
    return {
        "instances": len(t),
        "nll_first20": first.mean_loss.mean(), "nll_last20": last.mean_loss.mean(),
        "gap_vroom1_first20": first.gap_vroom1.mean(),
        "gap_vroom1_last20": last.gap_vroom1.mean(),
        "gap_vroom1_first50": t.head(50).gap_vroom1.mean(),
        "gap_vroom1_last50": t.tail(50).gap_vroom1.mean(),
        "gap_vroom1_all": t.gap_vroom1.mean(),
        "spearman_gap_vs_instance": t.gap_vroom1.rank().corr(t.instance.rank()),
        "model_better_than_vroom1": int((t.gap_vroom1 < -1e-9).sum()),
        "initial_gap_vroom1": t.initial_gap_vroom1.mean(),
        "model_seconds_mean": t.model_seconds.mean(),
        "val_first_gap1": v.gap_vroom1.iloc[0],
        "val_gap1_first5": v.gap_vroom1.head(5).mean(),
        "val_gap1_last5": v.gap_vroom1.tail(5).mean(),
        "val_best_gap1": v.gap_vroom1[best], "val_best_at": int(v.instance[best]),
        "validations": len(v),
    }


def plot_training():
    t = load_training()
    v = load_validation()
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1.1, 0.8]})
    roll = dict(window=10, min_periods=1)

    ax = axes[0]
    ax.plot(t.instance, t.mean_loss, color=BLUE, alpha=0.35, lw=0.8, label="Per instance")
    ax.plot(t.instance, t.mean_loss.rolling(**roll).mean(), color=BLUE, lw=1.8,
            label="10-instance rolling mean")
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_ylabel("Gaussian NLL")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(a) Training loss on the best observed remaining free-jump costs",
                 loc="left", fontsize=9)

    ax = axes[1]
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.plot(t.instance, t.gap_vroom1, ".", color=BLUE, alpha=0.45, ms=4, label="Per instance")
    ax.plot(t.instance, t.gap_vroom1.rolling(**roll).mean(), color=BLUE, lw=1.8,
            label="10-instance rolling mean")
    ax.set_ylabel("Gap to VROOM\nlevel 1 (%)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.set_title("(b) Training solution against VROOM level 1 on the same instance",
                 loc="left", fontsize=9)

    ax = axes[2]
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.plot(v.instance, v.gap_vroom1, "o-", color=ORANGE, ms=3.5, lw=1.2)
    best = v.mean_cost.idxmin()
    ax.plot(v.instance[best], v.gap_vroom1[best], "o", ms=8, mfc="none", mec="black",
            label="Selected checkpoint")
    ax.set_ylabel("Validation gap to\nVROOM level 1 (%)")
    ax.set_xlabel("Training instance")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(c) Mean gap on the four validation instances", loc="left", fontsize=9)

    for ax in axes:
        _style(ax)
    fig.align_ylabels(axes)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Held-out evaluation
# --------------------------------------------------------------------------

def load_evaluation() -> pd.DataFrame:
    """One row per (instance, method), all costs under the free-jump objective."""
    post = {r["index"]: r for r in _jsonl(EVAL_DIR / "posthoc.jsonl")}
    init = {r["index"]: r for r in _jsonl(EVAL_DIR / "initial_routes.jsonl")}
    trained = {r["index"]: r for r in _jsonl(RUN / "evaluation.jsonl")}
    untrained = {r["index"]: r for r in _rows("untrained")}
    rows = []
    for i, p in sorted(post.items()):
        entries = {
            "initial": (init[i]["cost"], init[i]["standard_cost"], np.nan),
            "trained": (p["model_cost"], p["model_standard_cost"], trained[i]["seconds"]),
            "trained_reseq": (p["model_resequenced_cost"], np.nan, np.nan),
            "vroom1": (p["vroom1_cost"], p["vroom1_standard_cost"], p["vroom1_seconds"]),
            "vroom1_reseq": (p["vroom1_resequenced_cost"], np.nan, np.nan),
            "vroom5": (p["vroom5_cost"], p["vroom5_standard_cost"], p["vroom5_seconds"]),
            "vroom5_reseq": (p["vroom5_resequenced_cost"], np.nan, np.nan),
        }
        if i in untrained:
            u = untrained[i]
            entries["untrained"] = (u["cost"], u["standard_cost"], u["seconds"])
        for method, (cost, standard, seconds) in entries.items():
            rows.append({"index": i, "method": method, "cost": cost,
                         "standard_cost": standard, "seconds": seconds,
                         "gap_vroom1": 100 * (cost / p["vroom1_cost"] - 1),
                         "gap_vroom5": 100 * (cost / p["vroom5_cost"] - 1)})
    return pd.DataFrame(rows)


EVAL_ORDER = ["initial", "untrained", "trained", "trained_reseq", "vroom1",
              "vroom1_reseq", "vroom5", "vroom5_reseq"]


def evaluation_summary() -> pd.DataFrame:
    df = load_evaluation()
    trained = df[df.method == "trained"].set_index("index").cost
    out = []
    for method in EVAL_ORDER:
        d = df[df.method == method].set_index("index")
        if d.empty:
            continue
        diff = d.cost - trained.loc[d.index]
        row = {"method": method, "n": len(d), "mean_cost": d.cost.mean(),
               "mean_standard_cost": d.standard_cost.mean(),
               "gap_vroom1": d.gap_vroom1.mean(), "gap_vroom5": d.gap_vroom5.mean(),
               "better_than_trained": int((diff < -1e-9).sum()),
               "worse_than_trained": int((diff > 1e-9).sum()),
               "seconds": d.seconds.mean()}
        if method != "trained":
            row["p_vs_trained"] = wilcoxon(d.cost, trained.loc[d.index]).pvalue
        out.append(row)
    return pd.DataFrame(out).set_index("method")


def standard_cost_comparison() -> dict:
    """Experiment 5 routes under the ordinary objective, and Experiment 4's."""
    s = evaluation_summary()
    e4 = [r["cost"] for r in _jsonl(EXP4_RUN / "evaluation.jsonl")]
    return {"exp5_trained_standard": s.loc["trained", "mean_standard_cost"],
            "exp4_trained_standard": float(np.mean(e4)),
            "vroom1_standard": s.loc["vroom1", "mean_standard_cost"],
            "exp5_trained_free_jump": s.loc["trained", "mean_cost"]}


def route_structure() -> pd.DataFrame:
    """Mean largest edge and share of the route cost it represents."""
    from Analysis4.samples import COST_UNITS, load_or_create_dataset

    matrix, _, evaluation = load_or_create_dataset(
        Path("Analysis5/data/samples_fixed_depot.npz"))
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    trained = {r["index"]: r for r in _jsonl(RUN / "evaluation.jsonl")}
    untrained = {r["index"]: r for r in _rows("untrained")}
    e4 = {r["index"]: r for r in _jsonl(EXP4_RUN / "evaluation.jsonl")}
    rows = []
    for i, nodes in enumerate(evaluation):
        costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
        sets = {"Experiment 5 critic": trained[i]["routes"],
                "Experiment 4 critic": e4[i]["routes"],
                "VROOM level 1": list(vroom[i]["levels"]["1"]["routes"].values())}
        if i in untrained:
            sets["Experiment 5 untrained critic"] = untrained[i]["routes"]
        for name, routes in sets.items():
            for route in routes:
                path = (0, *route, 0)
                edges = [costs[a, b] for a, b in zip(path, path[1:])]
                rows.append({"routes": name, "max_edge": max(edges),
                             "max_share": max(edges) / sum(edges)})
    return pd.DataFrame(rows).groupby("routes").mean()


def plot_evaluation():
    df = load_evaluation()
    # The untrained critic is left out of the thesis figure at the author's
    # request (2026-12-20); evaluation_summary() still reports it.
    methods = {"trained": ("Trained\ncritic", BLUE),
               "vroom1_reseq": ("VROOM 1\nre-sequenced", GREY),
               "vroom5": ("VROOM\nlevel 5", ORANGE),
               "vroom5_reseq": ("VROOM 5\nre-sequenced", GREY)}
    methods = {m: v for m, v in methods.items() if m in set(df.method)}
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    rng = np.random.default_rng(0)
    for k, (method, (label, colour)) in enumerate(methods.items()):
        d = df[df.method == method]
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(d)), d.gap_vroom1, s=9,
                   color=colour, alpha=0.6, lw=0)
        ax.errorbar(k, d.gap_vroom1.mean(), fmt="_", color="black", ms=16, mew=1.6)
        ax.text(k + 0.28, d.gap_vroom1.mean(), f"{d.gap_vroom1.mean():.1f}",
                va="center", fontsize=7.5)
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([v[0] for v in methods.values()], fontsize=7)
    ax.set_ylabel("Gap to VROOM level 1 (%)\n(free-jump objective)")
    _style(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Inference settings: speed against quality
# --------------------------------------------------------------------------

def load_inference() -> pd.DataFrame:
    post = {r["index"]: r for r in _jsonl(EVAL_DIR / "posthoc.jsonl")}
    rows = []
    for stem in SWEEP_ORDER:
        for r in _rows(stem, EVAL_DIR / "inference"):
            rows.append({**{k: v for k, v in r.items() if k != "routes"}, "config": stem,
                         "gap_vroom1": 100 * (r["cost"] / post[r["index"]]["vroom1_cost"] - 1)})
    return pd.DataFrame(rows)


def inference_summary() -> pd.DataFrame:
    df = load_inference()
    ref = df[df.config == "b4_s8"].set_index("index").cost
    out = df.groupby("config").agg(
        n=("cost", "size"), mean_cost=("cost", "mean"),
        gap_vroom1=("gap_vroom1", "mean"), seconds=("seconds", "mean"),
        state_evaluations=("state_evaluations", "mean"),
        tsp_searches=("tsp_searches", "mean"), sweeps=("sweeps", "mean"))
    out = out.loc[[c for c in SWEEP_ORDER if c in out.index]]
    if len(ref):
        out["speedup_vs_b4_s8"] = out.loc["b4_s8", "seconds"] / out.seconds \
            if "b4_s8" in out.index else np.nan
        for config in out.index:
            d = df[df.config == config].set_index("index").cost
            common = d.index.intersection(ref.index)
            diff = d.loc[common] - ref.loc[common]
            out.loc[config, "better_than_b4_s8"] = int((diff < -1e-9).sum())
            out.loc[config, "worse_than_b4_s8"] = int((diff > 1e-9).sum())
            if config != "b4_s8" and len(common) and (diff != 0).any():
                out.loc[config, "p_vs_b4_s8"] = wilcoxon(d.loc[common], ref.loc[common]).pvalue
    return out


def plot_inference():
    s = inference_summary()
    ev = load_evaluation()
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    ax.plot(s.seconds, s.gap_vroom1, "o-", color=BLUE, ms=5, lw=1.4,
            label="Trained critic (beam / simulations)")
    for config, row in s.iterrows():
        ax.annotate(SWEEP_LABELS[config], (row.seconds, row.gap_vroom1),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)
    refs = {"vroom1": ("VROOM level 1", ORANGE, "^"),
            "vroom5": ("VROOM level 5", ORANGE, "v")}
    for method, (label, colour, marker) in refs.items():
        d = ev[ev.method == method]
        ax.plot(d.seconds.mean(), d.gap_vroom1.mean(), marker, color=colour,
                ms=7, ls="none", label=label)
    ax.set_xscale("log")
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_xlabel("Mean time per instance (s, log scale)")
    ax.set_ylabel("Gap to VROOM level 1 (%)\n(free-jump objective)")
    ax.legend(frameon=False, fontsize=7, loc="best")
    _style(ax)
    fig.tight_layout()
    return fig
