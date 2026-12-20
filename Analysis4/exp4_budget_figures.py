"""Tables and figures for the budget-limited route search (``exp4_budget``).

    python -m Analysis4.exp4_budget_figures

Reads ``experiment4_budget/routes_shard*.jsonl`` and
``experiment4_budget/solver/*.jsonl``; writes the figures next to them and
prints the tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .exp4_figures import THESIS_RC, TEXT_SECONDARY, _style

plt.rcParams.update(THESIS_RC)
OUT = Path("experiment4_budget")
VROOM_EVAL = Path("Analysis4/data/samples_fixed_depot_vroom_evaluation_5vehicles_cap13.json")

# Trained critic blue as in the thesis; the zero critic orange; all classical
# searches aqua, told apart by dash and marker; exact a neutral dark grey.
# Checked with OKLab Delta E (normal vision >= 23, worst simulated CVD
# >= 10.8 for every pair shown together). Orange and aqua are below 3:1
# contrast on white, so every series also has a marker and a legend entry.
STYLE = {
    "trained": dict(label="Trained critic", color="#257de0", ls="-", marker="o"),
    "zero": dict(label="Zero critic (no learning)", color="#f47230", ls="-", marker="s"),
    "untrained": dict(label="Random weights (untrained)", color="#7a7a7a", ls=":", marker="^"),
    "2opt_bi": dict(label="2-opt", color="#00b894", ls="--", marker="D"),
    "2opt_fi": dict(label="2-opt (first improvement)", color="#00b894", ls=":", marker="d"),
    "reloc2opt_fi": dict(label="Relocate + 2-opt", color="#00b894", ls="-.", marker="v"),
    "exact": dict(label="Exact (Held–Karp)", color="#3d3d3d", ls="-.", marker="*"),
}
INIT_LABELS = {
    "solver": "Solver's own candidate order",
    "optimal": "Optimal order",
    "swap1": "Optimal + 1 random swap",
    "swap3": "Optimal + 3 random swaps",
    "swap6": "Optimal + 6 random swaps",
    "random": "Random order",
}
TREE_K = 12  # one thesis tree search: beam of 4 routes + 8 simulations


def _jsonl(paths):
    return [json.loads(line) for path in paths for line in Path(path).open()]


# --------------------------------------------------------------------------
# Route level
# --------------------------------------------------------------------------

def load_routes() -> pd.DataFrame:
    rows = _jsonl(sorted(OUT.glob("routes_shard*.jsonl")))
    records = []
    for r in rows:
        for k, cost in zip(r["k_grid"], r["cost_at_k"]):
            records.append((r["problem"], r["instance"], r["size"], r["init"],
                            r["method"], k, 100 * (cost / r["optimal_cost"] - 1)))
    long = pd.DataFrame(records, columns=["problem", "instance", "size", "init",
                                          "method", "k", "gap"])
    conv = pd.DataFrame([
        (r["problem"], r["init"], r["method"],
         100 * (r["converged_cost"] / r["optimal_cost"] - 1),
         r["converged_evaluations"])
        for r in rows if "converged_cost" in r
    ], columns=["problem", "init", "method", "gap_converged", "evaluations"])
    return long, conv


def route_tables(long, conv):
    ks = [0, 1, 4, 12, 64, 256]
    print(f"\nRoute level: {long.problem.nunique()} candidate routes, "
          f"sizes {long['size'].min()}-{long['size'].max()} customers "
          "(mean gap to the optimal order, %)")
    for init in INIT_LABELS:
        d = long[long.init == init]
        table = d[d.k.isin(ks)].pivot_table(index="method", columns="k",
                                            values="gap", aggfunc="mean")
        c = conv[conv.init == init].groupby("method")[["gap_converged", "evaluations"]].mean()
        table["converged"] = c["gap_converged"]
        table["evals to converge"] = c["evaluations"]
        print(f"\n[{INIT_LABELS[init]}]")
        print(table.round(2).to_string())


def one_search_comparison(long, conv):
    """One tree search (K = 12) against one 2-opt descent, per initial order."""
    print("\nOne route search each: tree search (beam 4 + 8 simulations) against "
          "one complete classical descent")
    out = []
    for init in INIT_LABELS:
        tree = long[(long.init == init) & (long.k == TREE_K)].pivot(
            index="problem", columns="method", values="gap")
        c = conv[conv.init == init].pivot(index="problem", columns="method",
                                          values="gap_converged")
        e = conv[conv.init == init].pivot(index="problem", columns="method",
                                          values="evaluations")
        row = {"init": init}
        for m in ("trained", "zero", "untrained"):
            row[m] = tree[m].mean()
        for m in ("2opt_bi", "reloc2opt_fi"):
            row[m] = c[m].mean()
            row[f"{m} evals"] = e[m].mean()
        for a, b in (("trained", "2opt_bi"), ("trained", "zero"), ("zero", "2opt_bi")):
            x = tree[a]
            y = c[b] if b in c else tree[b]
            diff = (x - y).to_numpy()
            row[f"{a}<{b}"] = int((diff < -1e-9).sum())
            row[f"{a}>{b}"] = int((diff > 1e-9).sum())
            row[f"p {a}-{b}"] = (wilcoxon(x, y).pvalue
                                 if np.any(np.abs(diff) > 1e-12) else 1.0)
        out.append(row)
    table = pd.DataFrame(out).set_index("init")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table.round(3).to_string())
    return table


def break_even(long):
    """Smallest K at which each classical search matches one tree search."""
    print("\nSmallest number of evaluated orderings K at which the classical "
          "search's mean gap is at most that of one trained / zero tree search")
    means = long.groupby(["init", "method", "k"]).gap.mean()
    for init in INIT_LABELS:
        line = [f"{init:8s}"]
        for ref in ("trained", "zero"):
            target = means[(init, ref, TREE_K)]
            for m in ("2opt_bi", "2opt_fi", "reloc2opt_fi"):
                s = means[(init, m)]
                hit = s[s <= target + 1e-12]
                line.append(f"{m} vs {ref}: {hit.index.min() if len(hit) else '>256'}")
        print("  ".join(line))


def figure_routes(long, conv):
    """Mean gap against K; hollow markers: one complete classical descent."""
    inits = ["solver", "swap1", "swap3", "random"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True)
    methods = ["trained", "zero", "2opt_bi", "reloc2opt_fi"]
    for ax, init in zip(axes.flat, inits):
        d = long[(long.init == init) & (long.k > 0)]
        means = d.groupby(["method", "k"]).gap.mean()
        start = long[(long.init == init) & (long.k == 0)].gap.mean()
        for m in methods:
            s, st = means[m], STYLE[m]
            ax.plot(s.index, s.values, color=st["color"], ls=st["ls"],
                    marker=st["marker"], ms=3.5, lw=1.6, label=st["label"])
            if m in ("2opt_bi", "reloc2opt_fi"):
                c = conv[(conv.init == init) & (conv.method == m)]
                ax.plot(c.evaluations.mean(), c.gap_converged.mean(),
                        marker=st["marker"], ms=7, mfc="white", mec=st["color"],
                        mew=1.5, ls="none")
        ax.axvline(TREE_K, color=TEXT_SECONDARY, lw=0.7, alpha=0.6)
        top = max(start, 1.0)
        ax.text(TREE_K * 1.08, 0.97 * top, "one tree search\n(K = 12)",
                color=TEXT_SECONDARY, fontsize=7, va="top")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64, 256, 1024])
        ax.set_xticklabels(["1", "4", "16", "64", "256", "1024"])
        ax.set_xlim(0.8, 1100)
        ax.set_ylim(0, 1.04 * top)
        ax.set_title(f"{INIT_LABELS[init]} (start: {start:.1f}%)", fontsize=9,
                     loc="left")
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Complete orderings evaluated in one route search, K")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean gap to the optimal order (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="D", ms=7, mfc="white",
                              mec=TEXT_SECONDARY, ls="none"))
    labels.append("Classical descent run to convergence")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = OUT / "budget_routes.png"
    fig.savefig(path, dpi=200)
    print(f"\nwrote {path}")


# --------------------------------------------------------------------------
# Solver level
# --------------------------------------------------------------------------

def load_solver():
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    vroom1 = {}
    for i, inst in enumerate(vroom):
        vroom1[i] = inst["levels"]["1"]["cost"] if "cost" in inst["levels"]["1"] else None
    runs = {}
    for path in sorted((OUT / "solver").glob("*.jsonl")):
        name = path.stem.split("_shard")[0]
        runs.setdefault(name, []).extend(_jsonl([path]))
    return runs, vroom1


def _vroom1_costs():
    from .samples import COST_UNITS, DEFAULT_DATASET_PATH, load_or_create_dataset
    from .solver import route_cost

    matrix, _, evaluation = load_or_create_dataset(DEFAULT_DATASET_PATH)
    vroom = json.loads(VROOM_EVAL.read_text())["instances"]
    out = {}
    for i, nodes in enumerate(evaluation):
        costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
        out[i] = sum(route_cost(costs, tuple(r))
                     for r in vroom[i]["levels"]["1"]["routes"].values())
    return out


def solver_table(runs, vroom1):
    print("\nSolver level (20 evaluation instances; gap to VROOM level 1, %)")
    rows = []
    for name, rs in sorted(runs.items()):
        if len(rs) < 20:
            print(f"  {name}: {len(rs)}/20 instances so far")
        if not rs:
            continue
        d = pd.DataFrame(rs)
        v = d["index"].map(vroom1)
        rows.append({
            "run": name, "n": len(d),
            "gap": (100 * (d.cost / v - 1)).mean(),
            "gap final routing": (100 * (d.cost_final_routing / v - 1)).mean(),
            "pair visits": d.pair_visits.mean(),
            "route searches": d.route_searches.mean(),
            "orderings evaluated": d.route_evaluations.mean(),
            "value evals (M)": d.value_evaluations.mean() / 1e6,
            "seconds": d.seconds.mean(),
        })
    table = pd.DataFrame(rows).set_index("run")
    with pd.option_context("display.width", 250):
        print(table.round(3).to_string())
    return table


def budget_curve(rs, vroom1, column, grid, exact_routing=False):
    """Mean gap at each budget: the solution after the last pair visit whose
    cumulative count in ``column`` fits the budget (end of run: its last)."""
    cols = ["pair_visits", "route_searches", "route_evaluations",
            "value_evaluations", "cost", "cost_exact_routing"]
    ci = cols.index(column)
    vi = cols.index("cost_exact_routing" if exact_routing else "cost")
    gaps = []
    for r in rs:
        t = np.array(r["trajectory"], dtype=float)
        idx = np.searchsorted(t[:, ci], grid, side="right") - 1
        values = t[np.clip(idx, 0, None), vi]
        gaps.append(100 * (values / vroom1[r["index"]] - 1))
    return np.mean(gaps, axis=0)


def budget_tests(runs, vroom1, budgets=(1300, 2600, 3900, 5200, 10 ** 9)):
    """Paired comparisons at fixed numbers of route searches (counting 1)."""
    names = {"trained": "trained_k12", "zero": "zero_k12",
             "2opt": "2opt_bi_kinf", "exact": "exact"}
    if any(len(runs.get(n, [])) < 20 for n in names.values()):
        return
    grid = np.array(budgets, dtype=float)
    per = {}
    for key, name in names.items():
        rs = sorted(runs[name], key=lambda r: r["index"])
        per[key] = np.array([budget_curve([r], vroom1, "route_searches", grid)
                             for r in rs])
    print("\nMean gap to VROOM level 1 (%) after N route searches "
          "(one tree search = one 2-opt descent = one Held-Karp solve)")
    for j, n in enumerate(budgets):
        label = "end of run" if n >= 10 ** 9 else f"N = {n} ({n // 1300} sweeps)"
        line = "  ".join(f"{k} {per[k][:, j].mean():5.2f}" for k in per)
        tests = []
        for a, b in (("trained", "2opt"), ("zero", "2opt"), ("trained", "zero")):
            x, y = per[a][:, j], per[b][:, j]
            p = wilcoxon(x, y).pvalue if np.any(np.abs(x - y) > 1e-9) else 1.0
            tests.append(f"{a}<{b} on {(x < y - 1e-9).sum()}/20 (p={p:.3g})")
        print(f"  {label:24s} {line}   " + "; ".join(tests))


def figure_solver(runs, vroom1):
    """Mean gap to VROOM level 1 against the budget, three ways of counting."""
    complete = {n for n, rs in runs.items() if len(rs) == 20}
    curves = [("trained_k12", "trained", None), ("zero_k12", "zero", None),
              ("2opt_bi_kinf", "2opt_bi", None), ("exact", "exact", None)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    # (a) one route search = one evaluation
    ax = axes[0]
    grid = np.arange(0, 8000, 10.0)
    for name, m, _ in curves:
        if name in complete:
            st = STYLE[m]
            ax.plot(grid, budget_curve(runs[name], vroom1, "route_searches", grid),
                    color=st["color"], ls=st["ls"], lw=1.6, label=st["label"])
    ax.set_xlabel("Route searches\n(tree search = 2-opt descent = Held–Karp solve = 1)")
    ax.set_ylabel("Mean gap to VROOM level 1 (%)")
    ax.set_title("(a) Budget in route searches", fontsize=9, loc="left")
    ax.set_xlim(0, 8000)
    # (b) a tree search counts 1, but 2-opt is charged per evaluated move
    ax = axes[1]
    grid = np.unique(np.round(np.logspace(2, 6.1, 400)))
    for name, m, _ in curves[:3]:
        if name in complete:
            st = STYLE[m]
            column = "route_evaluations" if m == "2opt_bi" else "route_searches"
            label = "2-opt, every move = 1" if m == "2opt_bi" else st["label"] + ", search = 1"
            ax.plot(grid, budget_curve(runs[name], vroom1, column, grid),
                    color=st["color"], ls=st["ls"], lw=1.6, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Evaluations\n(tree search = 1, every 2-opt move = 1)")
    ax.set_title("(b) 2-opt charged per move", fontsize=9, loc="left")
    # (c) every complete ordering counts 1 (a tree search evaluates 12)
    ax = axes[2]
    for name, m, ls in [("trained_k12", "trained", None), ("zero_k12", "zero", None),
                        ("2opt_bi_kinf", "2opt_bi", None),
                        ("2opt_fi_k12", "2opt_fi", None)]:
        if name in complete:
            st = STYLE[m]
            label = {"2opt_bi": "2-opt, unlimited",
                     "2opt_fi": "2-opt, 12 orderings per search"}.get(m, st["label"])
            ax.plot(grid, budget_curve(runs[name], vroom1, "route_evaluations", grid),
                    color=st["color"], ls=st["ls"], lw=1.6, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Complete orderings evaluated\n(a tree search evaluates 12)")
    ax.set_title("(c) Budget in complete orderings", fontsize=9, loc="left")
    for ax, where in zip(axes, ("upper right", "lower left", "lower left")):
        ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
        ax.set_ylim(0, 20)
        _style(ax)
        ax.legend(frameon=False, fontsize=7.5, loc=where)
    fig.tight_layout()
    path = OUT / "budget_solver.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


# --------------------------------------------------------------------------
# Trained critic against random weights: does one evaluation show learning?
# --------------------------------------------------------------------------

CRITIC_ORDER = ("trained", "untrained", "zero")


def construction_gaps():
    """Pure construction (no fallback to the incumbent): problem x K x critic."""
    rows = _jsonl(sorted(OUT.glob("routes_shard*.jsonl")))
    k_grid = rows[0]["k_grid"]
    gaps = {}
    for r in rows:
        if r["init"] == "random" and r["method"] in CRITIC_ORDER:
            gaps.setdefault(r["method"], {})[r["problem"]] = [
                np.nan if c is None else 100 * (c / r["optimal_cost"] - 1)
                for c in r["constructed_at_k"]]
    problems = sorted(gaps["trained"])
    return k_grid, {m: np.array([gaps[m][q] for q in problems]) for m in CRITIC_ORDER}


def solver_critic_table(runs, vroom1):
    print("\nTrained critic against random weights in the solver "
          "(gap to VROOM level 1, %; 'routed' = final exact routing)")
    per = {}
    for budget in (1, 12):
        for m in CRITIC_ORDER + ("2opt_bi", "2opt_fi"):
            name = f"{m}_k{budget}"
            if len(runs.get(name, [])) == 20:
                rs = sorted(runs[name], key=lambda r: r["index"])
                v = np.array([vroom1[r["index"]] for r in rs])
                per[(m, budget)] = (
                    100 * (np.array([r["cost"] for r in rs]) / v - 1),
                    100 * (np.array([r["cost_final_routing"] for r in rs]) / v - 1),
                    np.mean([r["seconds"] for r in rs]))
        line = [f"  K = {budget:2d}:"]
        for m in CRITIC_ORDER + ("2opt_bi", "2opt_fi"):
            if (m, budget) in per:
                raw, routed, sec = per[(m, budget)]
                line.append(f"{m} {raw.mean():.2f} (routed {routed.mean():.2f}, {sec:.0f} s)")
        print("  ".join(line))
        for a, b in (("trained", "untrained"), ("trained", "zero"), ("untrained", "zero")):
            if (a, budget) in per and (b, budget) in per:
                for j, what in ((0, "as returned"), (1, "routed")):
                    x, y = per[(a, budget)][j], per[(b, budget)][j]
                    pv = wilcoxon(x, y).pvalue if np.any(np.abs(x - y) > 1e-9) else 1.0
                    print(f"      {a} - {b} ({what}): {np.mean(x - y):+.2f} pp, "
                          f"{a} better on {(x < y - 1e-9).sum()}/20, p = {pv:.3g}")
    return per


def figure_critics(runs, vroom1):
    k_grid, gaps = construction_gaps()
    ks = [k for k in k_grid if k > 0]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for m in CRITIC_ORDER:
        st = STYLE[m]
        values = gaps[m][:, [k_grid.index(k) for k in ks]].mean(axis=0)
        ax.plot(ks, values, color=st["color"], ls=st["ls"], marker=st["marker"],
                ms=3.5, lw=1.6, label=st["label"])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256])
    ax.set_xticklabels(["1", "4", "16", "64", "256"])
    ax.set_ylim(0, None)
    ax.set_xlabel("Complete routes built in one search, K (K = 1: greedy)")
    ax.set_ylabel("Mean gap to the optimal order (%)")
    ax.set_title("(a) Route construction alone, 300 candidate routes",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    ax = axes[1]
    positions, labels = [], []
    x = 0
    for budget in (1, 12):
        for m in CRITIC_ORDER:
            name = f"{m}_k{budget}"
            if len(runs.get(name, [])) != 20:
                x += 1
                continue
            rs = runs[name]
            g = np.array([100 * (r["cost"] / vroom1[r["index"]] - 1) for r in rs])
            st = STYLE[m]
            jitter = np.linspace(-0.18, 0.18, len(g))
            ax.plot(x + jitter, np.sort(g), st["marker"], color=st["color"],
                    ms=3.5, alpha=0.75, mec="white", mew=0.4)
            ax.plot([x - 0.3, x + 0.3], [g.mean()] * 2, color="black", lw=1.6)
            positions.append(x)
            labels.append({"trained": "Trained", "untrained": "Random\nweights",
                           "zero": "Zero"}[m])
            x += 1
        x += 0.6
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=7.5)
    for centre, text in ((1, "K = 1: one route\nper route search"),
                         (4.6, "K = 12: tree search\n(thesis setting)")):
        ax.text(centre, 1.0, text, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=TEXT_SECONDARY)
    ax.axhline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_ylabel("Gap to VROOM level 1 (%)")
    ax.set_ylim(top=ax.get_ylim()[1] + 2.5)
    ax.set_title("(b) Whole solver, 20 instances", fontsize=9, loc="left")
    for a in axes:
        _style(a)
    fig.tight_layout()
    path = OUT / "budget_critics.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


# --------------------------------------------------------------------------
# One evaluation per candidate route at the root state (part ``root``)
# --------------------------------------------------------------------------

ROOT_LABELS = {
    "exact": "Exact optimum (perfect value model)",
    "trained": "Trained critic, root prediction",
    "trained_avg8": "Trained critic, mean of 8 encodings",
    "untrained": "Random weights, root prediction",
    "inplace": "In-place cost (as VROOM scores a move)",
    "nn": "Nearest-neighbour route",
}


def load_root():
    runs = {}
    for path in sorted((OUT / "root").glob("*.jsonl")):
        runs.setdefault(path.stem.split("_shard")[0], []).extend(_jsonl([path]))
    return runs


def root_decision_table(runs):
    """All estimators on the exact variant's own pair visits."""
    if len(runs.get("exact", [])) < 20:
        print("root decision test: exact run incomplete")
        return None
    decisions = [d for r in runs["exact"] for d in r["decisions"]]
    current = np.array([d["current"] for d in decisions])
    best = np.array([d["best_candidate"] for d in decisions])
    can_improve = best < current - 1e-9
    print(f"\nDecision test: {len(decisions)} pair visits of the exact variant, "
          f"64 candidate moves each; an improving move exists in "
          f"{can_improve.sum()} ({100 * can_improve.mean():.0f}%)")
    rows = []
    for name in ROOT_LABELS:
        chosen = np.array([d[name]["chosen_true"] for d in decisions])
        accepts = np.array([d[name]["accepts"] for d in decisions])
        rho = np.array([d[name]["spearman"] for d in decisions], dtype=float)
        gain = np.where(accepts, current - chosen, 0.0)
        rows.append({
            "estimator": name,
            "best move picked (%)": 100 * np.mean(chosen <= best + 1e-9),
            "regret of pick (% of pair)": np.mean(100 * (chosen - best) / current),
            "accepts (%)": 100 * accepts.mean(),
            "accepted move truly worse (%)": 100 * np.mean(accepts & (chosen >= current - 1e-9)),
            "misses an improvement (%)": 100 * np.mean(~accepts & can_improve),
            "true gain per visit (% of pair)": np.mean(100 * gain / current),
            "Spearman vs optimum": np.nanmean(rho),
        })
    table = pd.DataFrame(rows).set_index("estimator")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.round(3).to_string())
    return table


def root_solver_table(runs, vroom1):
    print("\nEach estimator drives the search alone (partition routed exactly; "
          "gap to VROOM level 1, %)")
    per, rows = {}, []
    for name in ROOT_LABELS:
        rs = sorted(runs.get(name, []), key=lambda r: r["index"])
        if len(rs) < 20:
            print(f"  {name}: {len(rs)}/20 instances so far")
            continue
        v = np.array([vroom1[r["index"]] for r in rs])
        gap = 100 * (np.array([r["cost_final_routing"] for r in rs]) / v - 1)
        start = 100 * (np.array([r["trajectory"][0][2] for r in rs]) / v - 1)
        per[name] = gap
        rows.append({"estimator": name, "start (routed)": start.mean(),
                     "end (routed)": gap.mean(),
                     "sweeps": np.mean([r["sweeps"] for r in rs]),
                     "hit sweep cap": sum(r["hit_sweep_cap"] for r in rs),
                     "evaluations": np.mean([r["route_evaluations"] for r in rs]),
                     "value-head evals": np.mean([r["value_evaluations"] for r in rs]),
                     "seconds": np.mean([r["seconds"] for r in rs])})
    if rows:
        with pd.option_context("display.width", 250):
            print(pd.DataFrame(rows).set_index("estimator").round(3).to_string())
    for a, b in (("trained", "untrained"), ("trained", "inplace"),
                 ("trained", "nn"), ("trained_avg8", "trained")):
        if a in per and b in per:
            x, y = per[a], per[b]
            pv = wilcoxon(x, y).pvalue if np.any(np.abs(x - y) > 1e-9) else 1.0
            print(f"  {a} - {b}: {np.mean(x - y):+.2f} pp, {a} better on "
                  f"{(x < y - 1e-9).sum()}/20, p = {pv:.3g}")
    return per


def figure_root(table, per):
    if table is None or not per:
        return
    names = [n for n in ROOT_LABELS if n in per]
    colors = {"exact": "#3d3d3d", "trained": "#257de0", "trained_avg8": "#257de0",
              "untrained": "#7a7a7a", "inplace": "#00b894", "nn": "#f47230"}
    markers = {"exact": "*", "trained": "o", "trained_avg8": "o",
               "untrained": "^", "inplace": "D", "nn": "s"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    y = np.arange(len(names))[::-1]
    values = [table.loc[n, "true gain per visit (% of pair)"] for n in names]
    for yi, n, v in zip(y, names, values):
        ax.barh(yi, v, color=colors[n], height=0.6,
                alpha=0.55 if n == "trained_avg8" else 1.0)
        ax.text(v + (0.02 if v >= 0 else -0.02), yi, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.axvline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_xlim(min(values) * 1.25, max(values) + 1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([ROOT_LABELS[n] for n in names], fontsize=7.5)
    ax.set_xlabel("True cost change of the decision, mean over pair visits\n"
                  "(% of the pair's cost; positive = improvement)")
    ax.set_title("(a) Same decisions for every estimator", fontsize=9, loc="left")
    ax = axes[1]
    limit = 16.0
    for yi, n in zip(y, names):
        g = np.sort(per[n])
        if g.min() > limit:  # off scale: say so instead of squeezing the rest
            ax.annotate(f"all 20 above {limit:.0f}% (mean {g.mean():.1f}%)",
                        xy=(limit, yi), xytext=(limit - 0.3, yi), ha="right",
                        va="center", fontsize=7.5, color=TEXT_SECONDARY,
                        arrowprops=dict(arrowstyle="-|>", color=colors[n]))
            continue
        ax.plot(g, yi + np.linspace(-0.2, 0.2, len(g)), markers[n], color=colors[n],
                ms=4.5 if n == "exact" else 3.5, alpha=0.8, mec="white", mew=0.4)
        ax.plot([g.mean()] * 2, [yi - 0.32, yi + 0.32], color="black", lw=1.6)
        ax.text(g.mean(), yi + 0.36, f"{g.mean():.1f}%", ha="center", fontsize=7)
    ax.set_xlim(-3, limit)
    ax.axvline(0, color=TEXT_SECONDARY, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("Gap to VROOM level 1 after exact routing (%)")
    ax.set_title("(b) Estimator drives the search, 20 instances", fontsize=9, loc="left")
    for a in axes:
        _style(a)
    fig.tight_layout()
    path = OUT / "budget_root.png"
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


def main():
    long, conv = load_routes()
    route_tables(long, conv)
    one_search_comparison(long, conv)
    break_even(long)
    figure_routes(long, conv)
    if (OUT / "solver").is_dir():
        runs, _ = load_solver()
        vroom1 = _vroom1_costs()
        if runs:
            solver_table(runs, vroom1)
            budget_tests(runs, vroom1)
            figure_solver(runs, vroom1)
            solver_critic_table(runs, vroom1)
            figure_critics(runs, vroom1)
    if (OUT / "root").is_dir():
        roots = load_root()
        vroom1 = _vroom1_costs()
        figure_root(root_decision_table(roots), root_solver_table(roots, vroom1))


if __name__ == "__main__":
    main()
