"""Held-out (test-split) evaluation of the Experiment 3 checkpoints.

Two evaluations, both on test instances 500-999 of ``data/atsp_n20.h5``,
which no Experiment 2 or 3 run used for training or checkpoint selection:

1. ``search``: the validation search protocol of ``training_utils``
   (8 simulations, no epsilon exploration, 1,500 model evaluations,
   ``uncertainty_beta`` as configured) run with each checkpoint, plus two
   non-learned references: a nearest-neighbour tour from city 0, and the
   same search with a zero critic (``ZeroCritic``: remaining cost 0 for every
   state), which shows what the search achieves without learned values.
   Gaps are relative to the stored OR-Tools reference tour.
2. ``states``: predicted remaining cost for the 19 states along each
   reference tour (the Experiment 2 test states), 16 seeded CPU passes, in
   the same format as ``Analysis2.state_predictions``.

Results are cached under ``experiments_analysis3_value/exp3_eval/``.

Run from the project root:
    python -m Analysis3.exp3_evaluation            # both evaluations
    python -m Analysis3.exp3_evaluation --only search
    python -m Analysis3.exp3_evaluation --only search --labels zero_critic
        # re-run only these labels; the cached rows of the others are kept
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .experiment_config import EXPERIMENT_ROOT
from .experiment_utils import load_json
from .models import GaussianPartialTourValueCritic
from .search import search_atsp
from .training_utils import _search_settings

OUTPUT_DIR = Path(EXPERIMENT_ROOT) / "exp3_eval"
DATA = "data/atsp_n20.h5"
TEST = range(500, 1000)
N_DRAWS = 16

# label -> (checkpoint, config providing search/training settings)
RUN_CONFIG = Path(EXPERIMENT_ROOT) / "n20_gaussian_rowcol_pretrained_v2" / "config.json"
CHECKPOINTS = {
    "exp2_supervised": "experiments_analysis2/n20_train4000_gaussian_rowcol_none_lr0.0001/best_model.pt",
    "scratch": f"{EXPERIMENT_ROOT}/n20_gaussian_rowcol_scratch/best_model.pt",
    "pretrained_v2": f"{EXPERIMENT_ROOT}/n20_gaussian_rowcol_pretrained_v2/best_model.pt",
    "continued_batch8": f"{EXPERIMENT_ROOT}/n20_gaussian_rowcol_best_pretrained_24h_batch8/best_model.pt",
    "continued_batch32": f"{EXPERIMENT_ROOT}/n20_gaussian_rowcol_best_pretrained_24h_batch32/best_model.pt",
}


def load_test():
    with h5py.File(DATA, "r") as f:
        matrices = torch.tensor(f["cost_matrix"][TEST.start:TEST.stop], dtype=torch.float32)
        tours = np.asarray(f["tour"][TEST.start:TEST.stop]) if "tour" in f else None
        step_costs = np.asarray(f["step_costs"][TEST.start:TEST.stop], dtype=np.float64)
    return matrices, tours, step_costs


def load_model(label):
    config = load_json(RUN_CONFIG)
    model = GaussianPartialTourValueCritic(**config["model"]["kwargs"])
    checkpoint = torch.load(CHECKPOINTS[label], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, int(checkpoint["epoch"]), config


class ZeroCritic(torch.nn.Module):
    """Reference critic that has learned nothing.

    It predicts a remaining cost of 0, with a negligible standard deviation,
    for every state. The search then compares branches by their known cost
    and completes them greedily by edge cost, so it shows what the search
    achieves without learned values.
    """

    def encode(self, td):
        n = td["cost_matrix"].shape[-1]
        zeros = torch.zeros(1, n, 1)
        return zeros, zeros

    def value_from_embeddings(self, td, row, col):
        k = td["current_node"].shape[0]
        return {"mean": torch.zeros(k), "std": torch.full((k,), 1e-3)}


SEARCH_LABELS = ("nearest_neighbour", *CHECKPOINTS, "zero_critic")


def nearest_neighbour(matrix):
    n = matrix.shape[0]
    current, unvisited, cost = 0, set(range(1, n)), 0.0
    while unvisited:
        nxt = min(unvisited, key=lambda j: (matrix[current, j], j))
        cost += matrix[current, nxt]
        current = nxt
        unvisited.remove(nxt)
    return cost + matrix[current, 0]


def evaluate_search(labels=SEARCH_LABELS):
    matrices, _, step_costs = load_test()
    reference = step_costs.sum(1)
    rows = []
    if "nearest_neighbour" in labels:
        for i, m in enumerate(matrices.numpy()):
            rows.append({"label": "nearest_neighbour", "instance": TEST.start + i,
                         "cost": float(nearest_neighbour(m)), "reference": reference[i]})
    for label in labels:
        if label == "nearest_neighbour":
            continue
        if label == "zero_critic":
            model, epoch, config = ZeroCritic(), None, load_json(RUN_CONFIG)
        else:
            model, epoch, config = load_model(label)
        torch.manual_seed(0)
        # A large epoch places the settings after warm-up, so the predicted
        # standard deviation is used exactly as in post-warm-up validation.
        training = dict(config["training"], std_pretrained=True)
        for i, graph in enumerate(matrices):
            settings = _search_settings(config["search"], training, epoch=10_000,
                                        evaluation=True, seed_offset=i)
            result = search_atsp(model, graph, "none", settings)
            rows.append({"label": label, "instance": TEST.start + i,
                         "cost": float(result["cost"]), "reference": reference[i],
                         "unique_tours": result["unique_tours"],
                         "model_evaluations": result["model_evaluations"],
                         "checkpoint_epoch": epoch})
        print(f"search done: {label}", flush=True)
    frame = pd.DataFrame(rows)
    frame["gap_percent"] = (frame.cost - frame.reference) / frame.reference * 100
    return frame


def evaluate_states():
    matrices, tours, step_costs = load_test()
    if tours is None:
        raise KeyError("The dataset has no 'tour' field.")
    n = matrices.shape[1]
    steps = n - 1
    # state k (k visited cities, k = 1..19): current = tours[:, k-1]
    k = np.arange(1, steps + 1)
    current = torch.tensor(tours[:, :steps], dtype=torch.long)
    visited = torch.zeros(len(tours), steps, n, dtype=torch.bool)
    for kk in range(steps):
        for j in range(kk + 1):
            visited[torch.arange(len(tours)), kk, torch.tensor(tours[:, j])] = True
    target = np.stack([step_costs[:, kk - 1:].sum(1) for kk in k], axis=1)
    frames = []
    for label in CHECKPOINTS:
        model, epoch, _ = load_model(label)
        frame = pd.DataFrame({"instance": np.repeat(list(TEST), steps),
                              "k": np.tile(k, len(tours)),
                              "target": target.reshape(-1)})
        with torch.no_grad():
            for draw in range(N_DRAWS):
                torch.manual_seed(draw)
                means, stds = [], []
                for s in range(0, len(tours), 100):
                    sl = slice(s, s + 100)
                    b = matrices[sl].shape[0]
                    td = {"cost_matrix": matrices[sl],
                          "current_node": current[sl],
                          "start_node": torch.zeros(b, steps, dtype=torch.long),
                          "visited_mask": visited[sl]}
                    out = model.value_from_embeddings(td, model.encode(td))
                    means.append(out["mean"].reshape(-1))
                    stds.append(out["std"].reshape(-1))
                frame[f"mean_{draw}"] = torch.cat(means).numpy()
                frame[f"std_{draw}"] = torch.cat(stds).numpy()
        frame["label"] = label
        frame["checkpoint_epoch"] = epoch
        frames.append(frame)
        print(f"states done: {label}", flush=True)
    return pd.concat(frames, ignore_index=True)


def summarise(search=None, states=None):
    summary = {}
    if search is not None:
        for label, g in search.groupby("label", sort=False):
            summary[f"search/{label}"] = {
                "mean_cost": g.cost.mean(), "mean_gap_percent": g.gap_percent.mean(),
                "median_gap_percent": g.gap_percent.median(),
                "aggregate_gap_percent": (g.cost.sum() / g.reference.sum() - 1) * 100,
                "beat_or_match_reference_percent": (g.gap_percent <= 1e-6).mean() * 100,
            }
    if states is not None:
        for label, g in states.groupby("label", sort=False):
            mean = g.filter(regex=r"^mean_").mean(axis=1)
            err = (mean - g.target) / g.target * 100
            summary[f"states/{label}"] = {
                "mean_abs_percent_error": err.abs().mean(),
                "mean_signed_percent_error": err.mean(),
                "mean_predicted_std": g.filter(regex=r"^std_").mean(axis=1).mean(),
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["search", "states"])
    parser.add_argument("--labels", nargs="+", choices=SEARCH_LABELS,
                        help="search: re-run only these labels and keep the "
                             "cached rows of the others")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    search = states = None
    if args.only in (None, "states"):
        states = evaluate_states()
        states.to_csv(OUTPUT_DIR / "test_state_predictions.csv", index=False)
    if args.only in (None, "search"):
        search = evaluate_search(args.labels or SEARCH_LABELS)
        path = OUTPUT_DIR / "test_search.csv"
        if args.labels and path.exists():
            cached = pd.read_csv(path)
            search = pd.concat([cached[~cached.label.isin(args.labels)], search],
                               ignore_index=True)
        search.to_csv(path, index=False)
    summary = summarise(search, states)
    with open(OUTPUT_DIR / f"summary_{args.only or 'all'}.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
