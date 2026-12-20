"""Share of a thesis tree search spent in the prediction head.

Complements ``python -m Analysis4.exp4_budget timing`` (``head_timing.json``),
which times the head and a whole tree search separately. Here the head
(``value_from_embeddings``) is timed inside the tree search itself. Same setup:
first pair of the initial routes of each of the 20 evaluation instances,
trained critic, one CPU thread, beam 4 + 8 simulations (K = 12), five tree
searches per instance.

    python -m Analysis4.exp4_head_share

Writes ``experiment4_budget/head_share.json``. Added 2026-12-20 for the
author's comment on the Experiment 4 search cost.
"""
import json
import os
import platform
from time import perf_counter

import numpy as np
import torch

from . import solver
from .exp4_budget import (OUT_DIR, _context_nodes, _encode, _instance_costs, construct,
                          load_critic)
from .samples import DEFAULT_DATASET_PATH, load_or_create_dataset

TREE_REPEATS = 5


def main():
    torch.set_num_threads(1)
    stats = {"seconds": 0.0, "calls": 0, "states": 0}
    original = solver._SearchEvaluator.value_from_embeddings

    def timed(self, *args):
        start = perf_counter()
        out = original(self, *args)
        stats["seconds"] += perf_counter() - start
        stats["calls"] += 1
        stats["states"] += int(args[1].shape[0])
        return out

    solver._SearchEvaluator.value_from_embeddings = timed
    matrix, _, evaluation = load_or_create_dataset(DEFAULT_DATASET_PATH)
    critic = load_critic("trained")
    rows = []
    try:
        for index, nodes in enumerate(evaluation):
            costs = _instance_costs(matrix, nodes)
            left, right = solver.initial_routes(costs)[:2]
            _, right_exchange = solver.select_exchange_nodes(costs, left, right)
            context = _context_nodes(costs, set(left) | set(right_exchange))
            local = {node: i for i, node in enumerate(context)}
            m = torch.tensor(costs[np.ix_(context, context)], dtype=torch.float32)
            active = tuple(sorted(local[c] for c in left))
            with torch.no_grad():
                evaluator = _encode(critic, m, 80_000 + index)
                construct(evaluator, m, active, 12, 1)  # warm-up
                for r in range(TREE_REPEATS):
                    stats.update(seconds=0.0, calls=0, states=0)
                    start = perf_counter()
                    _, used = construct(evaluator, m, active, 12, 90_000 + 10 * index + r)
                    rows.append({"index": index, "total_s": perf_counter() - start,
                                 "head_s": stats["seconds"], "calls": stats["calls"],
                                 "states": stats["states"], "evaluations": used})
            print(f"head share: instance {index + 1}/20", flush=True)
    finally:
        solver._SearchEvaluator.value_from_embeddings = original

    total = np.array([r["total_s"] for r in rows])
    head = np.array([r["head_s"] for r in rows])
    calls = np.array([r["calls"] for r in rows])
    states = np.array([r["states"] for r in rows])
    evaluations = np.array([r["evaluations"] for r in rows])
    summary = {
        "tree_searches": len(rows),
        "median_tree_search_s": float(np.median(total)),
        "median_head_s": float(np.median(head)),
        "head_share_of_tree_search": float(head.sum() / total.sum()),
        "median_head_calls": float(np.median(calls)),
        "states_per_call": float(states.sum() / calls.sum()),
        "median_value_evaluations": float(np.median(evaluations)),
        "head_s_per_call": float(head.sum() / calls.sum()),
        "head_s_per_state": float(head.sum() / states.sum()),
        "tree_search_s_per_evaluation": float(total.sum() / evaluations.sum()),
    }
    result = {"machine": platform.platform(), "torch_threads": torch.get_num_threads(),
              "load_average": os.getloadavg(), "tree_repeats": TREE_REPEATS,
              "summary": summary, "tree_searches": rows}
    (OUT_DIR / "head_share.json").write_text(json.dumps(result, indent=1))
    for key, value in summary.items():
        print(f"{key:30s} {value:.6g}")


if __name__ == "__main__":
    main()
