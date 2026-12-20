"""Compare VROOM level 1 with and without a value-model initial solution."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .experiment3_config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_PATH,
    EXPERIMENT_ROOT,
    MAX_EXCHANGE_CANDIDATES,
    MAX_EXCHANGE_ROUNDS,
    MODEL_NUM_NODES,
    NUM_VEHICLES,
    VEHICLE_CAPACITY,
)
from .models.value_model_solver import solve_vrp_with_value_model
from .models.vroom_solver import solve_vrp_with_vroom
from .run_experiment import (
    _load_model,
    _resolve_device,
    _synchronize,
    _write_json,
)


DEFAULT_RUN_NAME = "vr_n85_multistart_vroom_level1"
VROOM_EXPLORATION_LEVEL = 1
VROOM_THREADS = 1
BEAM_WIDTH = 4
UNCERTAINTY_BETA = 0.0
METRIC_FIELDS = [
    "instance_index",
    "vroom_baseline_cost",
    "vroom_baseline_seconds",
    "value_seed_cost",
    "value_seed_seconds",
    "seeded_vroom_cost",
    "seeded_vroom_seconds",
    "seeded_pipeline_seconds",
    "seeded_vroom_improvement_percent",
    "value_model_encoder_calls",
    "value_model_state_evaluations",
    "vroom_baseline_unassigned_count",
    "seeded_vroom_unassigned_count",
    "multi_start_best_cost",
    "multi_start_best_start",
    "multi_start_best_compute_seconds",
    "multi_start_total_compute_seconds",
    "multi_start_improvement_percent",
    "multi_start_candidates",
    "value_seed_routes",
    "vroom_baseline_routes",
    "seeded_vroom_routes",
]


def _route_cost(matrix: np.ndarray, routes: dict[int, tuple[int, ...]]) -> float:
    total = 0.0
    for route in routes.values():
        if route:
            total += matrix[0, route[0]]
            total += sum(
                matrix[left, right] for left, right in zip(route, route[1:])
            )
            total += matrix[route[-1], 0]
    return float(total)


def _validate_complete_routes(
    routes: dict[int, tuple[int, ...]],
    num_nodes: int,
    num_vehicles: int,
    vehicle_capacity: int,
) -> None:
    if set(routes) != set(range(num_vehicles)):
        raise ValueError("Value model must provide exactly one route per vehicle.")
    all_nodes = []
    for route in routes.values():
        if len(route) > vehicle_capacity:
            raise ValueError("Value-model initial route exceeds vehicle capacity.")
        all_nodes.extend(route)
    if sorted(all_nodes) != list(range(1, num_nodes)):
        raise ValueError(
            "Value-model routes must assign every customer exactly once."
        )


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _statistics(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "total": float(array.sum()),
    }


def _model_seed_configurations(beam_width: int) -> list[tuple[int, float]]:
    widths = dict.fromkeys((1, beam_width, beam_width * 2))
    configurations = [(width, 0.0) for width in widths]
    configurations.append((beam_width, 1.0))
    return list(dict.fromkeys(configurations))


def _summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("No experiment results are available to summarize.")
    baseline_costs = [float(row["vroom_baseline_cost"]) for row in rows]
    seed_costs = [float(row["value_seed_cost"]) for row in rows]
    seeded_costs = [float(row["seeded_vroom_cost"]) for row in rows]
    baseline_times = [float(row["vroom_baseline_seconds"]) for row in rows]
    seed_times = [float(row["value_seed_seconds"]) for row in rows]
    seeded_times = [float(row["seeded_vroom_seconds"]) for row in rows]
    pipeline_times = [float(row["seeded_pipeline_seconds"]) for row in rows]
    multi_start_costs = [float(row["multi_start_best_cost"]) for row in rows]
    multi_start_times = [
        float(row["multi_start_best_compute_seconds"]) for row in rows
    ]
    multi_start_total_times = [
        float(row["multi_start_total_compute_seconds"]) for row in rows
    ]
    if any(cost <= 0 for cost in baseline_costs):
        raise ValueError("Percentage gaps require strictly positive baseline costs.")

    def mean_gap(candidate: list[float], reference: list[float]) -> float:
        if any(cost <= 0 for cost in reference):
            raise ValueError("Percentage gaps require strictly positive baseline costs.")
        return float(np.mean([
            (cost - base) / base * 100
            for cost, base in zip(candidate, reference)
        ]))

    def mean_improvement(candidate: list[float], reference: list[float]) -> float:
        return float(np.mean([
            (base - cost) / base * 100
            for cost, base in zip(candidate, reference)
        ]))

    baseline_total = sum(baseline_costs)
    candidate_results: dict[str, dict[str, list[float]]] = {}
    selected_start_counts: dict[str, int] = {}
    for row in rows:
        selected_start = row["multi_start_best_start"]
        selected_start_counts[selected_start] = (
            selected_start_counts.get(selected_start, 0) + 1
        )
        for candidate in json.loads(row["multi_start_candidates"]):
            name = candidate["start"]
            result = candidate_results.setdefault(
                name,
                {"cost": [], "compute_seconds": []},
            )
            result["cost"].append(float(candidate["cost"]))
            result["compute_seconds"].append(
                float(candidate["compute_seconds"])
            )

    multi_start_candidate_summary = {
        name: {
            "cost": _statistics(result["cost"]),
            "compute_seconds": _statistics(result["compute_seconds"]),
        }
        for name, result in candidate_results.items()
    }

    return {
        "instances_completed": len(rows),
        "vroom_exploration_level": VROOM_EXPLORATION_LEVEL,
        "vroom_baseline": {
            "cost": _statistics(baseline_costs),
            "compute_seconds": _statistics(baseline_times),
            "unassigned_customers": sum(
                int(row["vroom_baseline_unassigned_count"]) for row in rows
            ),
        },
        "value_model_initial_solution": {
            "cost": _statistics(seed_costs),
            "compute_seconds": _statistics(seed_times),
            "mean_cost_gap_percent_vs_vroom_baseline": mean_gap(
                seed_costs, baseline_costs
            ),
        },
        "vroom_from_value_model_initial_solution": {
            "cost": _statistics(seeded_costs),
            "vroom_compute_seconds": _statistics(seeded_times),
            "end_to_end_compute_seconds": _statistics(pipeline_times),
            "unassigned_customers": sum(
                int(row["seeded_vroom_unassigned_count"]) for row in rows
            ),
            "mean_cost_gap_percent_vs_vroom_baseline": mean_gap(
                seeded_costs, baseline_costs
            ),
            "total_cost_gap_percent_vs_vroom_baseline": float(
                (sum(seeded_costs) / baseline_total - 1) * 100
            ),
            "instances_better_than_vroom_baseline": sum(
                seeded < baseline
                for seeded, baseline in zip(seeded_costs, baseline_costs)
            ),
        },
        "value_seed_cost_improvement_percent_vs_seed": mean_improvement(
            seeded_costs, seed_costs
        ),
        "multi_start_vroom": {
            "cost": _statistics(multi_start_costs),
            "selected_start_counts": selected_start_counts,
            "best_candidate_compute_seconds": _statistics(multi_start_times),
            "total_compute_seconds": _statistics(multi_start_total_times),
            "mean_cost_gap_percent_vs_vroom_baseline": mean_gap(
                multi_start_costs, baseline_costs
            ),
            "total_cost_gap_percent_vs_vroom_baseline": float(
                (sum(multi_start_costs) / baseline_total - 1) * 100
            ),
            "instances_better_than_vroom_baseline": sum(
                best < baseline
                for best, baseline in zip(multi_start_costs, baseline_costs)
            ),
            "candidates": multi_start_candidate_summary,
        },
    }


def run_experiment(
    *,
    dataset: str = DEFAULT_DATASET_PATH,
    checkpoint: str = DEFAULT_CHECKPOINT_PATH,
    output_root: str = EXPERIMENT_ROOT,
    run_name: str = DEFAULT_RUN_NAME,
    start_index: int = 0,
    limit: int | None = None,
    device_name: str = "auto",
    beam_width: int = BEAM_WIDTH,
    max_exchange_rounds: int = MAX_EXCHANGE_ROUNDS,
    max_exchange_candidates: int = MAX_EXCHANGE_CANDIDATES,
    resume: bool = False,
) -> Path:
    dataset_path = Path(dataset).resolve()
    checkpoint_path = Path(checkpoint).resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"VR dataset not found: {dataset_path}")
    if start_index < 0:
        raise ValueError("start_index must be non-negative.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when provided.")
    if beam_width < 1:
        raise ValueError("beam_width must be positive.")
    if max_exchange_rounds < 0 or max_exchange_candidates < 1:
        raise ValueError("Exchange rounds must be non-negative and candidate limit positive.")

    device = _resolve_device(device_name)
    model_started = time.perf_counter()
    value_model, model_metadata = _load_model(checkpoint_path, device)
    _synchronize(device)
    model_load_seconds = time.perf_counter() - model_started

    with h5py.File(dataset_path, "r") as data_file:
        if "cost_matrix" not in data_file:
            raise ValueError(f"{dataset_path} does not contain 'cost_matrix'.")
        matrices = data_file["cost_matrix"]
        if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
            raise ValueError("cost_matrix dataset must have shape [N, nodes, nodes].")
        available = int(matrices.shape[0])
        if start_index >= available:
            raise ValueError(
                f"start_index={start_index} is outside the dataset of {available} instances."
            )
        instance_count = min(
            limit if limit is not None else available - start_index,
            available - start_index,
        )
        end_index = start_index + instance_count
        config = {
            "run_name": run_name,
            "dataset_path": str(dataset_path),
            "instance_start": start_index,
            "instance_count": instance_count,
            "checkpoint": str(checkpoint_path),
            "checkpoint_metadata": model_metadata,
            "device": str(device),
            "num_vehicles": NUM_VEHICLES,
            "vehicle_capacity": VEHICLE_CAPACITY,
            "model_num_nodes": MODEL_NUM_NODES,
            "beam_width": beam_width,
            "uncertainty_beta": UNCERTAINTY_BETA,
            "max_exchange_rounds": max_exchange_rounds,
            "max_exchange_candidates": max_exchange_candidates,
            "vroom_exploration_level": VROOM_EXPLORATION_LEVEL,
            "vroom_threads": VROOM_THREADS,
            "comparison": (
                "Best of default VROOM, default VROOM routes reoptimized at "
                "level 1, and multiple value-model route initializations "
                "optimized at level 1"
            ),
            "model_seed_configurations": [
                {"beam_width": width, "uncertainty_beta": beta}
                for width, beta in _model_seed_configurations(beam_width)
            ],
        }

        run_dir = Path(output_root) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path = run_dir / "config.json"
        metrics_path = run_dir / "metrics.csv"
        summary_path = run_dir / "summary.json"
        if config_path.exists():
            if not resume:
                raise FileExistsError(
                    f"{run_dir} already contains an experiment; use --resume "
                    "or choose a new --run-name."
                )
            with config_path.open("r", encoding="utf-8") as file:
                if json.load(file) != config:
                    raise ValueError(
                        "Cannot resume: the saved experiment configuration differs."
                    )
        else:
            if resume:
                raise ValueError("Cannot resume because config.json is missing.")
            if metrics_path.exists() or summary_path.exists():
                raise FileExistsError(
                    "Experiment output exists without config.json; choose a new run name."
                )
            _write_json(config_path, config)

        existing_rows = _read_rows(metrics_path)
        completed = {int(row["instance_index"]) for row in existing_rows}
        mode = "a" if metrics_path.exists() else "w"
        with metrics_path.open(mode, newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
            if not metrics_path.stat().st_size:
                writer.writeheader()
                metrics_file.flush()

            print(
                f"Experiment {run_name}: instances {start_index}-{end_index - 1} "
                f"| device={device} | VROOM level={VROOM_EXPLORATION_LEVEL}"
            )
            for instance_index in range(start_index, end_index):
                if instance_index in completed:
                    continue
                matrix = np.asarray(matrices[instance_index], dtype=np.float64)

                baseline_started = time.perf_counter()
                baseline = solve_vrp_with_vroom(
                    matrix,
                    num_vehicles=NUM_VEHICLES,
                    vehicle_capacity=VEHICLE_CAPACITY,
                    exploration_level=VROOM_EXPLORATION_LEVEL,
                    nb_threads=VROOM_THREADS,
                )
                baseline_seconds = time.perf_counter() - baseline_started

                candidates = [
                    {
                        "start": "vroom_default",
                        "cost": baseline.total_cost,
                        "compute_seconds": baseline_seconds,
                        "routes": baseline.routes,
                    }
                ]
                multi_start_started = time.perf_counter()
                if not baseline.unassigned_nodes:
                    default_polish_started = time.perf_counter()
                    polished_default = solve_vrp_with_vroom(
                        matrix,
                        num_vehicles=NUM_VEHICLES,
                        vehicle_capacity=VEHICLE_CAPACITY,
                        exploration_level=VROOM_EXPLORATION_LEVEL,
                        nb_threads=VROOM_THREADS,
                        initial_routes=baseline.routes,
                    )
                    default_polish_seconds = (
                        time.perf_counter() - default_polish_started
                    )
                    candidates.append(
                        {
                            "start": "vroom_default_reoptimized",
                            "cost": polished_default.total_cost,
                            "compute_seconds": default_polish_seconds,
                            "routes": polished_default.routes,
                        }
                    )

                seed = None
                seed_seconds = 0.0
                seed_cost = 0.0
                seeded = None
                seeded_seconds = 0.0
                model_seed_seconds = 0.0
                for seed_width, uncertainty_beta in _model_seed_configurations(
                    beam_width
                ):
                    _synchronize(device)
                    seed_started = time.perf_counter()
                    model_seed = solve_vrp_with_value_model(
                        matrix,
                        value_model,
                        num_vehicles=NUM_VEHICLES,
                        vehicle_capacity=VEHICLE_CAPACITY,
                        model_num_nodes=MODEL_NUM_NODES,
                        beam_width=seed_width,
                        uncertainty_beta=uncertainty_beta,
                        max_exchange_rounds=max_exchange_rounds,
                        max_exchange_candidates=max_exchange_candidates,
                    )
                    _synchronize(device)
                    model_seed_seconds = time.perf_counter() - seed_started
                    model_seed_cost = _route_cost(matrix, model_seed.routes)
                    _validate_complete_routes(
                        model_seed.routes,
                        matrix.shape[0],
                        NUM_VEHICLES,
                        VEHICLE_CAPACITY,
                    )

                    vroom_seed_started = time.perf_counter()
                    optimized_seed = solve_vrp_with_vroom(
                        matrix,
                        num_vehicles=NUM_VEHICLES,
                        vehicle_capacity=VEHICLE_CAPACITY,
                        exploration_level=VROOM_EXPLORATION_LEVEL,
                        nb_threads=VROOM_THREADS,
                        initial_routes=model_seed.routes,
                    )
                    vroom_seed_seconds = (
                        time.perf_counter() - vroom_seed_started
                    )
                    seed_label = (
                        f"model_bw{seed_width}_beta{uncertainty_beta:g}"
                    )
                    candidates.append(
                        {
                            "start": seed_label,
                            "cost": optimized_seed.total_cost,
                            "compute_seconds": (
                                model_seed_seconds + vroom_seed_seconds
                            ),
                            "routes": optimized_seed.routes,
                            "seed_cost": model_seed_cost,
                        }
                    )
                    if seed_width == beam_width and uncertainty_beta == UNCERTAINTY_BETA:
                        seed = model_seed
                        seed_seconds = model_seed_seconds
                        seed_cost = model_seed_cost
                        seeded = optimized_seed
                        seeded_seconds = vroom_seed_seconds

                if seed is None or seeded is None:
                    raise RuntimeError(
                        "The configured default model seed was not evaluated."
                    )
                multi_start_seconds = time.perf_counter() - multi_start_started
                best_candidate = min(
                    candidates,
                    key=lambda candidate: (
                        candidate["cost"],
                        candidate["start"],
                    ),
                )

                baseline_cost = baseline.total_cost
                if baseline_cost <= 0:
                    raise ValueError(
                        f"Instance {instance_index} has non-positive baseline cost."
                    )
                pipeline_seconds = seed_seconds + seeded_seconds
                improvement = (seed_cost - seeded.total_cost) / seed_cost * 100
                multi_start_improvement = (
                    (baseline_cost - best_candidate["cost"])
                    / baseline_cost
                    * 100
                )
                row = {
                    "instance_index": instance_index,
                    "vroom_baseline_cost": baseline_cost,
                    "vroom_baseline_seconds": baseline_seconds,
                    "value_seed_cost": seed_cost,
                    "value_seed_seconds": seed_seconds,
                    "seeded_vroom_cost": seeded.total_cost,
                    "seeded_vroom_seconds": seeded_seconds,
                    "seeded_pipeline_seconds": pipeline_seconds,
                    "seeded_vroom_improvement_percent": improvement,
                    "value_model_encoder_calls": seed.encoder_calls,
                    "value_model_state_evaluations": seed.model_evaluations,
                    "vroom_baseline_unassigned_count": len(
                        baseline.unassigned_nodes
                    ),
                    "seeded_vroom_unassigned_count": len(seeded.unassigned_nodes),
                    "multi_start_best_cost": best_candidate["cost"],
                    "multi_start_best_start": best_candidate["start"],
                    "multi_start_best_compute_seconds": best_candidate[
                        "compute_seconds"
                    ],
                    "multi_start_total_compute_seconds": (
                        baseline_seconds + multi_start_seconds
                    ),
                    "multi_start_improvement_percent": multi_start_improvement,
                    "multi_start_candidates": json.dumps(
                        [
                            {
                                key: value
                                for key, value in candidate.items()
                                if key != "routes"
                            }
                            for candidate in candidates
                        ],
                        sort_keys=True,
                    ),
                    "value_seed_routes": json.dumps(seed.routes, sort_keys=True),
                    "vroom_baseline_routes": json.dumps(
                        baseline.routes, sort_keys=True
                    ),
                    "seeded_vroom_routes": json.dumps(
                        seeded.routes, sort_keys=True
                    ),
                }
                writer.writerow(row)
                metrics_file.flush()
                print(
                    f"  instance {instance_index}: VROOM={baseline_cost:.4f}, "
                    f"model-seeded VROOM={seeded.total_cost:.4f} "
                    f"({improvement:+.2f}% from seed), "
                    f"multi-start best={best_candidate['cost']:.4f} "
                    f"from {best_candidate['start']} "
                    f"({multi_start_improvement:+.2f}% vs default)"
                )

        summary = _summarize(_read_rows(metrics_path))
        summary.update(
            {
                "run_name": run_name,
                "checkpoint": model_metadata,
                "device": str(device),
                "model_load_seconds": model_load_seconds,
                "metrics_path": str(metrics_path.resolve()),
            }
        )
        _write_json(summary_path, summary)
        print(f"Saved results to {run_dir.resolve()}")
        return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output-root", default=EXPERIMENT_ROOT)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--beam-width", type=int, default=BEAM_WIDTH)
    parser.add_argument("--max-exchange-rounds", type=int, default=MAX_EXCHANGE_ROUNDS)
    parser.add_argument(
        "--max-exchange-candidates",
        type=int,
        default=MAX_EXCHANGE_CANDIDATES,
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_experiment(
        dataset=args.dataset,
        checkpoint=args.checkpoint,
        output_root=args.output_root,
        run_name=args.run_name,
        start_index=args.start_index,
        limit=args.limit,
        device_name=args.device,
        beam_width=args.beam_width,
        max_exchange_rounds=args.max_exchange_rounds,
        max_exchange_candidates=args.max_exchange_candidates,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
