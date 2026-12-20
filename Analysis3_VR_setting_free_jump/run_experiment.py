"""Train the Analysis3 TSP evaluator online during VROOM-like VR search."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from Analysis3.experiment_config import MODELS
from Analysis3.models import create_model, initialize_from_pretraining
from Analysis3.search import SearchConfig, search_atsp
from Analysis3.state_utils import normalize_cost_matrix
from Analysis3.training_utils import (
    _predict_samples_for_batch,
    collect_completion_targets,
)
from vrp_shared.data_generation.data_generation import generate_cost_matrix
from vrp_shared.models.value_model_solver import (
    _build_candidate_pools,
    _initial_partition,
)

from .experiment_config import (
    BASE_CHECKPOINT,
    BASE_SEED,
    EVALUATIONS_PER_INSTANCE,
    EXPERIMENT_ROOT,
    FREE_JUMP_RUN_NAME,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    MAX_TRAINING_STATES_PER_ROUTE,
    MCTS_MAX_CHILDREN,
    MCTS_SIMULATIONS_PER_ROUTE,
    MCTS_STATE_EVALUATION_BUDGET,
    MCTS_TREE_DEPTH,
    NUM_INSTANCES,
    NUM_NODES,
    RESET_MODEL_PER_INSTANCE,
    STANDARD_RUN_NAME,
    VEHICLE_CAPACITY,
    NUM_VEHICLES,
)
from .model import GaussianFreeJumpValueCritic
from .reward import free_jump_route_cost

MODEL_NUM_NODES = 20
NORMALIZATION = "none"
CSV_FIELDS = [
    "instance_id",
    "evaluation",
    "vehicle_left",
    "vehicle_right",
    "node_left",
    "node_right",
    "accepted",
    "current_score",
    "candidate_score",
    "training_nll",
    "training_mae",
    "training_states",
    "mcts_simulations",
    "model_evaluations",
    "elapsed_seconds",
]


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_model(objective: str, checkpoint: str, device: torch.device):
    base = create_model(MODELS["gaussian_rowcol"]).to(device)
    initialize_from_pretraining(
        base,
        {
            "mode": "full",
            "checkpoint": checkpoint,
            "strict": True,
            "allow_mean_only": False,
        },
    )
    if objective == "free_jump":
        return GaussianFreeJumpValueCritic(base).to(device)
    if objective == "standard":
        return base
    raise ValueError(f"Unknown objective {objective!r}.")


def _route_search(
    *,
    matrix: np.ndarray,
    pool: tuple[int, ...],
    assigned_route: tuple[int, ...],
    model,
    objective: str,
    device: torch.device,
    simulations: int,
    seed: int,
    max_training_states: int,
) -> dict[str, Any]:
    local_nodes = (0,) + tuple(pool)
    if not 2 <= len(local_nodes) <= MODEL_NUM_NODES:
        raise ValueError(
            f"Expected between 2 and {MODEL_NUM_NODES} local nodes including "
            f"the depot, received {len(local_nodes)}."
        )
    local_index = {node: index for index, node in enumerate(local_nodes)}
    try:
        active_nodes = tuple(local_index[node] for node in assigned_route)
    except KeyError as exc:
        raise ValueError(
            f"Assigned customer {exc.args[0]} is outside this vehicle's candidate pool."
        ) from exc

    local_matrix_np = matrix[np.ix_(local_nodes, local_nodes)].astype(np.float32)
    local_matrix = torch.as_tensor(
        local_matrix_np,
        dtype=torch.float32,
        device=device,
    )
    search_config = SearchConfig(
        num_simulations=simulations,
        max_tree_depth=min(MCTS_TREE_DEPTH, len(active_nodes)),
        max_children=MCTS_MAX_CHILDREN,
        max_state_evaluations=MCTS_STATE_EVALUATION_BUDGET,
        epsilon_rollout=0.15,
        epsilon_tree=0.05,
        uncertainty_beta=0.0,
        uct_exploration=2.0,
        critic_prior_weight=1.0,
        start_node=0,
        seed=seed,
        active_nodes=active_nodes,
        free_jump=(objective == "free_jump"),
    )
    result = search_atsp(
        model,
        local_matrix,
        normalization=NORMALIZATION,
        config=search_config,
    )
    rollout_tours = result["rollout_tours"]
    samples = collect_completion_targets(
        local_matrix,
        rollout_tours,
        max_training_states,
        random.Random(seed + 13),
        active_nodes=active_nodes,
        free_jump=(objective == "free_jump"),
    )
    local_route = result["tour"].detach().cpu().tolist()
    if not local_route or local_route[0] != 0:
        raise RuntimeError("MCTS returned a route without the depot as its start.")
    global_route = tuple(local_nodes[index] for index in local_route[1:])
    route_edges = [
        float(matrix[0, global_route[0]]),
        *(
            float(matrix[global_route[index], global_route[index + 1]])
            for index in range(len(global_route) - 1)
        ),
        float(matrix[global_route[-1], 0]),
    ]
    objective_cost = (
        free_jump_route_cost(route_edges)
        if objective == "free_jump"
        else sum(route_edges)
    )
    if not np.isclose(objective_cost, float(result["cost"]), rtol=1e-5, atol=1e-5):
        raise RuntimeError(
            "MCTS route cost disagrees with the independently evaluated objective."
        )
    return {
        "route": global_route,
        "objective_cost": objective_cost,
        "matrix": local_matrix,
        "samples": samples,
        "simulations": result["num_simulations"],
        "model_evaluations": result["model_evaluations"],
        "unique_tours": result["unique_tours"],
    }


def _train_from_search_results(
    model,
    optimizer,
    search_results: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, float]:
    matrices = torch.stack([item["matrix"] for item in search_results])
    normalized, _ = normalize_cost_matrix(matrices, NORMALIZATION)
    sample_lists = [item["samples"] for item in search_results]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_info = _predict_samples_for_batch(model, normalized, sample_lists)
    if not torch.isfinite(loss_info["loss"]):
        raise FloatingPointError("Non-finite MCTS value-training loss.")
    loss_info["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
    optimizer.step()
    return {
        "nll": float(loss_info["loss"].detach().cpu().item()),
        "mae": float(loss_info["mean_absolute_error"].detach().cpu().item()),
        "num_states": int(loss_info["num_states"]),
    }


def _feasible_swaps(
    routes: list[tuple[int, ...]],
    pools: list[tuple[int, ...]],
) -> list[tuple[int, int, int, int]]:
    swaps = []
    pool_sets = [set(pool) for pool in pools]
    for left in range(len(routes)):
        for right in range(left + 1, len(routes)):
            for left_node in routes[left]:
                for right_node in routes[right]:
                    if (
                        right_node in pool_sets[left]
                        and left_node in pool_sets[right]
                    ):
                        swaps.append((left, right, left_node, right_node))
    return swaps


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def _run_instance(
    *,
    instance_id: int,
    matrix: np.ndarray,
    num_vehicles: int,
    vehicle_capacity: int,
    model,
    optimizer,
    objective: str,
    evaluations: int,
    simulations: int,
    max_training_states: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    routes = [
        tuple(route)
        for route in _initial_partition(
            matrix,
            num_vehicles=num_vehicles,
            vehicle_capacity=vehicle_capacity,
        )
    ]
    all_customers = sorted(node for route in routes for node in route)
    if all_customers != list(range(1, matrix.shape[0])):
        raise RuntimeError(f"Initial partition failed for instance {instance_id}.")
    pools = _build_candidate_pools(
        matrix,
        [list(route) for route in routes],
        MODEL_NUM_NODES,
    )
    rng = random.Random(seed)
    rows = []

    initial_results = [
        _route_search(
            matrix=matrix,
            pool=pools[vehicle],
            assigned_route=routes[vehicle],
            model=model,
            objective=objective,
            device=device,
            simulations=simulations,
            seed=seed + vehicle,
            max_training_states=max_training_states,
        )
        for vehicle in range(num_vehicles)
    ]
    routes = [item["route"] for item in initial_results]
    route_scores = [item["objective_cost"] for item in initial_results]
    initial_training = _train_from_search_results(
        model, optimizer, initial_results, device
    )
    rows.append({
        "instance_id": instance_id,
        "evaluation": 0,
        "vehicle_left": "",
        "vehicle_right": "",
        "node_left": "",
        "node_right": "",
        "accepted": "",
        "current_score": float(sum(route_scores)),
        "candidate_score": "",
        "training_nll": initial_training["nll"],
        "training_mae": initial_training["mae"],
        "training_states": initial_training["num_states"],
        "mcts_simulations": sum(item["simulations"] for item in initial_results),
        "model_evaluations": sum(
            item["model_evaluations"] for item in initial_results
        ),
        "elapsed_seconds": 0.0,
    })

    accepted_swaps = 0
    total_model_evaluations = sum(item["model_evaluations"] for item in initial_results)
    best_score = float(sum(route_scores))
    for evaluation in range(1, evaluations + 1):
        started = time.perf_counter()
        swaps = _feasible_swaps(routes, pools)
        if not swaps:
            raise RuntimeError(
                f"No feasible overlapping-pool swaps remain for instance {instance_id}."
            )
        left, right, left_node, right_node = rng.choice(swaps)
        candidate_left = tuple(
            node for node in routes[left] if node != left_node
        ) + (right_node,)
        candidate_right = tuple(
            node for node in routes[right] if node != right_node
        ) + (left_node,)
        left_result = _route_search(
            matrix=matrix,
            pool=pools[left],
            assigned_route=candidate_left,
            model=model,
            objective=objective,
            device=device,
            simulations=simulations,
            seed=seed + 1009 * evaluation + left,
            max_training_states=max_training_states,
        )
        right_result = _route_search(
            matrix=matrix,
            pool=pools[right],
            assigned_route=candidate_right,
            model=model,
            objective=objective,
            device=device,
            simulations=simulations,
            seed=seed + 1009 * evaluation + right,
            max_training_states=max_training_states,
        )
        candidate_pair_score = (
            left_result["objective_cost"] + right_result["objective_cost"]
        )
        current_pair_score = route_scores[left] + route_scores[right]
        accepted = candidate_pair_score < current_pair_score - 1e-9
        training = _train_from_search_results(
            model,
            optimizer,
            [left_result, right_result],
            device,
        )
        total_model_evaluations += (
            left_result["model_evaluations"] + right_result["model_evaluations"]
        )
        if accepted:
            routes[left] = left_result["route"]
            routes[right] = right_result["route"]
            route_scores[left] = left_result["objective_cost"]
            route_scores[right] = right_result["objective_cost"]
            accepted_swaps += 1
        current_score = float(sum(route_scores))
        best_score = min(best_score, current_score)
        rows.append({
            "instance_id": instance_id,
            "evaluation": evaluation,
            "vehicle_left": left,
            "vehicle_right": right,
            "node_left": left_node,
            "node_right": right_node,
            "accepted": int(accepted),
            "current_score": current_score,
            "candidate_score": candidate_pair_score,
            "training_nll": training["nll"],
            "training_mae": training["mae"],
            "training_states": training["num_states"],
            "mcts_simulations": left_result["simulations"] + right_result["simulations"],
            "model_evaluations": (
                left_result["model_evaluations"]
                + right_result["model_evaluations"]
            ),
            "elapsed_seconds": time.perf_counter() - started,
        })

    complete_nodes = sorted(node for route in routes for node in route)
    if complete_nodes != list(range(1, matrix.shape[0])):
        raise RuntimeError(f"Search produced an invalid final plan for instance {instance_id}.")
    return {
        "instance_id": instance_id,
        "initial_score": float(sum(item["objective_cost"] for item in initial_results)),
        "final_score": float(sum(route_scores)),
        "best_score": best_score,
        "accepted_swaps": accepted_swaps,
        "evaluations": evaluations,
        "route_scores": route_scores,
        "routes": [list(route) for route in routes],
        "model_evaluations": total_model_evaluations,
    }, rows


RESUME_CHECKED_KEYS = (
    "objective",
    "num_nodes",
    "num_vehicles",
    "vehicle_capacity",
    "evaluations_per_instance",
    "mcts_simulations_per_route",
    "mcts_tree_depth",
    "mcts_max_children",
    "max_training_states_per_route",
    "learning_rate",
    "reset_model_per_instance",
)


def _summary_from_metrics(metrics_path: Path) -> dict[str, Any]:
    """Per-instance initial/final scores and accepted swaps from metrics.csv."""
    initial: dict[int, float] = {}
    final: dict[int, float] = {}
    accepted: dict[int, int] = {}
    with metrics_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            instance = int(row["instance_id"])
            score = float(row["current_score"])
            if row["evaluation"] == "0":
                initial[instance] = score
                accepted[instance] = 0
            elif row["accepted"] == "1":
                accepted[instance] += 1
            final[instance] = score
    instances = sorted(initial)
    return {
        "instances_completed": len(instances),
        "mean_initial_score": float(np.mean([initial[i] for i in instances])),
        "mean_final_score": float(np.mean([final[i] for i in instances])),
        "mean_accepted_swaps": float(np.mean([accepted[i] for i in instances])),
    }


def run_experiment(
    *,
    output_root: str = EXPERIMENT_ROOT,
    run_name: str | None = None,
    checkpoint: str = BASE_CHECKPOINT,
    objective: str = "free_jump",
    num_instances: int = NUM_INSTANCES,
    num_nodes: int = NUM_NODES,
    num_vehicles: int = NUM_VEHICLES,
    vehicle_capacity: int = VEHICLE_CAPACITY,
    evaluations_per_instance: int = EVALUATIONS_PER_INSTANCE,
    simulations_per_route: int = MCTS_SIMULATIONS_PER_ROUTE,
    max_training_states_per_route: int = MAX_TRAINING_STATES_PER_ROUTE,
    seed: int = BASE_SEED,
    reset_model_per_instance: bool = RESET_MODEL_PER_INSTANCE,
    device_name: str = "auto",
    resume: bool = False,
) -> Path:
    if objective not in {"standard", "free_jump"}:
        raise ValueError("objective must be 'standard' or 'free_jump'.")
    if run_name is None:
        run_name = (
            FREE_JUMP_RUN_NAME
            if objective == "free_jump"
            else STANDARD_RUN_NAME
        )
    if num_instances < 1 or num_nodes < 3 or num_vehicles < 2:
        raise ValueError("Invalid instance or fleet size.")
    if num_nodes - 1 != num_vehicles * vehicle_capacity:
        raise ValueError("All vehicles must have exactly vehicle_capacity customers.")
    if evaluations_per_instance < 0 or simulations_per_route < 1:
        raise ValueError("Evaluation and simulation counts are invalid.")
    if max_training_states_per_route < 1:
        raise ValueError("max_training_states_per_route must be positive.")
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Analysis3 checkpoint not found: {checkpoint_path}")

    device = _resolve_device(device_name)
    output_dir = Path(output_root) / run_name
    if resume:
        return _resume_experiment(
            output_dir=output_dir,
            checkpoint_path=checkpoint_path,
            expected={
                "objective": objective,
                "num_nodes": num_nodes,
                "num_vehicles": num_vehicles,
                "vehicle_capacity": vehicle_capacity,
                "evaluations_per_instance": evaluations_per_instance,
                "mcts_simulations_per_route": simulations_per_route,
                "mcts_tree_depth": MCTS_TREE_DEPTH,
                "mcts_max_children": MCTS_MAX_CHILDREN,
                "max_training_states_per_route": max_training_states_per_route,
                "learning_rate": LEARNING_RATE,
                "reset_model_per_instance": reset_model_per_instance,
            },
            num_instances=num_instances,
            seed=seed,
            device=device,
        )
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists; choose a different --run-name "
            "or pass --resume."
        )
    output_dir.mkdir(parents=True)

    config = {
        "run_name": run_name,
        "checkpoint": str(checkpoint_path),
        "objective": objective,
        "free_jump_definition": (
            "per vehicle: sum(route edges) - max(route edge)"
            if objective == "free_jump" else None
        ),
        "num_instances": num_instances,
        "num_nodes": num_nodes,
        "num_vehicles": num_vehicles,
        "vehicle_capacity": vehicle_capacity,
        "evaluations_per_instance": evaluations_per_instance,
        "mcts_simulations_per_route": simulations_per_route,
        "mcts_tree_depth": MCTS_TREE_DEPTH,
        "mcts_max_children": MCTS_MAX_CHILDREN,
        "max_training_states_per_route": max_training_states_per_route,
        "learning_rate": LEARNING_RATE,
        "reset_model_per_instance": reset_model_per_instance,
        "device": str(device),
        "data": "synthetic directed metric matrices, seeded per instance",
        "partition": "vrp_shared value-solver nearest-neighbor partition",
        "candidate_pools": "assigned route plus nearest local customers",
    }
    _write_json(output_dir / "config.json", config)
    return _train_instances(
        output_dir=output_dir,
        config=config,
        checkpoint_path=checkpoint_path,
        model=None,
        optimizer=None,
        start_instance=0,
        num_instances=num_instances,
        seed=seed,
        device=device,
    )


def _resume_experiment(
    *,
    output_dir: Path,
    checkpoint_path: Path,
    expected: dict[str, Any],
    num_instances: int,
    seed: int,
    device: torch.device,
) -> Path:
    """Continue a run from its last_model.pt, appending to metrics.csv.

    Instance ``i`` always uses seed ``seed + i``, so the resumed run sees the
    same instances an uninterrupted run would have seen.
    """
    config_path = output_dir / "config.json"
    last_path = output_dir / "last_model.pt"
    if not config_path.is_file() or not last_path.is_file():
        raise FileNotFoundError(
            f"--resume needs config.json and last_model.pt in {output_dir}."
        )
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    mismatched = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if key in RESUME_CHECKED_KEYS and config.get(key) != value
    }
    if mismatched:
        raise ValueError(
            "Resume settings differ from the saved config "
            f"(saved, requested): {mismatched}"
        )
    if num_instances < config["num_instances"]:
        raise ValueError(
            f"--num-instances {num_instances} is below the saved "
            f"{config['num_instances']}."
        )

    saved = torch.load(last_path, map_location="cpu", weights_only=False)
    start_instance = int(saved["completed_instance"]) + 1
    if start_instance >= num_instances:
        print(f"{output_dir} already completed {start_instance} instances.")
        return output_dir
    model = None
    optimizer = None
    if not config["reset_model_per_instance"]:
        model = _make_model(config["objective"], str(checkpoint_path), device)
        model.load_state_dict(saved["model_state_dict"])
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=0.0,
        )
        optimizer.load_state_dict(saved["optimizer_state_dict"])

    config["num_instances"] = num_instances
    config.setdefault("resumed", []).append({
        "from_instance": start_instance,
        "seed": seed,
        "device": str(device),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": (
            "Continued from last_model.pt (model and optimizer state). "
            "Search is not bitwise reproducible across devices."
        ),
    })
    _write_json(config_path, config)
    print(
        f"Resuming {output_dir.name} at instance {start_instance + 1}/"
        f"{num_instances} on {device}."
    )
    return _train_instances(
        output_dir=output_dir,
        config=config,
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        start_instance=start_instance,
        num_instances=num_instances,
        seed=seed,
        device=device,
    )


def _train_instances(
    *,
    output_dir: Path,
    config: dict[str, Any],
    checkpoint_path: Path,
    model,
    optimizer,
    start_instance: int,
    num_instances: int,
    seed: int,
    device: torch.device,
) -> Path:
    objective = config["objective"]
    num_nodes = config["num_nodes"]
    num_vehicles = config["num_vehicles"]
    vehicle_capacity = config["vehicle_capacity"]
    evaluations_per_instance = config["evaluations_per_instance"]
    simulations_per_route = config["mcts_simulations_per_route"]
    max_training_states_per_route = config["max_training_states_per_route"]
    reset_model_per_instance = config["reset_model_per_instance"]
    summaries = []
    metrics_path = output_dir / "metrics.csv"
    for instance_id in range(start_instance, num_instances):
        instance_seed = seed + instance_id
        if model is None or reset_model_per_instance:
            model = _make_model(objective, str(checkpoint_path), device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=0.0,
            )
        matrix = generate_cost_matrix(num_nodes=num_nodes, seed=instance_seed)
        summary, rows = _run_instance(
            instance_id=instance_id,
            matrix=matrix,
            num_vehicles=num_vehicles,
            vehicle_capacity=vehicle_capacity,
            model=model,
            optimizer=optimizer,
            objective=objective,
            evaluations=evaluations_per_instance,
            simulations=simulations_per_route,
            max_training_states=max_training_states_per_route,
            seed=instance_seed,
            device=device,
        )
        summaries.append(summary)
        _append_rows(metrics_path, rows)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "completed_instance": instance_id,
                "objective": objective,
                "config": config,
            },
            output_dir / "last_model.pt",
        )
        print(
            f"Instance {instance_id + 1}/{num_instances} | "
            f"initial={summary['initial_score']:.5f} "
            f"final={summary['final_score']:.5f} "
            f"accepted swaps={summary['accepted_swaps']}/"
            f"{evaluations_per_instance}"
        )

    summary = _summary_from_metrics(metrics_path)
    if start_instance > 0:
        summary["instances_note"] = (
            f"Means cover all instances in metrics.csv; 'instances' lists only "
            f"those run in the last session (from instance {start_instance})."
        )
    summary["instances"] = summaries
    _write_json(output_dir / "summary.json", summary)
    print(f"Saved MCTS-backed VR value training to {output_dir.resolve()}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default=EXPERIMENT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--checkpoint", default=BASE_CHECKPOINT)
    parser.add_argument("--objective", choices=("standard", "free_jump"), default="free_jump")
    parser.add_argument("--num-instances", type=int, default=NUM_INSTANCES)
    parser.add_argument("--num-nodes", type=int, default=NUM_NODES)
    parser.add_argument("--num-vehicles", type=int, default=NUM_VEHICLES)
    parser.add_argument("--vehicle-capacity", type=int, default=VEHICLE_CAPACITY)
    parser.add_argument(
        "--evaluations-per-instance",
        type=int,
        default=EVALUATIONS_PER_INSTANCE,
    )
    parser.add_argument(
        "--simulations-per-route",
        type=int,
        default=MCTS_SIMULATIONS_PER_ROUTE,
    )
    parser.add_argument(
        "--max-training-states-per-route",
        type=int,
        default=MAX_TRAINING_STATES_PER_ROUTE,
    )
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    parser.add_argument(
        "--reset-model-per-instance",
        action="store_true",
        default=RESET_MODEL_PER_INSTANCE,
        help="Reload the Analysis3 checkpoint for each new VR instance.",
    )
    parser.add_argument(
        "--carry-model-across-instances",
        action="store_false",
        dest="reset_model_per_instance",
        help="Keep the fine-tuned value model and optimizer between VR instances.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue an existing run in --output-root/--run-name from its "
            "last_model.pt, appending to metrics.csv."
        ),
    )
    args = parser.parse_args()
    run_experiment(
        output_root=args.output_root,
        run_name=args.run_name,
        checkpoint=args.checkpoint,
        objective=args.objective,
        num_instances=args.num_instances,
        num_nodes=args.num_nodes,
        num_vehicles=args.num_vehicles,
        vehicle_capacity=args.vehicle_capacity,
        evaluations_per_instance=args.evaluations_per_instance,
        simulations_per_route=args.simulations_per_route,
        max_training_states_per_route=args.max_training_states_per_route,
        seed=args.seed,
        reset_model_per_instance=args.reset_model_per_instance,
        device_name=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
