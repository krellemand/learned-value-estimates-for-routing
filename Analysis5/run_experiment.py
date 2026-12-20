"""Generate metric samples, train online, and benchmark against VROOM."""

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .samples import (
    COST_UNITS,
    DATA_SEED,
    DEFAULT_DATASET_PATH,
    EXACT_COMPLETION_THRESHOLD,
    EVALUATION_SAMPLES,
    TRAIN_SAMPLES,
    VALIDATION_SAMPLES,
    iter_training_nodes,
    load_or_create_dataset,
)
from .config import (
    NUM_VEHICLES,
    VEHICLE_CAPACITY,
    VROOM_THREADS,
)

VROOM_EXPLORATION_LEVELS = tuple(range(6))
PRIMARY_VROOM_LEVEL = 1
EVALUATION_VROOM_LEVELS = (PRIMARY_VROOM_LEVEL, 5)


def _resolve_device(name, torch):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available.")
    return device


def _checkpoint_payload(model, optimizer, args, completed_instance, validation_cost):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "completed_instance": completed_instance,
        "config": {
            "objective": "per_route_free_jump",
            "seed": args.seed,
            "data_seed": args.data_seed,
            "simulations": args.simulations,
            "eval_simulations": _evaluation_simulation_count(args),
            "search_workers": getattr(args, "search_workers", 1),
            "exact_completion_threshold": args.exact_completion_threshold,
            "validation_minutes": getattr(args, "validation_minutes", None),
            "validation_interval": getattr(args, "validation_interval", None),
            "num_vehicles": NUM_VEHICLES,
            "vehicle_capacity": VEHICLE_CAPACITY,
            "num_instances": args.train_samples,
            "input_normalization": "none",
            "validation_cost": validation_cost,
        },
    }


def _atomic_torch_save(torch, payload, path):
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def _evaluation_simulation_count(args):
    value = getattr(args, "eval_simulations", None)
    return args.simulations if value is None else value


def _validation_due(args, completed, last_validation_time, now):
    if completed == args.train_samples:
        return True
    interval = getattr(args, "validation_interval", None)
    if interval is not None:
        return completed % interval == 0
    minutes = getattr(args, "validation_minutes", 20)
    return minutes is not None and now - last_validation_time >= minutes * 60


def _validate_resume_config(checkpoint, args):
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("The resume checkpoint is missing its configuration.")
    expected = {
        "objective": "per_route_free_jump",
        "seed": args.seed,
        "data_seed": args.data_seed,
        "simulations": args.simulations,
        "eval_simulations": _evaluation_simulation_count(args),
        "search_workers": getattr(args, "search_workers", 1),
        "exact_completion_threshold": args.exact_completion_threshold,
        "num_instances": args.train_samples,
        "num_vehicles": NUM_VEHICLES,
        "vehicle_capacity": VEHICLE_CAPACITY,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Cannot resume: checkpoint {key} is {config.get(key)!r}, "
                f"but the requested value is {value!r}."
            )


def _validate_resume_training_log(path, completed_instances):
    if not path.is_file():
        raise ValueError(f"Cannot resume: training log {path} is missing.")
    logged_instances = 0
    with path.open(encoding="utf-8") as log:
        for expected_index, line in enumerate(log):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Cannot resume: invalid JSON on line {expected_index + 1} "
                    f"of {path}."
                ) from error
            if row.get("index") != expected_index:
                raise ValueError(
                    f"Cannot resume: training log index on line "
                    f"{expected_index + 1} is not sequential."
                )
            if expected_index >= completed_instances:
                raise ValueError(
                    "Cannot resume: the training log contains entries beyond "
                    "the last checkpoint."
                )
            logged_instances += 1
    if logged_instances != completed_instances:
        raise ValueError(
            "Cannot resume: training log length does not match the checkpoint."
        )


def _vroom_baseline_path(dataset_path, split_name):
    dataset_path = Path(dataset_path)
    return dataset_path.with_name(
        f"{dataset_path.stem}_vroom_{split_name}_"
        f"{NUM_VEHICLES}vehicles_cap{VEHICLE_CAPACITY}.json"
    )


def _standard_route_cost(matrix, route):
    path = (0, *route, 0)
    return float(sum(matrix[a, b] for a, b in zip(path, path[1:])))


def _validation_baseline_path(dataset_path):
    return _vroom_baseline_path(dataset_path, "validation")


def _wrap_free_jump_model(base_model, device):
    from Analysis3_VR_setting_free_jump.model import GaussianFreeJumpValueCritic

    return GaussianFreeJumpValueCritic(base_model).to(device)


def _split_dataset_fingerprint(matrix, split_nodes):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(matrix).tobytes())
    digest.update(np.ascontiguousarray(split_nodes).tobytes())
    return digest.hexdigest()


def ensure_vroom_validation_baselines(
    dataset_path,
    matrix,
    split_nodes,
    *,
    split_name="validation",
    levels=VROOM_EXPLORATION_LEVELS,
    refresh=False,
):
    from vrp_shared.models.vroom_solver import solve_vrp_with_vroom

    path = _vroom_baseline_path(dataset_path, split_name)
    requested_levels = tuple(levels)
    if not requested_levels:
        raise ValueError("At least one VROOM exploration level is required.")
    settings = {
        "num_vehicles": NUM_VEHICLES,
        "vehicle_capacity": VEHICLE_CAPACITY,
        "cost_scale": COST_UNITS,
        "nb_threads": VROOM_THREADS,
    }
    fingerprint = _split_dataset_fingerprint(matrix, split_nodes)
    if path.is_file() and not refresh:
        with path.open(encoding="utf-8") as file:
            baseline_data = json.load(file)
        if (
            baseline_data.get("dataset_fingerprint") != fingerprint
            or baseline_data.get("settings") != settings
            or baseline_data.get("exploration_levels")
            != list(requested_levels)
            or baseline_data.get("split_name") != split_name
            or len(baseline_data.get("instances", [])) != len(split_nodes)
        ):
            raise ValueError(
                f"VROOM {split_name} baseline {path} does not match the dataset "
                "or settings. Rerun with --refresh-vroom-validation."
            )
        return baseline_data["instances"]

    instances = []
    for index, nodes in enumerate(split_nodes):
        costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
        level_rows = {}
        for level in requested_levels:
            start = perf_counter()
            result = solve_vrp_with_vroom(
                costs,
                num_vehicles=NUM_VEHICLES,
                vehicle_capacity=VEHICLE_CAPACITY,
                cost_scale=COST_UNITS,
                exploration_level=level,
                nb_threads=VROOM_THREADS,
            )
            seconds = perf_counter() - start
            assigned = sorted(
                node for route in result.routes.values() for node in route
            )
            feasible = (
                not result.unassigned_nodes
                and assigned == list(range(1, len(costs)))
                and all(len(route) <= VEHICLE_CAPACITY for route in result.routes.values())
            )
            recomputed_cost = sum(
                _standard_route_cost(costs, route)
                for route in result.routes.values()
            )
            level_rows[str(level)] = {
                "cost": recomputed_cost,
                "reported_cost": result.total_cost,
                "seconds": seconds,
                "routes": {
                    str(vehicle): list(route)
                    for vehicle, route in result.routes.items()
                },
                "feasible": feasible,
                "unassigned_nodes": list(result.unassigned_nodes),
            }
            print(
                f"VROOM {split_name} instance {index + 1}/{len(split_nodes)}, "
                f"level {level}",
                flush=True,
            )
        instances.append(
            {"index": index, "node_ids": nodes.tolist(), "levels": level_rows}
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "dataset_fingerprint": fingerprint,
                "split_name": split_name,
                "exploration_levels": list(requested_levels),
                "settings": settings,
                "instances": instances,
            },
            file,
            indent=2,
        )
        file.write("\n")
    return instances


def run(
    args,
    matrix,
    training_rng,
    validation,
    evaluation,
    vroom_validation,
    vroom_evaluation,
):
    import torch

    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model
    from .solver import solve

    torch.manual_seed(args.seed)
    eval_simulations = _evaluation_simulation_count(args)
    search_workers = getattr(args, "search_workers", 1)
    device = _resolve_device(args.device, torch)
    base_model = create_model(MODELS["gaussian_rowcol"]).to(device)
    if getattr(args, "resume", False):
        if args.checkpoint:
            raise ValueError("--resume cannot be combined with --checkpoint.")
    elif args.checkpoint:
        from Analysis3.models import initialize_from_pretraining

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        initialize_from_pretraining(base_model, {
            "mode": "full", "checkpoint": checkpoint, "strict": True,
            "allow_mean_only": False,
        })
    model = _wrap_free_jump_model(base_model, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    held_out = np.concatenate((validation, evaluation))
    best_checkpoint_path = args.output / "best_model.pt"
    last_checkpoint_path = args.output / "last_model.pt"
    start_index = 0
    best_validation_cost = float("inf")
    best_completed_instance = None
    if getattr(args, "resume", False):
        if not last_checkpoint_path.is_file() or not best_checkpoint_path.is_file():
            raise ValueError(
                "--resume requires existing last_model.pt and best_model.pt files."
            )
        resume_checkpoint = torch.load(
            last_checkpoint_path, map_location="cpu", weights_only=True
        )
        _validate_resume_config(resume_checkpoint, args)
        completed_instance = resume_checkpoint.get("completed_instance")
        if not isinstance(completed_instance, int):
            raise ValueError(
                "Cannot resume: checkpoint has invalid completed-instance progress."
            )
        start_index = completed_instance + 1
        if not 0 <= start_index <= args.train_samples:
            raise ValueError(
                "Cannot resume: checkpoint progress is outside the requested "
                "training length."
            )
        _validate_resume_training_log(
            args.output / "training.jsonl", start_index
        )
        if not (args.output / "validation.jsonl").is_file():
            raise ValueError("Cannot resume: validation.jsonl is missing.")
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        best_validation_cost = resume_checkpoint["config"]["validation_cost"]
        best_checkpoint = torch.load(
            best_checkpoint_path, map_location="cpu", weights_only=True
        )
        best_completed_instance = best_checkpoint.get("completed_instance")
    else:
        _atomic_torch_save(
            torch,
            _checkpoint_payload(model, optimizer, args, -1, best_validation_cost),
            last_checkpoint_path,
        )
    training = iter_training_nodes(training_rng, args.train_samples, held_out)
    training = itertools.islice(training, start_index, None)
    last_validation_time = perf_counter()
    training_log_mode = "a" if getattr(args, "resume", False) else "w"
    with (
        (args.output / "training.jsonl").open(training_log_mode) as log,
        (args.output / "validation.jsonl").open(training_log_mode) as validation_log,
    ):
        for index, nodes in enumerate(training, start=start_index):
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            start = perf_counter()
            result = solve(
                costs,
                model,
                device,
                args.simulations,
                args.seed + index,
                optimizer,
                args.exact_completion_threshold,
                search_workers=search_workers,
            )
            row = dict(asdict(result), index=index, seconds=perf_counter() - start,
                       node_ids=nodes.tolist(), search_workers=search_workers)
            print(json.dumps(row), file=log, flush=True)
            print(f"Trained on instance {index + 1}/{args.train_samples}", flush=True)

            completed = index + 1
            _atomic_torch_save(
                torch,
                _checkpoint_payload(
                    model, optimizer, args, index, best_validation_cost
                ),
                last_checkpoint_path,
            )
            now = perf_counter()
            if _validation_due(args, completed, last_validation_time, now):
                validation_costs = []
                validation_seconds = 0.0
                for validation_index, validation_nodes in enumerate(validation):
                    validation_matrix = matrix[
                        np.ix_(validation_nodes, validation_nodes)
                    ] / COST_UNITS
                    start = perf_counter()
                    result = solve(
                        validation_matrix,
                        model,
                        device,
                        eval_simulations,
                        args.seed + 100_000 + validation_index,
                        exact_completion_threshold=args.exact_completion_threshold,
                        search_workers=search_workers,
                    )
                    validation_seconds += perf_counter() - start
                    validation_costs.append(result.cost)
                mean_validation_cost = mean(validation_costs)
                if not np.isfinite(mean_validation_cost):
                    raise FloatingPointError("Validation produced a non-finite cost.")
                vroom_mean_costs = {}
                validation_gaps = {}
                for level in VROOM_EXPLORATION_LEVELS:
                    level_rows = [
                        instance["levels"][str(level)]
                        for instance in vroom_validation
                    ]
                    vroom_mean_costs[str(level)] = mean(
                        row["cost"] for row in level_rows
                    )
                    validation_gaps[str(level)] = (
                        mean(
                            100 * (value_cost - baseline["cost"]) / baseline["cost"]
                            for value_cost, baseline in zip(
                                validation_costs, level_rows
                            )
                        )
                        if all(
                            baseline["feasible"] and baseline["cost"] > 0
                            for baseline in level_rows
                        )
                        else None
                    )
                validation_row = {
                    "completed_instance": completed,
                    "mean_cost": mean_validation_cost,
                    "simulations": eval_simulations,
                    "search_workers": search_workers,
                    "vroom_mean_costs_by_level": vroom_mean_costs,
                    "value_gap_percent_by_vroom_level": validation_gaps,
                    "instance_costs": validation_costs,
                    "seconds": validation_seconds,
                    "node_ids": validation.tolist(),
                }
                print(json.dumps(validation_row), file=validation_log, flush=True)
                if mean_validation_cost < best_validation_cost:
                    best_validation_cost = mean_validation_cost
                    best_completed_instance = index
                    _atomic_torch_save(
                        torch,
                        _checkpoint_payload(
                            model, optimizer, args, index, mean_validation_cost
                        ),
                        best_checkpoint_path,
                    )
                print(
                    f"Validated after instance {completed}/{args.train_samples}: "
                    f"mean cost {mean_validation_cost:.6f}",
                    flush=True,
                )
                last_validation_time = perf_counter()
                _atomic_torch_save(
                    torch,
                    _checkpoint_payload(
                        model, optimizer, args, index, best_validation_cost
                    ),
                    last_checkpoint_path,
                )

    _atomic_torch_save(
        torch,
        _checkpoint_payload(
            model, optimizer, args, args.train_samples - 1, best_validation_cost
        ),
        last_checkpoint_path,
    )
    best_checkpoint = torch.load(
        best_checkpoint_path, map_location="cpu", weights_only=True
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.to(device)

    gaps_by_level = {str(level): [] for level in EVALUATION_VROOM_LEVELS}
    with (args.output / "evaluation.jsonl").open("w") as log:
        for index, nodes in enumerate(evaluation):
            costs = matrix[np.ix_(nodes, nodes)] / COST_UNITS
            start = perf_counter()
            result = solve(costs, model, device, eval_simulations,
                           args.seed + 200_000 + index,
                           exact_completion_threshold=args.exact_completion_threshold,
                           search_workers=search_workers)
            value_seconds = perf_counter() - start
            baseline_instance = vroom_evaluation[index]
            gap_by_level = {}
            for level in EVALUATION_VROOM_LEVELS:
                baseline = baseline_instance["levels"][str(level)]
                baseline_cost = baseline["cost"]
                gap = (
                    100 * (result.cost / baseline_cost - 1)
                    if baseline["feasible"] and baseline_cost > 0
                    else None
                )
                gap_by_level[str(level)] = gap
                if gap is not None:
                    gaps_by_level[str(level)].append(gap)
            reference = baseline_instance["levels"]["5"]
            primary = baseline_instance["levels"][str(PRIMARY_VROOM_LEVEL)]
            row = dict(asdict(result), index=index, seconds=value_seconds,
                       node_ids=nodes.tolist(), simulations=eval_simulations,
                       search_workers=search_workers,
                       primary_vroom_level=PRIMARY_VROOM_LEVEL,
                       evaluation_vroom_levels=list(EVALUATION_VROOM_LEVELS),
                       primary_vroom_cost=primary["cost"],
                       gap_percent_by_vroom_level=gap_by_level,
                       vroom_cost=reference["cost"],
                       vroom_seconds=reference["seconds"],
                       vroom_routes=reference["routes"],
                       vroom_feasible=reference["feasible"],
                       vroom_unassigned_nodes=reference["unassigned_nodes"],
                       gap_percent=gap_by_level["5"])
            print(json.dumps(row), file=log, flush=True)
            print(f"Evaluated instance {index + 1}/{len(evaluation)}", flush=True)

    mean_gaps_by_level = {
        level: mean(gaps) if gaps else None
        for level, gaps in gaps_by_level.items()
    }
    model_wins_by_level = {
        level: sum(gap < -1e-8 for gap in gaps)
        for level, gaps in gaps_by_level.items()
    }
    ties_by_level = {
        level: sum(abs(gap) <= 1e-8 for gap in gaps)
        for level, gaps in gaps_by_level.items()
    }
    vroom_wins_by_level = {
        level: sum(gap > 1e-8 for gap in gaps)
        for level, gaps in gaps_by_level.items()
    }
    reference_gaps = gaps_by_level["5"]
    summary = {
        "train_samples": args.train_samples,
        "validation_samples": len(validation),
        "validation_interval": args.validation_interval,
        "training_simulations": args.simulations,
        "evaluation_simulations": eval_simulations,
        "search_workers": search_workers,
        "exact_completion_threshold": args.exact_completion_threshold,
        "validation_minutes": getattr(args, "validation_minutes", None),
        "validation_interval": getattr(args, "validation_interval", None),
        "num_vehicles": NUM_VEHICLES,
        "vehicle_capacity": VEHICLE_CAPACITY,
        "best_validation_cost": best_validation_cost,
        "best_completed_instance": best_completed_instance,
        "vroom_validation_levels": list(VROOM_EXPLORATION_LEVELS),
        "primary_vroom_level": PRIMARY_VROOM_LEVEL,
        "evaluation_vroom_levels": list(EVALUATION_VROOM_LEVELS),
        "evaluation_samples": len(evaluation),
        "comparable_samples_by_vroom_level": {
            level: len(gaps) for level, gaps in gaps_by_level.items()
        },
        "mean_gap_percent_by_vroom_level": mean_gaps_by_level,
        "value_model_wins_by_vroom_level": model_wins_by_level,
        "ties_by_vroom_level": ties_by_level,
        "vroom_wins_by_vroom_level": vroom_wins_by_level,
        "primary_mean_gap_percent": mean_gaps_by_level[str(PRIMARY_VROOM_LEVEL)],
        "primary_value_model_wins": model_wins_by_level[str(PRIMARY_VROOM_LEVEL)],
        "primary_ties": ties_by_level[str(PRIMARY_VROOM_LEVEL)],
        "primary_vroom_wins": vroom_wins_by_level[str(PRIMARY_VROOM_LEVEL)],
        "comparable_samples": len(reference_gaps),
        "mean_gap_percent": mean(reference_gaps) if reference_gaps else None,
        "value_model_wins": sum(gap < -1e-8 for gap in reference_gaps),
        "ties": sum(abs(gap) <= 1e-8 for gap in reference_gaps),
        "vroom_wins": sum(gap > 1e-8 for gap in reference_gaps),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiment5"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=DATA_SEED,
                        help="Expected seed of the persistent dataset archive")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH,
                        help="Persistent matrix and held-out node-ID archive")
    parser.add_argument("--train-samples", type=int, default=TRAIN_SAMPLES,
                        help="Number of training instances to draw on demand")
    parser.add_argument("--validation-samples", type=int, default=VALIDATION_SAMPLES)
    parser.add_argument("--eval-samples", type=int, default=EVALUATION_SAMPLES)
    validation_group = parser.add_mutually_exclusive_group()
    validation_group.add_argument(
        "--validation-minutes",
        type=float,
        default=20,
        help="Validate after this much elapsed training time (checked between instances)",
    )
    validation_group.add_argument(
        "--validation-interval",
        type=int,
        help="Legacy validation cadence in completed instances",
    )
    parser.add_argument(
        "--exact-completion-threshold",
        type=int,
        default=EXACT_COMPLETION_THRESHOLD,
        help="Enumerate all suffix tours when this many or fewer destinations remain",
    )
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument(
        "--search-workers",
        type=int,
        default=4,
        help="Concurrent independent route searches within each vehicle-pair batch",
    )
    parser.add_argument(
        "--eval-simulations",
        type=int,
        help="MCTS simulations for validation and final evaluation (defaults to --simulations)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last_model.pt in the selected output directory",
    )
    parser.add_argument("--samples-only", action="store_true",
                        help="Create or inspect the persistent dataset without training")
    parser.add_argument("--vroom-validation-only", action="store_true",
                        help="Run or reuse VROOM baselines on the fixed validation set")
    parser.add_argument("--refresh-vroom-validation", action="store_true",
                        help="Recompute VROOM baselines for the selected workflow")
    args = parser.parse_args()
    if args.samples_only and args.vroom_validation_only:
        parser.error("--samples-only and --vroom-validation-only cannot be combined")
    if args.simulations < 1:
        parser.error("--simulations must be positive")
    if args.search_workers < 1:
        parser.error("--search-workers must be positive")
    if args.eval_simulations is not None and args.eval_simulations < 1:
        parser.error("--eval-simulations must be positive")
    if args.train_samples < 1 or args.eval_samples < 1 or args.validation_samples < 1:
        parser.error(
            "--train-samples, --validation-samples and --eval-samples must be positive"
        )
    if args.validation_interval is not None and args.validation_interval < 1:
        parser.error("--validation-interval must be positive")
    if args.validation_minutes is not None and args.validation_minutes <= 0:
        parser.error("--validation-minutes must be positive")
    if args.exact_completion_threshold < 0:
        parser.error("--exact-completion-threshold cannot be negative")
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error("--checkpoint must point to an existing file")
    if args.resume and args.checkpoint:
        parser.error("--resume cannot be combined with --checkpoint")
    matrix, validation, evaluation = load_or_create_dataset(
        args.dataset,
        data_seed=args.data_seed,
        validation_count=args.validation_samples,
        evaluation_count=args.eval_samples,
    )
    print(f"Using persistent dataset: {args.dataset}", flush=True)
    if args.samples_only:
        return
    vroom_validation = ensure_vroom_validation_baselines(
        args.dataset,
        matrix,
        validation,
        refresh=args.refresh_vroom_validation,
    )
    if args.vroom_validation_only:
        print(
            f"Saved VROOM validation baselines to "
            f"{_validation_baseline_path(args.dataset)}",
            flush=True,
        )
        return
    vroom_evaluation = ensure_vroom_validation_baselines(
        args.dataset,
        matrix,
        evaluation,
        split_name="evaluation",
        levels=EVALUATION_VROOM_LEVELS,
        refresh=args.refresh_vroom_validation,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    training_seed = np.random.SeedSequence(args.seed).spawn(1)[0]
    run(
        args,
        matrix,
        np.random.default_rng(training_seed),
        validation,
        evaluation,
        vroom_validation,
        vroom_evaluation,
    )


if __name__ == "__main__":
    main()
