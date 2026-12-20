"""Benchmark VROOM against the pretrained value-model VRP solver."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from .experiment3_config import (
    BEAM_WIDTH,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_PATH,
    DEFAULT_RUN_NAME,
    EXPERIMENT_ROOT,
    MAX_EXCHANGE_CANDIDATES,
    MAX_EXCHANGE_ROUNDS,
    MODEL_NUM_NODES,
    NUM_VEHICLES,
    VEHICLE_CAPACITY,
    VROOM_EXPLORATION_LEVEL,
    VROOM_THREADS,
)
from .models.value_model_solver import solve_vrp_with_value_model
from .models.vroom_solver import solve_vrp_with_vroom


METRIC_FIELDS = [
    "instance_index",
    "vroom_cost",
    "vroom_compute_seconds",
    "vroom_unassigned_count",
    "vroom_unassigned_nodes",
    "value_model_cost",
    "value_model_compute_seconds",
    "value_model_unassigned_count",
    "value_model_unassigned_nodes",
    "value_model_encoder_calls",
    "value_model_state_evaluations",
    "value_model_exchange_moves_evaluated",
    "vroom_routes",
    "value_model_routes",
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


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _last_completed_epoch(metrics_path: Path) -> int | None:
    if not metrics_path.is_file():
        return None
    last_epoch = None
    with metrics_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            epoch = row.get("epoch")
            if epoch:
                last_epoch = max(last_epoch or 0, int(epoch))
    return last_epoch


def _checkpoint_progress(checkpoint: dict[str, Any]) -> dict[str, int | None]:
    epoch = checkpoint.get("epoch")
    if epoch is not None:
        return {
            "checkpoint_epoch": int(epoch),
            "checkpoint_completed_instances": None,
        }

    completed_instance = checkpoint.get("completed_instance")
    if completed_instance is None:
        raise ValueError(
            "The selected checkpoint must record its training epoch "
            "or completed instance."
        )
    completed_instances = int(completed_instance) + 1
    if completed_instances < 1:
        raise ValueError("The checkpoint completed_instance must be non-negative.")
    return {
        "checkpoint_epoch": None,
        "checkpoint_completed_instances": completed_instances,
    }


def _load_model(checkpoint_path: Path, device: torch.device):
    from Analysis3.experiment_config import MODELS
    from Analysis3.models import create_model, initialize_from_pretraining

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Value-model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("The value-model checkpoint must contain a mapping.")
    progress_metadata = _checkpoint_progress(checkpoint)
    saved_config = checkpoint.get("config", {})
    source_run = saved_config.get("run_name", checkpoint_path.parent.name)
    source_training = saved_config.get("training", {})
    source_metrics_path = checkpoint_path.parent / "metrics.csv"
    model_metadata = {
        **progress_metadata,
        "source_run": source_run,
        "source_run_last_completed_epoch": _last_completed_epoch(source_metrics_path),
        "source_configured_epochs": source_training.get("epochs"),
        "source_configured_instances": saved_config.get("num_instances"),
        "source_checkpoint": str(checkpoint_path),
    }

    model = create_model(MODELS["gaussian_rowcol"])
    initialize_from_pretraining(
        model,
        {
            "mode": "full",
            "checkpoint": checkpoint,
            "strict": True,
            "allow_mean_only": False,
        },
    )
    del checkpoint
    model = model.to(device).eval()
    return model, model_metadata


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def _read_metric_rows(metrics_path: Path) -> list[dict[str, str]]:
    if not metrics_path.is_file():
        return []
    with metrics_path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("No experiment results are available to summarize.")

    vroom_costs = np.asarray([float(row["vroom_cost"]) for row in rows])
    model_costs = np.asarray([float(row["value_model_cost"]) for row in rows])
    vroom_times = np.asarray(
        [float(row["vroom_compute_seconds"]) for row in rows]
    )
    model_times = np.asarray(
        [float(row["value_model_compute_seconds"]) for row in rows]
    )
    if np.any(vroom_costs <= 0):
        raise ValueError("Cannot calculate a percentage gap against zero VROOM cost.")
    per_instance_gaps = (model_costs - vroom_costs) / vroom_costs * 100

    def statistics(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
            "total": float(values.sum()),
        }

    return {
        "instances_completed": len(rows),
        "instance_indices": [
            int(row["instance_index"]) for row in rows
        ],
        "vroom": {
            "cost": statistics(vroom_costs),
            "compute_seconds": statistics(vroom_times),
            "unassigned_customers": sum(
                int(row["vroom_unassigned_count"]) for row in rows
            ),
        },
        "value_model": {
            "cost": statistics(model_costs),
            "compute_seconds": statistics(model_times),
            "unassigned_customers": sum(
                int(row["value_model_unassigned_count"]) for row in rows
            ),
        },
        "value_model_mean_instance_gap_percent_vs_vroom": float(
            per_instance_gaps.mean()
        ),
        "value_model_total_cost_gap_percent_vs_vroom": float(
            (model_costs.sum() / vroom_costs.sum() - 1) * 100
        ),
    }


def _build_run_config(
    *,
    run_name: str,
    dataset_path: Path,
    model_metadata: dict[str, Any],
    start_index: int,
    instance_count: int,
    device: torch.device,
    beam_width: int,
    max_exchange_rounds: int,
    max_exchange_candidates: int,
    vroom_exploration_level: int,
) -> dict[str, Any]:
    return {
        "run_name": run_name,
        "dataset_path": str(dataset_path),
        "instance_start": start_index,
        "instance_count": instance_count,
        "num_vehicles": NUM_VEHICLES,
        "vehicle_capacity": VEHICLE_CAPACITY,
        "model_name": "gaussian_rowcol",
        "model_num_nodes": MODEL_NUM_NODES,
        "beam_width": beam_width,
        "max_exchange_rounds": max_exchange_rounds,
        "max_exchange_candidates": max_exchange_candidates,
        "uncertainty_beta": 0.0,
        "vroom_exploration_level": vroom_exploration_level,
        "vroom_threads": VROOM_THREADS,
        "device": str(device),
        **model_metadata,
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
    vroom_exploration_level: int = VROOM_EXPLORATION_LEVEL,
    resume: bool = False,
) -> Path:
    """Run or resume the per-instance VROOM/value-model benchmark."""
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
    if not 0 <= vroom_exploration_level <= 5:
        raise ValueError("vroom_exploration_level must be between 0 and 5.")
    if max_exchange_rounds < 0 or max_exchange_candidates < 1:
        raise ValueError("Exchange rounds must be non-negative and candidate limit positive.")

    device = _resolve_device(device_name)
    model_load_started = time.perf_counter()
    value_model, model_metadata = _load_model(checkpoint_path, device)
    _synchronize(device)
    model_load_seconds = time.perf_counter() - model_load_started

    with h5py.File(dataset_path, "r") as data_file:
        if "cost_matrix" not in data_file:
            raise ValueError(f"{dataset_path} does not contain 'cost_matrix'.")
        matrices = data_file["cost_matrix"]
        if (
            matrices.ndim != 3
            or matrices.shape[1] != matrices.shape[2]
            or matrices.shape[1] < 2
        ):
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
        run_config = _build_run_config(
            run_name=run_name,
            dataset_path=dataset_path,
            model_metadata=model_metadata,
            start_index=start_index,
            instance_count=instance_count,
            device=device,
            beam_width=beam_width,
            max_exchange_rounds=max_exchange_rounds,
            max_exchange_candidates=max_exchange_candidates,
            vroom_exploration_level=vroom_exploration_level,
        )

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
                saved_config = json.load(file)
            if saved_config != run_config:
                raise ValueError(
                    "Cannot resume: the saved experiment configuration differs."
                )
        else:
            if resume:
                raise ValueError("Cannot resume because config.json is missing.")
            if metrics_path.exists() or summary_path.exists():
                raise ValueError(
                    "Experiment output exists without config.json; choose a new run name."
                )
            _write_json(config_path, run_config)

        existing_rows = _read_metric_rows(metrics_path)
        completed = {int(row["instance_index"]) for row in existing_rows}
        write_header = not metrics_path.exists()
        mode = "a" if metrics_path.exists() else "w"
        with metrics_path.open(mode, newline="", encoding="utf-8") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
            if write_header:
                writer.writeheader()
                metrics_file.flush()

            if model_metadata["checkpoint_epoch"] is not None:
                checkpoint_progress = (
                    f"checkpoint epoch={model_metadata['checkpoint_epoch']} "
                    f"(source run through epoch "
                    f"{model_metadata['source_run_last_completed_epoch']})"
                )
            else:
                checkpoint_progress = (
                    "checkpoint after "
                    f"{model_metadata['checkpoint_completed_instances']} "
                    "training instances"
                )
            print(
                f"Experiment {run_name}: instances {start_index}-{end_index - 1} "
                f"| device={device} | {checkpoint_progress}"
            )
            for instance_index in range(start_index, end_index):
                if instance_index in completed:
                    continue
                matrix = np.asarray(matrices[instance_index], dtype=np.float64)

                vroom_started = time.perf_counter()
                vroom_result = solve_vrp_with_vroom(
                    matrix,
                    num_vehicles=NUM_VEHICLES,
                    vehicle_capacity=VEHICLE_CAPACITY,
                    exploration_level=vroom_exploration_level,
                    nb_threads=VROOM_THREADS,
                )
                vroom_seconds = time.perf_counter() - vroom_started

                _synchronize(device)
                model_started = time.perf_counter()
                model_result = solve_vrp_with_value_model(
                    matrix,
                    value_model,
                    num_vehicles=NUM_VEHICLES,
                    vehicle_capacity=VEHICLE_CAPACITY,
                    model_num_nodes=MODEL_NUM_NODES,
                    beam_width=beam_width,
                    uncertainty_beta=0.0,
                    max_exchange_rounds=max_exchange_rounds,
                    max_exchange_candidates=max_exchange_candidates,
                )
                _synchronize(device)
                model_seconds = time.perf_counter() - model_started

                row = {
                    "instance_index": instance_index,
                    "vroom_cost": vroom_result.total_cost,
                    "vroom_compute_seconds": vroom_seconds,
                    "vroom_unassigned_count": len(vroom_result.unassigned_nodes),
                    "vroom_unassigned_nodes": json.dumps(vroom_result.unassigned_nodes),
                    "value_model_cost": model_result.total_cost,
                    "value_model_compute_seconds": model_seconds,
                    "value_model_unassigned_count": len(model_result.unassigned_nodes),
                    "value_model_unassigned_nodes": json.dumps(
                        model_result.unassigned_nodes
                    ),
                    "value_model_encoder_calls": model_result.encoder_calls,
                    "value_model_state_evaluations": model_result.model_evaluations,
                    "value_model_exchange_moves_evaluated": (
                        model_result.exchange_moves_evaluated
                    ),
                    "vroom_routes": json.dumps(vroom_result.routes, sort_keys=True),
                    "value_model_routes": json.dumps(
                        model_result.routes, sort_keys=True
                    ),
                }
                writer.writerow(row)
                metrics_file.flush()
                completed.add(instance_index)
                print(
                    f"  instance {instance_index}: VROOM={vroom_result.total_cost:.4f} "
                    f"({vroom_seconds:.3f}s), value={model_result.total_cost:.4f} "
                    f"({model_seconds:.3f}s)"
                )

        summary = _summary(_read_metric_rows(metrics_path))
        summary.update(
            {
                "run_name": run_name,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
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
    parser.add_argument(
        "--max-exchange-rounds",
        type=int,
        default=MAX_EXCHANGE_ROUNDS,
    )
    parser.add_argument(
        "--max-exchange-candidates",
        type=int,
        default=MAX_EXCHANGE_CANDIDATES,
    )
    parser.add_argument(
        "--vroom-exploration-level",
        type=int,
        choices=range(6),
        default=VROOM_EXPLORATION_LEVEL,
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
        vroom_exploration_level=args.vroom_exploration_level,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
