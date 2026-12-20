"""Five-repeat, fixed-duration training speed benchmark for Analysis3."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
import time

from . import run_experiment as runner


def parse_csv_sizes(value):
    sizes = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        size = int(item)
        if size < 1:
            raise argparse.ArgumentTypeError("All sizes must be positive integers.")
        sizes.append(size)
    if not sizes:
        raise argparse.ArgumentTypeError("At least one size is required.")
    return sizes


def parse_partial_sizes(value):
    sizes = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        size = int(item)
        if size < 0:
            raise argparse.ArgumentTypeError(
                "Partial-state sizes must be positive; use 0 for one full batch."
            )
        sizes.append(size)
    if not sizes:
        raise argparse.ArgumentTypeError("At least one partial-state size is required.")
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="n20_gaussian_rowcol_pretrained_v2")
    parser.add_argument("--duration-minutes", type=float, default=20.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-sizes", default="1,8,32")
    parser.add_argument("--partial-state-batch-sizes", default="64,256,0")
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--output", default="analysis3_speed")
    args = parser.parse_args()

    if args.duration_minutes <= 0 or args.repeats < 1:
        parser.error("duration-minutes and repeats must be positive.")

    batch_sizes = parse_csv_sizes(args.batch_sizes)
    partial_sizes = parse_partial_sizes(args.partial_state_batch_sizes)
    benchmark_seconds = args.duration_minutes * 60.0
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    summary_path = root / "summary.csv"
    summary_rows = []
    speed_columns = [
        "epoch",
        "train_gaussian_nll",
        "train_mae_normalized",
        "train_predicted_std_normalized",
        "train_mean_best_tour_cost",
        "train_mean_unique_tours",
        "train_mean_model_evaluations",
        "train_num_states",
        "train_forward_calls",
        "train_batch_size",
        "train_partial_state_batch_size",
        "epoch_search_seconds",
        "epoch_training_seconds",
        "epoch_checkpoint_seconds",
        "epoch_total_seconds",
    ]

    print(
        f"Running {len(batch_sizes) * len(partial_sizes)} combinations "
        f"x {args.repeats} repeats x {args.duration_minutes:.1f} minutes.",
        flush=True,
    )
    print(f"Training data only; validation/test disabled.", flush=True)

    for graph_batch in batch_sizes:
        for partial_size in partial_sizes:
            for repeat in range(1, args.repeats + 1):
                label = f"batch_{graph_batch}_partial_{partial_size or 'all'}"
                repeat_dir = root / label / f"repeat_{repeat}"
                epoch_path = repeat_dir / "epoch_metrics.csv"
                if epoch_path.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite existing benchmark output: {epoch_path}"
                    )

                repeat_dir.mkdir(parents=True, exist_ok=True)
                config = runner.find_experiment(args.run)
                bench_config = {
                    "run_name": f"{label}_repeat_{repeat}",
                    "dataset": config["dataset"],
                    "model": config["model"],
                    "train_samples": args.train_samples,
                    "input_normalization": config["input_normalization"],
                    "pretraining": config["pretraining"],
                    "search": dict(config["search"]),
                    "training": dict(config["training"]),
                }
                bench_config["training"]["batch_size"] = graph_batch
                bench_config["training"]["partial_state_batch_size"] = (
                    None if partial_size == 0 else partial_size
                )
                bench_config["training"]["epochs"] = 100000
                bench_config["training"]["disable_validation"] = True
                bench_config["training"]["speed_benchmark_seconds"] = benchmark_seconds

                runner.EXPERIMENT_ROOT = str(repeat_dir)
                started = time.perf_counter()
                runner.run_experiment(bench_config, test=False)
                wall_seconds = time.perf_counter() - started

                source_metrics = (
                    repeat_dir / bench_config["run_name"] / "metrics.csv"
                )
                if not source_metrics.exists():
                    raise FileNotFoundError(
                        f"Expected training metrics missing: {source_metrics}"
                    )

                with source_metrics.open(newline="", encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    rows = list(reader)
                with epoch_path.open("w", newline="", encoding="utf-8") as target:
                    writer = csv.DictWriter(target, fieldnames=speed_columns)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({
                            column: row.get(column, "")
                            for column in speed_columns
                        })

                epoch_seconds = [
                    float(row["epoch_total_seconds"]) for row in rows
                    if row.get("epoch_total_seconds")
                ]
                nll_values = [
                    float(row["train_gaussian_nll"]) for row in rows
                    if row.get("train_gaussian_nll")
                ]
                summary_rows.append({
                    "graph_batch": graph_batch,
                    "partial_state_batch": partial_size or "all",
                    "repeat": repeat,
                    "epochs_completed": len(rows),
                    "wall_seconds": round(wall_seconds, 3),
                    "mean_epoch_seconds": (
                        round(statistics.mean(epoch_seconds), 3)
                        if epoch_seconds else ""
                    ),
                    "last_train_gaussian_nll": (
                        nll_values[-1] if nll_values else ""
                    ),
                })
                with summary_path.open("w", newline="", encoding="utf-8") as target:
                    writer = csv.DictWriter(
                        target,
                        fieldnames=list(summary_rows[0].keys()),
                    )
                    writer.writeheader()
                    writer.writerows(summary_rows)

    print(f"\nSpeed benchmark complete. Results: {root}", flush=True)


if __name__ == "__main__":
    main()
