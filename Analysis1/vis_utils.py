from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _sort_values(values):
    values = list(values)
    if not values:
        return values

    if all(
        isinstance(v, (int, float, np.integer, np.floating))
        for v in values
    ):
        return sorted(values)

    return sorted(values, key=lambda x: str(x))


def _read_run_summary(run_dir, max_epoch=None):
    """
    Read one experiment folder and return a flattened summary row.
    Requires config.json and metrics.csv.

    If max_epoch is given, epochs after it are ignored, so a run that was
    later extended is summarised as it stood at that epoch.
    """
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.csv"

    if not config_path.exists() or not metrics_path.exists():
        return None

    with open(config_path, "r") as f:
        config = json.load(f)

    metrics = pd.read_csv(metrics_path)

    if max_epoch is not None:
        metrics = metrics[metrics["epoch"] <= max_epoch].reset_index(drop=True)

    if metrics.empty:
        return None

    training = config.get("training", {})
    dataset = config.get("dataset", {})
    model = config.get("model", {})
    model_kwargs = model.get("kwargs", {})

    best_idx = metrics["val_mae"].idxmin()
    best_row = metrics.loc[best_idx]
    final_row = metrics.iloc[-1]

    summary = {
        "run_name": config.get("run_name", run_dir.name),
        "run_dir": str(run_dir),

        "dataset_name": config.get("dataset_name"),
        "dataset_path": dataset.get("file_path"),
        "num_nodes": dataset.get("num_nodes"),

        "model_name": config.get("model_name"),
        "model_class": model.get("class_name"),

        "train_samples": training.get("train_samples"),
        "val_samples": training.get("val_samples"),
        "test_samples": training.get("test_samples"),
        "normalization": training.get("normalization"),
        "learning_rate": training.get("learning_rate"),
        "batch_size": training.get("batch_size"),
        "requested_epochs": training.get("epochs"),
        "seed": training.get("seed"),

        "epochs_completed": int(final_row["epoch"]),
        "best_epoch": int(best_row["epoch"]),

        "best_val_mae": float(best_row["val_mae"]),
        "val_r2_at_best_mae": float(best_row["val_r2"]),
        "val_mse_at_best_mae": float(best_row["val_mse"]),
        "train_mae_at_best_mae": float(best_row["train_mae"]),

        "best_val_r2": float(metrics["val_r2"].max()),

        "final_val_mae": float(final_row["val_mae"]),
        "final_val_r2": float(final_row["val_r2"]),
        "final_train_mae": float(final_row["train_mae"]),
        "final_learning_rate": float(final_row["learning_rate"]),
    }

    if "val_relative_mae_percent" in metrics.columns:
        summary["best_val_relative_mae_percent"] = float(
            best_row["val_relative_mae_percent"]
        )
        summary["final_val_relative_mae_percent"] = float(
            final_row["val_relative_mae_percent"]
        )

    for key, value in model_kwargs.items():
        summary[f"model_{key}"] = value

    return summary


def load_experiment_results(
    experiment_root="experiments_analysis1",
    dataset_name=None,
    max_epoch=None,
):
    """
    Load all experiment folders into one DataFrame.

    Each row represents one experiment. If max_epoch is given, every run
    is truncated at that epoch before it is summarised.
    """
    root = Path(experiment_root)

    if not root.exists():
        raise FileNotFoundError(
            f"Experiment directory does not exist: {root}"
        )

    rows = []

    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue

        summary = _read_run_summary(run_dir, max_epoch=max_epoch)

        if summary is not None:
            rows.append(summary)

    if not rows:
        raise ValueError(
            f"No experiment results found in {root}."
        )

    results = pd.DataFrame(rows)

    if dataset_name is not None:
        results = results[
            results["dataset_name"] == dataset_name
        ].copy()

        if results.empty:
            raise ValueError(
                f"No experiments found for dataset '{dataset_name}'."
            )

    return (
        results
        .sort_values("run_name")
        .reset_index(drop=True)
    )


def filter_experiments(
    results,
    dataset_name=None,
    filters=None,
):
    """
    Filter experiments by dataset and any factor columns.

    Example:
        filters={
            "train_samples": 2000,
            "normalization": "none",
        }
    """
    filtered = results.copy()

    if dataset_name is not None:
        filtered = filtered[
            filtered["dataset_name"] == dataset_name
        ]

    if filters:
        for column, value in filters.items():
            if column not in filtered.columns:
                raise ValueError(
                    f"Unknown filter column: '{column}'."
                )

            if isinstance(value, (list, tuple, set)):
                filtered = filtered[
                    filtered[column].isin(value)
                ]
            else:
                filtered = filtered[
                    filtered[column] == value
                ]

    if filtered.empty:
        raise ValueError(
            "No experiments match the requested filters."
        )

    return filtered.copy()


def show_available_factors(results):
    """
    Print the experiment factors available in the result set.
    """
    factor_columns = [
        "dataset_name",
        "model_name",
        "train_samples",
        "normalization",
        "learning_rate",
        "batch_size",
        "seed",
        "model_embed_dim",
        "model_num_encoder_layers",
        "model_num_heads",
        "model_feedforward_hidden",
    ]

    for column in factor_columns:
        if column not in results.columns:
            continue

        values = results[column].dropna().unique()
        values = _sort_values(values)

        print(f"{column}: {values}")


def experiment_table(
    results,
    dataset_name=None,
    filters=None,
    sort_by="best_val_mae",
    ascending=True,
):
    """
    Return a concise table of experiment results.
    """
    filtered = filter_experiments(
        results,
        dataset_name=dataset_name,
        filters=filters,
    )

    if sort_by not in filtered.columns:
        raise ValueError(
            f"Unknown sort column: '{sort_by}'."
        )

    columns = [
        "run_name",
        "model_name",
        "train_samples",
        "normalization",
        "learning_rate",
        "epochs_completed",
        "best_epoch",
        "best_val_mae",
        "val_r2_at_best_mae",
        "best_val_r2",
    ]

    columns = [
        c for c in columns
        if c in filtered.columns
    ]

    return (
        filtered
        .sort_values(sort_by, ascending=ascending)[columns]
        .reset_index(drop=True)
    )


def plot_factor_heatmap(
    results,
    row_factor,
    col_factor,
    metric="best_val_mae",
    dataset_name=None,
    filters=None,
    row_order=None,
    col_order=None,
    aggregate=None,
    value_format=".3f",
    title=None,
    figsize=None,
):
    """
    Plot a heatmap for any two experiment factors.

    Example:
        plot_factor_heatmap(
            results,
            row_factor="model_name",
            col_factor="learning_rate",
            metric="best_val_mae",
            dataset_name="atsp_n20",
            filters={
                "train_samples": 2000,
                "normalization": "none",
            },
        )

    By default, every heatmap cell must correspond to exactly
    one experiment. If multiple runs map to one cell, this
    function raises an error instead of silently aggregating.

    Set aggregate to "mean", "median", "min", or "max" only
    when aggregation is intentional.
    """
    filtered = filter_experiments(
        results,
        dataset_name=dataset_name,
        filters=filters,
    )

    for column in [row_factor, col_factor, metric]:
        if column not in filtered.columns:
            raise ValueError(
                f"Unknown column: '{column}'."
            )

    counts = (
        filtered
        .groupby([row_factor, col_factor], dropna=False)
        .size()
    )

    duplicate_cells = counts[counts > 1]

    if not duplicate_cells.empty and aggregate is None:
        candidate_factors = [
            "model_name",
            "train_samples",
            "normalization",
            "learning_rate",
            "batch_size",
            "seed",
            "model_embed_dim",
            "model_num_encoder_layers",
            "model_num_heads",
            "model_feedforward_hidden",
        ]

        still_varying = []

        for factor in candidate_factors:
            if factor not in filtered.columns:
                continue
            if factor in (row_factor, col_factor):
                continue
            if filtered[factor].nunique(dropna=False) > 1:
                still_varying.append(factor)

        raise ValueError(
            "Multiple experiments map to the same heatmap cell.\n"
            "Filter the remaining varying factors or explicitly "
            "set aggregate.\n"
            f"Still varying: {still_varying}"
        )

    if aggregate is None:
        pivot = filtered.pivot(
            index=row_factor,
            columns=col_factor,
            values=metric,
        )
    else:
        allowed = {"mean", "median", "min", "max"}

        if aggregate not in allowed:
            raise ValueError(
                f"aggregate must be one of {sorted(allowed)}."
            )

        pivot = filtered.pivot_table(
            index=row_factor,
            columns=col_factor,
            values=metric,
            aggfunc=aggregate,
        )

    if row_order is None:
        row_order = _sort_values(
            pivot.index.tolist()
        )

    if col_order is None:
        col_order = _sort_values(
            pivot.columns.tolist()
        )

    pivot = pivot.reindex(
        index=row_order,
        columns=col_order,
    )

    if figsize is None:
        figsize = (
            max(6, 1.4 * len(pivot.columns)),
            max(3.5, 0.9 * len(pivot.index)),
        )

    fig, ax = plt.subplots(
        figsize=figsize
    )

    matrix = pivot.to_numpy(
        dtype=float
    )

    image = ax.imshow(
        matrix,
        aspect="auto",
    )

    ax.set_xticks(
        np.arange(len(pivot.columns))
    )
    ax.set_xticklabels(
        [str(v) for v in pivot.columns]
    )

    ax.set_yticks(
        np.arange(len(pivot.index))
    )
    ax.set_yticklabels(
        [str(v) for v in pivot.index]
    )

    ax.set_xlabel(col_factor)
    ax.set_ylabel(row_factor)

    if title is None:
        parts = []
        if dataset_name is not None:
            parts.append(dataset_name)
        parts.append(metric)
        title = " — ".join(parts)

    ax.set_title(title)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]

            if np.isfinite(value):
                text = format(value, value_format)
            else:
                text = "—"

            ax.text(
                col_idx,
                row_idx,
                text,
                ha="center",
                va="center",
            )

    fig.colorbar(
        image,
        ax=ax,
        label=metric,
    )

    fig.tight_layout()

    return fig, ax, pivot


def plot_factor_comparison(
    results,
    factor,
    metric="best_val_mae",
    group_by=None,
    dataset_name=None,
    filters=None,
    title=None,
    figsize=(8, 5),
):
    """
    Plot how one factor affects a metric.

    Example:
        plot_factor_comparison(
            results,
            factor="train_samples",
            metric="best_val_mae",
            group_by="model_name",
            dataset_name="atsp_n20",
            filters={
                "normalization": "none",
                "learning_rate": 1e-4,
            },
        )
    """
    filtered = filter_experiments(
        results,
        dataset_name=dataset_name,
        filters=filters,
    )

    for column in [factor, metric]:
        if column not in filtered.columns:
            raise ValueError(
                f"Unknown column: '{column}'."
            )

    if group_by is not None and group_by not in filtered.columns:
        raise ValueError(
            f"Unknown group_by column: '{group_by}'."
        )

    fig, ax = plt.subplots(
        figsize=figsize
    )

    if group_by is None:
        ordered = filtered.sort_values(factor)

        ax.plot(
            ordered[factor],
            ordered[metric],
            marker="o",
        )
    else:
        for group_value, group in filtered.groupby(group_by):
            ordered = group.sort_values(factor)

            ax.plot(
                ordered[factor],
                ordered[metric],
                marker="o",
                label=str(group_value),
            )

        ax.legend(
            title=group_by
        )

    ax.set_xlabel(factor)
    ax.set_ylabel(metric)

    if title is None:
        title = f"{metric} vs {factor}"
        if dataset_name is not None:
            title = f"{dataset_name} — {title}"

    ax.set_title(title)
    ax.grid(alpha=0.25)

    fig.tight_layout()

    return fig, ax


def plot_training_curves(
    run_name,
    experiment_root="experiments_analysis1",
    metric="mae",
    figsize=(8, 5),
    max_epoch=None,
    ax=None,
    title=None,
):
    """
    Plot train and validation curves for one experiment.

    max_epoch truncates the curve; ax draws into an existing axis.
    """
    metrics_path = (
        Path(experiment_root)
        / run_name
        / "metrics.csv"
    )

    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics file does not exist: {metrics_path}"
        )

    metrics = pd.read_csv(
        metrics_path
    )

    if max_epoch is not None:
        metrics = metrics[metrics["epoch"] <= max_epoch]

    train_column = f"train_{metric}"
    val_column = f"val_{metric}"

    for column in [train_column, val_column]:
        if column not in metrics.columns:
            raise ValueError(
                f"Metric column not found: '{column}'."
            )

    if ax is None:
        fig, ax = plt.subplots(
            figsize=figsize
        )
    else:
        fig = ax.figure

    ax.plot(
        metrics["epoch"],
        metrics[train_column],
        label=f"Train {metric.upper()}",
    )

    ax.plot(
        metrics["epoch"],
        metrics[val_column],
        label=f"Validation {metric.upper()}",
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.upper())
    ax.set_title(run_name if title is None else title)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    return fig, ax
