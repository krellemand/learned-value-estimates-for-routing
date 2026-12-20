"""Supervised online Gaussian value learning from completed ATSP search tours.

Search itself is non-differentiable: these functions collect true completion
costs and backpropagate only a Gaussian likelihood loss into the value model.
"""

from __future__ import annotations

import math
import random
import time

import torch

from .experiment_utils import append_metrics_csv, save_checkpoint
from .search import SearchConfig, search_atsp
from .state_utils import make_state, normalize_cost_matrix


def gaussian_nll(prediction, observed_remaining):
    """Gaussian negative log-likelihood, including the normalizing constant."""
    mean, std = prediction["mean"], prediction["std"]
    if mean.shape != observed_remaining.shape or std.shape != observed_remaining.shape:
        raise ValueError("Gaussian predictions and target must have identical shapes.")
    if not torch.all(std > 0):
        raise ValueError("Gaussian std must be positive.")
    return 0.5 * (((observed_remaining - mean) / std).square()
                  + 2 * std.log() + math.log(2 * math.pi))


def collect_completion_targets(
    normalized_matrix,
    rollout_tours,
    max_states,
    rng,
    *,
    active_nodes=None,
    free_jump=False,
):
    """Return observed cost-to-go targets for completed search rollouts.

    Standard tours yield ``(current, visited, remaining_cost)``. Active-subset
    tours may additionally use a free-jump objective, yielding the prefix's
    largest edge as a fourth state feature.
    Training targets retain *all* diverse observed outcomes of each state,
    instead of replacing observations with the best cost (which would change
    the intended Gaussian target distribution).
    """
    n = normalized_matrix.size(0)
    weight = normalized_matrix.detach().cpu().tolist()
    start_node = 0
    active = (
        tuple(node for node in range(n) if node != start_node)
        if active_nodes is None else tuple(active_nodes)
    )
    if (
        not active
        or len(set(active)) != len(active)
        or start_node in active
        or any(node < 0 or node >= n for node in active)
    ):
        raise ValueError("active_nodes must be a non-empty unique subset excluding node 0.")
    inactive_bits = ((1 << n) - 1) ^ sum(1 << node for node in active)
    initial_bits = inactive_bits | (1 << start_node)
    samples = []
    for tour in rollout_tours:
        if (
            len(tour) != len(active) + 1
            or tour[0] != start_node
            or set(tour[1:]) != set(active)
        ):
            raise ValueError("Training expected a complete tour of all active nodes.")
        edges = [weight[tour[i]][tour[i + 1]] for i in range(len(tour) - 1)]
        edges.append(weight[tour[-1]][start_node])
        suffix_cost = sum(edges)
        prefix_max_edge = 0.0
        bits = initial_bits
        for i in range(len(tour) - 1):
            city = tour[i]
            bits |= 1 << city
            visited = tuple(bool((bits >> j) & 1) for j in range(n))
            if free_jump:
                suffix_max_edge = max(edges[i:])
                target = suffix_cost - max(
                    0.0, suffix_max_edge - prefix_max_edge
                )
                samples.append(
                    (city, visited, float(target), float(prefix_max_edge))
                )
            else:
                samples.append((city, visited, float(suffix_cost)))
            suffix_cost -= edges[i]
            prefix_max_edge = max(prefix_max_edge, edges[i])
    if max_states is not None and len(samples) > max_states:
        # Random subset, but not only the best-performing rollouts; this is
        # necessary for meaningful distributional / variance learning.
        samples = rng.sample(samples, max_states)
    return samples


def _predict_samples_for_batch(model, normalized_matrix, sample_lists, start_node=0,
                               partial_state_batch_size=None):
    """Encode all ATSP graphs once; batch their collected partial states."""
    b, n, _ = normalized_matrix.shape
    device = normalized_matrix.device
    starts = torch.full((b,), start_node, dtype=torch.long, device=device)
    initial_mask = torch.zeros(b, n, dtype=torch.bool, device=device)
    initial_mask[:, start_node] = True
    td = make_state(normalized_matrix, starts, starts, initial_mask)
    row_embeddings, col_embeddings = model.encode(td)

    graph_ids = []
    currents = []
    visited_masks = []
    targets = []
    max_edges = []
    free_jump_mode = None
    for i, samples in enumerate(sample_lists):
        if not samples:
            continue
        sample_is_free_jump = len(samples[0]) > 3
        if any((len(sample) > 3) != sample_is_free_jump for sample in samples):
            raise ValueError("A context cannot mix free-jump and ordinary targets.")
        if free_jump_mode is not None and free_jump_mode != sample_is_free_jump:
            raise ValueError("A batch cannot mix free-jump and ordinary contexts.")
        free_jump_mode = sample_is_free_jump
        graph_ids.extend([i] * len(samples))
        currents.extend(s[0] for s in samples)
        visited_masks.extend(s[1] for s in samples)
        targets.extend(s[2] for s in samples)
        if sample_is_free_jump:
            max_edges.extend(s[3] for s in samples)
    if not graph_ids:
        raise RuntimeError("No completed rollout states were collected.")

    if partial_state_batch_size is not None:
        if isinstance(partial_state_batch_size, bool) or int(partial_state_batch_size) < 1:
            raise ValueError("training.partial_state_batch_size must be >= 1.")
        chunk_size = int(partial_state_batch_size)
    else:
        chunk_size = len(graph_ids)

    chunk_losses, chunk_stds, chunk_errors = [], [], []
    graph_ids_tensor = torch.tensor(graph_ids, device=device, dtype=torch.long)
    current_tensor = torch.tensor(currents, device=device, dtype=torch.long)
    masks_tensor = torch.tensor(visited_masks, device=device, dtype=torch.bool)
    target_tensor = torch.tensor(targets, device=device, dtype=normalized_matrix.dtype)
    for start in range(0, len(graph_ids), chunk_size):
        end = min(start + chunk_size, len(graph_ids))
        ids = graph_ids_tensor[start:end]
        k = end - start
        td_states = make_state(
            normalized_matrix.index_select(0, ids),
            current_tensor[start:end],
            torch.full((k,), start_node, dtype=torch.long, device=device),
            masks_tensor[start:end],
            max_edge_so_far=(
                torch.tensor(
                    max_edges[start:end],
                    dtype=normalized_matrix.dtype,
                    device=device,
                )
                if max_edges else None
            ),
        )
        prediction = model.value_from_embeddings(
            td_states,
            row_embeddings.index_select(0, ids),
            col_embeddings.index_select(0, ids),
        )
        target = target_tensor[start:end]
        chunk_losses.append(gaussian_nll(prediction, target))
        chunk_stds.append(prediction["std"].detach())
        chunk_errors.append((prediction["mean"] - target).abs().detach())

    losses = torch.cat(chunk_losses)
    mean_stds = torch.cat(chunk_stds)
    errors = torch.cat(chunk_errors)
    return {"loss": losses.mean(),
            "mean_predicted_std": mean_stds.mean(),
            "mean_absolute_error": errors.mean(),
            "num_states": len(graph_ids),
            "num_forward_calls": math.ceil(len(graph_ids) / chunk_size)}


def _search_settings(search_config, training, epoch, evaluation=False, seed_offset=0):
    args = dict(search_config)
    warmup = int(training.get("warmup_epochs", 0))
    if evaluation:
        args["num_simulations"] = training.get("eval_simulations", args["num_simulations"])
        args["max_state_evaluations"] = training.get(
            "eval_state_evaluations", args["max_state_evaluations"]
        )
        args["epsilon_rollout"] = 0.0
        args["epsilon_tree"] = 0.0
        # Evaluation is always allowed to use a Gaussian variance head once
        # it has received enough training. Pretraining may supply it earlier.
    if evaluation and epoch <= warmup and not training.get("std_pretrained", False):
        args["uncertainty_beta"] = 0.0
    if not evaluation and epoch <= warmup:
        args["max_tree_depth"] = 0  # rollout-only warmup for cost labels
        if not training.get("std_pretrained", False):
            args["uncertainty_beta"] = 0.0  # untrained std should not guide search
        args["epsilon_rollout"] = training.get("warmup_epsilon", 0.4)
    # Deterministic but varied across training examples and epochs.
    args["seed"] = int(training.get("seed", 42) + 1_000_003 * epoch + seed_offset)
    if not evaluation and epoch > warmup and training.get("tree_depth_range") is not None:
        depth_min, depth_max = training["tree_depth_range"]
        if not (0 <= depth_min <= depth_max):
            raise ValueError("training.tree_depth_range must be [min>=0, max>=min].")
        args["max_tree_depth"] = random.Random(args["seed"]).randint(depth_min, depth_max)
    return SearchConfig(**args)


def evaluate_model(model, dataloader, device, normalization, search_config, training, epoch=0):
    model.eval()
    costs, reference_costs = [], []
    unique, eval_count, simulations = [], [], []
    with torch.no_grad():
        instance_id = 0
        for batch in dataloader:
            matrix = batch["cost_matrix"].to(device=device, dtype=torch.float32)
            for graph in matrix:
                config = _search_settings(search_config, training, epoch,
                                          evaluation=True, seed_offset=instance_id)
                result = search_atsp(model, graph, normalization, config)
                costs.append(result["cost"])
                unique.append(result["unique_tours"])
                eval_count.append(result["model_evaluations"])
                simulations.append(result["num_simulations"])
                instance_id += 1
            if "step_costs" in batch:
                reference_costs.extend(batch["step_costs"].float().sum(1).tolist())
    if not costs:
        raise ValueError("Validation dataset is empty.")
    costs = torch.tensor(costs, dtype=torch.float64)
    metrics = {
        "num_samples": len(costs),
        "mean_cost": float(costs.mean()),
        "median_cost": float(costs.median()),
        "std_cost": float(costs.std(unbiased=False)),
        "mean_unique_tours": sum(unique) / len(unique),
        "mean_model_evaluations": sum(eval_count) / len(eval_count),
        "mean_simulations": sum(simulations) / len(simulations),
    }
    if reference_costs:
        ref = torch.tensor(reference_costs, dtype=costs.dtype)
        if len(ref) != len(costs):
            raise ValueError("Number of reference costs differs from instances.")
        gap = (costs - ref) / ref.clamp_min(1e-8) * 100.0
        metrics.update({
            "reference_mean_cost": float(ref.mean()),
            "mean_gap_percent": float(gap.mean()),
            "median_gap_percent": float(gap.median()),
            "beat_reference_percent": float((costs < ref).float().mean() * 100),
        })
    return metrics


def train_model(model, train_loader, val_loader, optimizer, epochs,
                experiment_dir, device, normalization, search_config, training,
                start_epoch=1, best_val_gap=float("inf"), config=None):
    """Continue training Gaussian mean+std, saving best and resumable checkpoints.

    MCTS is used only as a data-generation process. Every simulation produces
    a terminal tour, so supervised targets are available in epoch one.
    """
    metrics_path = f"{experiment_dir}/metrics.csv"
    benchmark_seconds = float(training.get("speed_benchmark_seconds", 0.0))
    fixed_duration_seconds = float(training.get("fixed_duration_seconds", 0.0))
    duration_seconds = fixed_duration_seconds or benchmark_seconds
    benchmark_start = time.perf_counter()
    disable_validation = bool(training.get("disable_validation", False))
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        search_seconds = 0.0
        train_seconds = 0.0
        model.train()
        stats = {"loss": 0.0, "std": 0.0, "mae": 0.0, "tour_cost": 0.0,
                 "unique": 0.0, "evaluations": 0.0, "states": 0,
                 "forward_calls": 0}
        n_batches = 0
        instance_id = 0
        for batch in train_loader:
            matrix = batch["cost_matrix"].to(device=device, dtype=torch.float32)
            normalized, _ = normalize_cost_matrix(matrix, normalization)
            samples_for_batch = []
            batch_tour_costs = []
            for i, graph in enumerate(matrix):
                search = _search_settings(search_config, training, epoch, seed_offset=instance_id)
                search_start = time.perf_counter()
                result = search_atsp(model, graph, normalization, search)
                search_seconds += time.perf_counter() - search_start
                rng = random.Random(search.seed + 5)
                samples_for_batch.append(collect_completion_targets(
                    normalized[i], result["rollout_tours"],
                    training.get("max_training_states_per_instance", 128), rng
                ))
                batch_tour_costs.append(result["cost"])
                stats["unique"] += result["unique_tours"]
                stats["evaluations"] += result["model_evaluations"]
                instance_id += 1
            train_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_info = _predict_samples_for_batch(
                model, normalized, samples_for_batch, search_config.get("start_node", 0),
                training.get("partial_state_batch_size")
            )
            loss_info["loss"].backward()
            if training.get("gradient_clip_norm") is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               training["gradient_clip_norm"])
            optimizer.step()
            train_seconds += time.perf_counter() - train_start
            stats["loss"] += float(loss_info["loss"].detach())
            stats["std"] += float(loss_info["mean_predicted_std"])
            stats["mae"] += float(loss_info["mean_absolute_error"])
            stats["states"] += loss_info["num_states"]
            stats["forward_calls"] += loss_info["num_forward_calls"]
            stats["tour_cost"] += sum(batch_tour_costs)
            n_batches += 1
            if epoch == 1:
                print(
                    f"Epoch 1 batch {n_batches}/{len(train_loader)} | "
                    f"Gaussian NLL {float(loss_info['loss'].detach()):.4f} "
                    f"| mean std {float(loss_info['mean_predicted_std']):.4f} "
                    f"| MAE {float(loss_info['mean_absolute_error']):.4f} "
                    f"| states {loss_info['num_states']}",
                    flush=True,
                )
            elif n_batches == 1 or n_batches % 50 == 0:
                print(
                    f"Epoch {epoch:4}/{epochs} batch {n_batches}/{len(train_loader)} "
                    f"| Gaussian NLL {float(loss_info['loss'].detach()):.4f}",
                    flush=True,
                )
        interval = int(training.get("validation_interval", 1))
        if interval < 1:
            raise ValueError("training.validation_interval must be >= 1")
        do_validate = (
            not disable_validation
            and (epoch == 1 or epoch % interval == 0 or epoch == epochs)
        )
        if do_validate:
            validation_start = time.perf_counter()
            val = evaluate_model(model, val_loader, device, normalization,
                                 search_config, training, epoch=epoch)
            validation_seconds = time.perf_counter() - validation_start
        else:
            val = {"mean_cost": float("nan"), "mean_unique_tours": float("nan"),
                   "mean_model_evaluations": float("nan")}
            validation_seconds = 0.0
        checkpoint_start = time.perf_counter()
        by_batches = max(n_batches, 1)
        row = {
            "epoch": epoch,
            "train_gaussian_nll": stats["loss"] / by_batches,
            "train_mae_normalized": stats["mae"] / by_batches,
            "train_predicted_std_normalized": stats["std"] / by_batches,
            "train_mean_best_tour_cost": stats["tour_cost"] / max(instance_id, 1),
            "train_mean_unique_tours": stats["unique"] / max(instance_id, 1),
            "train_mean_model_evaluations": stats["evaluations"] / max(instance_id, 1),
            "train_num_states": stats["states"],
            "train_forward_calls": stats["forward_calls"],
            "train_batch_size": int(training.get("batch_size", len(train_loader.dataset))),
            "train_partial_state_batch_size": int(
                training.get("partial_state_batch_size")
                if training.get("partial_state_batch_size") is not None
                else max(stats["states"] // max(n_batches, 1), 1)
            ),
            "epoch_search_seconds": search_seconds,
            "epoch_training_seconds": train_seconds,
            "epoch_validation_seconds": validation_seconds,
            "val_mean_cost": val["mean_cost"],
            "val_mean_gap_percent": val.get("mean_gap_percent", float("nan")),
            "val_beat_reference_percent": val.get("beat_reference_percent", float("nan")),
            "val_mean_unique_tours": val["mean_unique_tours"],
            "val_mean_model_evaluations": val["mean_model_evaluations"],
        }
        score = val.get("mean_gap_percent", val["mean_cost"])
        if do_validate and score < best_val_gap:
            best_val_gap = score
            save_checkpoint(f"{experiment_dir}/best_model.pt", model, optimizer,
                            epoch, best_val_gap, config or {})
        save_checkpoint(f"{experiment_dir}/last_model.pt", model, optimizer,
                        epoch, best_val_gap, config or {})
        checkpoint_seconds = time.perf_counter() - checkpoint_start
        epoch_seconds = time.perf_counter() - epoch_start
        append_metrics_csv_state = row
        append_metrics_csv_state["epoch_checkpoint_seconds"] = checkpoint_seconds
        append_metrics_csv_state["epoch_total_seconds"] = epoch_seconds
        metrics_path_row = append_metrics_csv_state
        append_metrics_csv(metrics_path, metrics_path_row)
        print(f"Epoch {epoch:4}/{epochs} | Gaussian NLL {row['train_gaussian_nll']:.4f} "
              f"| train best tour {row['train_mean_best_tour_cost']:.4f} "
              f"| val cost {val['mean_cost']:.4f} "
              f"| val gap {val.get('mean_gap_percent', float('nan')):.2f}% "
              f"| search {search_seconds:.1f}s "
              f"| train {train_seconds:.1f}s "
              f"| val {validation_seconds:.1f}s "
              f"| checkpoint {checkpoint_seconds:.1f}s "
              f"| total {epoch_seconds:.1f}s",
              flush=True)
        if duration_seconds > 0:
            elapsed = time.perf_counter() - benchmark_start
            if elapsed >= duration_seconds:
                print(
                    f"Fixed-duration run stopped after {elapsed:.1f}s "
                    f"({epoch} completed epoch(s)).",
                    flush=True,
                )
                break
    return best_val_gap
