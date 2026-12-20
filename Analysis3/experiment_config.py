"""Configurable, actor-free Gaussian value learning with completed-tour MCTS."""

EXPERIMENT_ROOT = "experiments_analysis3_value"
VAL_SAMPLES = 500
TEST_SAMPLES = 500
TRAIN_START = 1000

DATASETS = {
    "atsp_n20": {"file_path": "data/atsp_n20.h5", "num_nodes": 20},
}

LARGE_ENCODER = {
    "embed_dim": 256, "num_encoder_layers": 5, "num_heads": 16,
    "normalization": "batch", "feedforward_hidden": 1024,
}

MODELS = {
    "gaussian_rowcol": {
        "class_name": "GaussianPartialTourValueCritic",
        "kwargs": {
            **LARGE_ENCODER,
            "pooling": "row_col",
            "min_std": 1e-3,
            "beta": 0.5,
        },
    },
    "gaussian_row": {
        "class_name": "GaussianPartialTourValueCritic",
        "kwargs": {
            **LARGE_ENCODER,
            "pooling": "row",
            "min_std": 1e-3,
            "beta": 0.5,
        },
    },
}

PRETRAINED_SOURCES = {
    "gaussian_rowcol_raw_4000": {
        "checkpoint": (
            "experiments_analysis2/"
            "n20_train4000_gaussian_rowcol_none_lr0.0001/"
            "best_model.pt"
        ),
        "model": "gaussian_rowcol",
        "normalization": "none",
        "gaussian_uncertainty_pretrained": True,
    },
    "gaussian_rowcol_best_analysis3": {
        "checkpoint": (
            "experiments_analysis3_value/"
            "n20_gaussian_rowcol_pretrained_v2/"
            "best_model.pt"
        ),
        "model": "gaussian_rowcol",
        "normalization": "none",
        "gaussian_uncertainty_pretrained": True,
    },
}

DEFAULT_SEARCH = {
    "num_simulations": 16,
    "max_tree_depth": 7,
    "max_children": 5,
    "max_state_evaluations": 2500,
    "epsilon_rollout": 0.15,
    "epsilon_tree": 0.05,
    "uncertainty_beta": 1.0,
    "uct_exploration": 2.0,
    "critic_prior_weight": 1.0,
    "start_node": 0,
}

DEFAULT_TRAINING = {
    "train_samples": 2000,
    "batch_size": 8,
    "epochs": 20,  # extend this to resume long-running experiments
    "lr": 1e-4,
    "gradient_clip_norm": 1.0,
    "seed": 42,
    "warmup_epochs": 10,  # guarantees complete rollouts from epoch one
    "warmup_epsilon": 0.4,
    "tree_depth_range": [2, 7],  # randomize explicit search depth per training instance
    "max_training_states_per_instance": 128,
    "partial_state_batch_size": None,  # None = one batched forward per data batch
    "eval_simulations": 8,
    "eval_state_evaluations": 1500,
    "validation_interval": 5,  # long runs need not test 500 instances every epoch
}

EXPERIMENTS = []


def add_experiment(name, model, normalization, pretraining, *, search=None, training=None):
    settings = dict(DEFAULT_TRAINING)
    if training:
        settings.update(training)
    policy = dict(DEFAULT_SEARCH)
    if search:
        policy.update(search)
    EXPERIMENTS.append({
        "run_name": name,
        "dataset": "atsp_n20", "model": model,
        "train_samples": settings.pop("train_samples"),
        "input_normalization": normalization,
        "pretraining": dict(pretraining),
        "search": policy,
        "training": settings,
    })


add_experiment("n20_gaussian_rowcol_scratch", "gaussian_rowcol", "none",
               {"mode": "scratch"})

# Batch-size ablations for comparing partial-state GPU throughput.
add_experiment("n20_gaussian_rowcol_scratch_batch1", "gaussian_rowcol", "none",
               {"mode": "scratch"}, training={"batch_size": 1})
add_experiment("n20_gaussian_rowcol_scratch_batch32", "gaussian_rowcol", "none",
               {"mode": "scratch"}, training={"batch_size": 32})
add_experiment("n20_gaussian_rowcol_pretrained_v2", "gaussian_rowcol", "none",
               {
                   "mode": "full",
                   "strict": True,
                   "allow_mean_only": False,
                   "freeze": False,
                   "checkpoint": PRETRAINED_SOURCES[
                       "gaussian_rowcol_raw_4000"
                   ]["checkpoint"],
               })

# 24-hour continuations of the best Gaussian run.
# Batch 32 was fastest in the fixed-duration benchmark; batch 8 was second
# and showed a useful convergence advantage in the short-run comparison.
add_experiment("n20_gaussian_rowcol_best_pretrained_24h_batch32", "gaussian_rowcol", "none",
               {
                   "mode": "full",
                   "strict": True,
                   "allow_mean_only": False,
                   "freeze": False,
                   "checkpoint": PRETRAINED_SOURCES[
                       "gaussian_rowcol_best_analysis3"
                   ]["checkpoint"],
               },
               training={
                   "batch_size": 32,
                   "epochs": 200,
                   "partial_state_batch_size": None,
                   "validation_interval": 10,
                   "fixed_duration_seconds": 24 * 60 * 60,
               })
add_experiment("n20_gaussian_rowcol_best_pretrained_24h_batch8", "gaussian_rowcol", "none",
               {
                   "mode": "full",
                   "strict": True,
                   "allow_mean_only": False,
                   "freeze": False,
                   "checkpoint": PRETRAINED_SOURCES[
                       "gaussian_rowcol_best_analysis3"
                   ]["checkpoint"],
               },
               training={
                   "batch_size": 8,
                   "epochs": 100000,
                   "partial_state_batch_size": None,
                   "validation_interval": 10,
                   "fixed_duration_seconds": 24 * 60 * 60,
               })

# Ablation: ignore Gaussian std while keeping the mean trained by Gaussian NLL.
add_experiment("n20_gaussian_rowcol_mean_only_search", "gaussian_rowcol", "none",
               {"mode": "scratch"}, search={"uncertainty_beta": 0.0})
