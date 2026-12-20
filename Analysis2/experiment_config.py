EXPERIMENT_ROOT = "experiments_analysis2"
FILE_PATH = "data/atsp_n20.h5"

MODEL = {
    "embed_dim": 256,
    "num_encoder_layers": 5,
    "num_heads": 16,
    "normalization": "batch",
    "feedforward_hidden": 1024,
}

SELECTED_CONFIGS = [
    ("baseline", "row", "none", 1e-4),
    ("rowcol", "row_col", "none", 1e-4),
    ("rowcol", "row_col", "instance_mean", 1e-4),
    ("baseline", "row", "instance_mean", 3e-5),
]

TRAIN_SIZES = (2000, 4000)

EXPERIMENTS = [
    {
        "run_name": (
            f"n20_train{train_samples}_{model_name}_"
            f"{normalization}_lr{learning_rate:g}"
        ),
        "model_name": model_name,
        "model_type": "deterministic",
        "file_path": FILE_PATH,
        "train_samples": train_samples,
        "normalization": normalization,
        "learning_rate": learning_rate,
        # The deterministic runs were trained with 32 matrices per batch:
        # their optimizer took ceil(train_samples / 32) steps per epoch
        # (checked 2026-12-18; this file said 256). The Gaussian runs below
        # used 256.
        "batch_size": 32,
        "num_workers": 4,
        "epochs": (1000 if normalization == "instance_mean" else 3000),
        "seed": 42,
        "model": {**MODEL, "pooling": pooling},
    }
    for train_samples in TRAIN_SIZES
    for model_name, pooling, normalization, learning_rate in SELECTED_CONFIGS
]

EXPERIMENTS.append(
    {
        "run_name": "n20_train4000_gaussian_rowcol_none_lr0.0001",
        "model_name": "gaussian",
        "model_type": "gaussian",
        "beta": 0.5,
        "file_path": FILE_PATH,
        "train_samples": 4000,
        "normalization": "none",
        "learning_rate": 1e-4,
        "batch_size": 256,
        "num_workers": 4,
        "epochs": 3000,
        "seed": 42,
        "model": {**MODEL, "pooling": "row_col"},
    }
)

for model_name, pooling, normalization, learning_rate, epochs in (
    ("baseline", "row", "none", 1e-4, 3000),
    ("rowcol", "row_col", "instance_mean", 1e-4, 1000),
    ("baseline", "row", "instance_mean", 3e-5, 1000),
):
    EXPERIMENTS.append(
        {
            "run_name": (
                f"n20_train4000_gaussian_{model_name}_"
                f"{normalization}_lr{learning_rate:g}"
            ),
            "model_name": "gaussian",
            "model_type": "gaussian",
            "beta": 0.5,
            "file_path": FILE_PATH,
            "train_samples": 4000,
            "normalization": normalization,
            "learning_rate": learning_rate,
            "batch_size": 256,
            "num_workers": 4,
            "epochs": epochs,
            "seed": 42,
            "model": {**MODEL, "pooling": pooling},
        }
    )
