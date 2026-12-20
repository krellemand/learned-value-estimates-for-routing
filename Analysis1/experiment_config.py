# ============================================================
# Global settings
# ============================================================

EXPERIMENT_ROOT = "experiments_analysis1"

# ============================================================
# Fixed dataset split
# ============================================================

VAL_SAMPLES = 500
TEST_SAMPLES = 500
TRAIN_START = 1000


# ============================================================
# Datasets
# ============================================================

DATASETS = {

    "atsp_n20": {
        "file_path": "data/atsp_n20.h5",
        "num_nodes": 20,
    },

    "atsp_n40": {
        "file_path": "data/atsp_n40.h5",
        "num_nodes": 40,
    },

}


# ============================================================
# Models
# ============================================================

MODELS = {

    "matnet_baseline": {

        "class_name": "MatNetCritic",

        "kwargs": {
            "embed_dim": 256,
            "num_encoder_layers": 5,
            "num_heads": 16,
            "normalization": "batch",
            "feedforward_hidden": 1024,
        },
    },


    "matnet_row_col": {

        "class_name": "MatNetRowColCritic",

        "kwargs": {
            "embed_dim": 256,
            "num_encoder_layers": 5,
            "num_heads": 16,
            "normalization": "batch",
            "feedforward_hidden": 1024,
        },
    },

}


# ============================================================
# Experiment sweep settings
# ============================================================

MODELS_TO_TEST = [
    "matnet_baseline",
    "matnet_row_col",
]


LEARNING_RATES = [
    3e-4,
    1e-4,
    3e-5,
]


NORMALIZATIONS = [
    "none",
    "instance_mean",
]


TRAIN_SIZES = [
    300,
    600,
    1200,
    2000,
]


BATCH_SIZE = 32

# Start relatively short.
# Good experiments can later be increased to 40, 60, etc.
EPOCHS = 150

SEED = 42


# ============================================================
# Naming helpers
# ============================================================

MODEL_NAMES = {
    "matnet_baseline": "baseline",
    "matnet_row_col": "rowcol",
}


LR_NAMES = {
    3e-4: "3e-4",
    1e-4: "1e-4",
    3e-5: "3e-5",
}


NORMALIZATION_NAMES = {
    "none": "raw",
    "instance_mean": "norm",
}


# ============================================================
# Generate experiments
# ============================================================

EXPERIMENTS = []


for train_samples in TRAIN_SIZES:

    for model in MODELS_TO_TEST:

        for normalization in NORMALIZATIONS:

            for learning_rate in LEARNING_RATES:

                model_name = MODEL_NAMES[
                    model
                ]

                normalization_name = (
                    NORMALIZATION_NAMES[
                        normalization
                    ]
                )

                lr_name = LR_NAMES[
                    learning_rate
                ]

                run_name = (
                    f"n20_"
                    f"train{train_samples}_"
                    f"{model_name}_"
                    f"{normalization_name}_"
                    f"lr{lr_name}"
                )

                EXPERIMENTS.append({

                    "run_name":
                        run_name,

                    "dataset":
                        "atsp_n20",

                    "train_samples":
                        train_samples,

                    "model":
                        model,

                    "normalization":
                        normalization,

                    "learning_rate":
                        learning_rate,

                    "batch_size":
                        BATCH_SIZE,

                    "epochs":
                        EPOCHS,

                    "seed":
                        SEED,
                })

# ============================================================
# Second replicate of the four configurations carried into
# Experiment 2 (Table tab:n20-selected-models).
#
# Independent data: validation 3000-3499, test 3500-3999,
# training 4000-5999 of data/atsp_n20.h5 (instances 5000-5999
# were appended on 2026-12-16 with the same (42, index) seeding).
# Independent model initialisation: seed 43.
# ============================================================

REPLICATE_SPLIT = {
    "val_start": 3000,
    "val_samples": VAL_SAMPLES,
    "test_start": 3500,
    "test_samples": TEST_SAMPLES,
    "train_start": 4000,
}

REPLICATE_SEED = 43

SELECTED_CONFIGURATIONS = [
    # (model, normalization, learning_rate)
    ("matnet_baseline", "none", 1e-4),
    ("matnet_row_col", "none", 1e-4),
    ("matnet_row_col", "instance_mean", 1e-4),
    ("matnet_baseline", "instance_mean", 3e-5),
]

for model, normalization, learning_rate in SELECTED_CONFIGURATIONS:

    run_name = (
        f"n20_train2000_"
        f"{MODEL_NAMES[model]}_"
        f"{NORMALIZATION_NAMES[normalization]}_"
        f"lr{LR_NAMES[learning_rate]}_rep2"
    )

    EXPERIMENTS.append({
        "run_name": run_name,
        "dataset": "atsp_n20",
        "train_samples": 2000,
        "model": model,
        "normalization": normalization,
        "learning_rate": learning_rate,
        "batch_size": BATCH_SIZE,
        # Same budget as the original selected runs.
        "epochs": 100,
        "seed": REPLICATE_SEED,
        "split": REPLICATE_SPLIT,
    })
