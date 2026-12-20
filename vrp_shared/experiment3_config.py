"""Defaults for the vrp_shared VROOM versus value-model benchmark."""

EXPERIMENT_ROOT = "experiment3"
DEFAULT_RUN_NAME = "vr_n85_vroom_vs_value_200ep"
DEFAULT_DATASET_PATH = "vrp_shared/data/vr_n85.h5"
DEFAULT_CHECKPOINT_PATH = (
    "experiments_analysis3_value/"
    "n20_gaussian_rowcol_best_pretrained_24h_batch32/best_model.pt"
)

NUM_VEHICLES = 14
VEHICLE_CAPACITY = 6
MODEL_NUM_NODES = 20
BEAM_WIDTH = 4
MAX_EXCHANGE_ROUNDS = 1
MAX_EXCHANGE_CANDIDATES = 64
VROOM_EXPLORATION_LEVEL = 5
VROOM_THREADS = 1
