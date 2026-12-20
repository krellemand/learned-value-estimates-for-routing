"""Defaults for online Analysis3-style value learning in the VRP solver."""

EXPERIMENT_ROOT = "experiments_analysis3_VR_setting_free_jump"
FREE_JUMP_RUN_NAME = "vr_n85_free_jump_mcts_online"
STANDARD_RUN_NAME = "vr_n85_standard_mcts_online"
RUN_NAME = FREE_JUMP_RUN_NAME

BASE_CHECKPOINT = (
    "experiments_analysis3_value/"
    "n20_gaussian_rowcol_best_pretrained_24h_batch32/best_model.pt"
)

NUM_INSTANCES = 100
NUM_NODES = 85
NUM_VEHICLES = 14
VEHICLE_CAPACITY = 6
BASE_SEED = 2027

EVALUATIONS_PER_INSTANCE = 100
MCTS_SIMULATIONS_PER_ROUTE = 8
MCTS_TREE_DEPTH = 4
MCTS_MAX_CHILDREN = 5
MCTS_STATE_EVALUATION_BUDGET = 512
MAX_TRAINING_STATES_PER_ROUTE = 128
LEARNING_RATE = 1e-5
GRADIENT_CLIP_NORM = 1.0
RESET_MODEL_PER_INSTANCE = True
