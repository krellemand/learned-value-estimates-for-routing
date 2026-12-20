# Experiment 3: search-guided value learning

A Gaussian Row+Col value model is trained without labels from the tours found by a UCT tree
search that it guides (ATSP, 20 cities). The trained model is then transferred to vehicle
routing.

Experiment 3 needs the Experiment 2 checkpoint
`experiments_analysis2/n20_train4000_gaussian_rowcol_none_lr0.0001/best_model.pt`.

## Run

1. Train from scratch and from the Experiment 2 model. The thesis trained both runs for 100
   epochs, so first set `"epochs": 100` in `DEFAULT_TRAINING` in
   `Analysis3/experiment_config.py` (the default is 20).

   ```bash
   python -m Analysis3.run_experiment --run n20_gaussian_rowcol_scratch
   python -m Analysis3.run_experiment --run n20_gaussian_rowcol_pretrained_v2
   ```

2. Continue from the best checkpoint of `pretrained_v2` with graph batches of 8 and 32:

   ```bash
   python -m Analysis3.run_experiment --run n20_gaussian_rowcol_best_pretrained_24h_batch8
   python -m Analysis3.run_experiment --run n20_gaussian_rowcol_best_pretrained_24h_batch32
   ```

   - Each call trains for at most 24 hours.
   - Running the same command again resumes from `last_model.pt`.
   - In the thesis, the batch 8 run was stopped by the time limit after 105 epochs. The
     batch 32 run was started twice and reached its 200 epochs after 43 hours.

3. Evaluate on the test instances, and measure the effect of batching (5 × 20 minutes for
   each setting):

   ```bash
   python -m Analysis3.exp3_evaluation
   python -m Analysis3.speed_benchmark
   ```

4. Transfer to vehicle routing (100 instances with 85 locations):

   ```bash
   python -m vrp_shared.data_generation.ensure_data
   # The ATSP model gives the starting routes for VROOM level 1
   python -m vrp_shared.run_seeded_vroom_experiment --run-name vr_n85_value_seeded_vroom_level1
   # Online training in the vehicle-routing setting (10,000 instances), then the same comparison
   python -m Analysis3_VR_setting_free_jump.run_experiment --objective standard \
       --carry-model-across-instances --num-instances 10000 \
       --output-root experiments_analysis3_VR_setting_standard \
       --run-name vr_n85_standard_mcts_online_carry_10000_20261130
   python -m vrp_shared.run_seeded_vroom_experiment \
       --checkpoint experiments_analysis3_VR_setting_standard/vr_n85_standard_mcts_online_carry_10000_20261130/last_model.pt \
       --run-name vr_n85_standard_mcts_carry_seeded_vroom_level1_10000
   ```

   Add `--resume` to continue an interrupted run.

Results are written to the following folders:

- `experiments_analysis3_value/<run name>/`: training runs.
- `experiments_analysis3_value/exp3_eval/`: test evaluation.
- `analysis3_speed/`: batching benchmark.
- `experiment3/`: vehicle-routing comparisons.
- `experiments_analysis3_VR_setting_standard/`: online run.

## Figures and tables

Run `visualization/experiment3.ipynb`. It uses the functions in `Analysis3/exp3_figures.py`
and saves the figures to `figures/experiment3/`.
