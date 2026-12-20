# Experiment 2: partial-tour cost prediction

MatNet predicts the remaining cost of partial tours along the reference tours (ATSP, 20
cities). The models have either a deterministic head or a Gaussian head.

## Run

1. Train the 12 runs:

   ```bash
   python -m Analysis2.run_experiment                  # all 12 runs
   python -m Analysis2.run_experiment --run-name n20_train4000_rowcol_none_lr0.0001
   ```

   Runs with normalised inputs (`instance_mean`) stop after 1,000 epochs, and the others
   after 3,000.

2. Continue the four normalised 4,000-instance runs to 3,000 epochs:

   ```bash
   for run in n20_train4000_rowcol_instance_mean_lr0.0001 \
              n20_train4000_baseline_instance_mean_lr3e-05 \
              n20_train4000_gaussian_rowcol_instance_mean_lr0.0001 \
              n20_train4000_gaussian_baseline_instance_mean_lr3e-05; do
       python -m Analysis2.continue_experiment --run-name $run --epochs 3000
   done
   ```

3. Average the predictions of each checkpoint over 16 forward passes:

   ```bash
   python -m Analysis2.state_predictions --all
   ```

   MatNet draws its initial embeddings at random in every forward pass, so the thesis
   evaluates the mean of 16 seeded passes.

Results are written to `experiments_analysis2/<run name>/`. Continued runs go to
`experiments_analysis2_continued/` and the averaged predictions to
`experiments_analysis2/state_predictions/`.

## Figures and tables

Run `visualization/experiment2.ipynb`. It uses the functions in `Analysis2/exp2_figures.py`
and saves the figures to `figures/experiment2/`.
