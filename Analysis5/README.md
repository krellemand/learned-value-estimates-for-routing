# Experiment 5: modified vehicle-routing objective

This is the solver of Experiment 4 with a new objective: the largest edge of each route is
free, so a route costs its edge sum minus its largest edge. VROOM optimises the edge sum, and
its routes are scored with the new objective.

## Run

1. Train the critic inside the solver (200 training instances):

   ```bash
   python -m Analysis5.run_experiment --train-samples 200 --simulations 8 \
       --exact-completion-threshold 4 --validation-minutes 30 --search-workers 1 \
       --output experiment5_200_mps
   ```

   - This creates the instances and the VROOM baselines in `Analysis5/data/`.
   - The run ends by evaluating its best checkpoint on the 20 evaluation instances.
   - Training took about 5 minutes per instance in the thesis run.

2. Score VROOM's routes and the initial routes with the new objective:

   ```bash
   python -m Analysis5.exp5_evaluation --method posthoc
   python -m Analysis5.exp5_evaluation --method references
   ```

Results are written to `experiment5_200_mps/` and `experiment5_eval/`.

## Figures and tables

Run `visualization/experiment5.ipynb`. It uses the functions in `Analysis5/exp5_figures.py`
and saves the figures to `figures/experiment5/`. The notebook also reads the Experiment 4
results in `experiment4_continued_20261211_084005/`.
