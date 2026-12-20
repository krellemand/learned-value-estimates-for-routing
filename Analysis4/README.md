# Experiment 4: value-guided VROOM-like search

A VROOM-like local search for vehicle routing uses a Gaussian MatNet critic to guide its
route searches. The problem has 64 customers and 5 vehicles with capacity 13. The critic is
trained from random weights inside the solver. VROOM levels 1 and 5 are the references.

## Run

1. Train the critic inside the solver. The thesis run was stopped by hand after 103 of 200
   training instances. It was then continued for 97 instances with seed 43:

   ```bash
   python -m Analysis4.run_experiment --train-samples 200 --simulations 8 \
       --exact-completion-threshold 4 --validation-minutes 30 --search-workers 1 \
       --output experiment4_overnight_20261209_214456
   python -m Analysis4.run_experiment --checkpoint experiment4_overnight_20261209_214456/last_model.pt \
       --seed 43 --train-samples 97 --simulations 8 --exact-completion-threshold 4 \
       --validation-minutes 30 --search-workers 1 --output experiment4_continued_20261211_084005
   ```

   - The first call creates the instances and the VROOM baselines in `Analysis4/data/`.
   - The second call matches the settings of the original continuation, but
     `--checkpoint` restores only the critic's weights, not the optimiser state.
   - The continuation ends by evaluating its best checkpoint on the 20 evaluation instances.
   - Training took about 4 minutes per instance in the thesis runs.

2. Run the reference variants and the analyses on the 20 evaluation instances:

   ```bash
   for method in training_reference two_opt exact posthoc critic_accuracy vroom_two_opt; do
       python -m Analysis4.exp4_evaluation --method $method
   done
   python -m Analysis4.exp4_evaluation --method operator_check
   python -m Analysis4.exp4_evaluation --method partition_eval
   ```

   - `two_opt` and `exact` can be split over processes with `--shard i --num-shards n`.
   - `critic_accuracy` also needs the Experiment 2 checkpoint
     `experiments_analysis2/n20_train4000_gaussian_rowcol_none_lr0.0001/best_model.pt`.

3. Vary the search effort at inference:

   ```bash
   python -m Analysis4.exp4_evaluation --method inference --beam-width 1 --simulations 0
   for s in 0 2 8 16; do
       python -m Analysis4.exp4_evaluation --method inference --beam-width 4 --simulations $s
   done
   ```

4. Run the search with one prediction per candidate route (the root test):

   ```bash
   for method in exact trained untrained inplace; do
       python -m Analysis4.exp4_budget root --method $method
   done
   ```

5. Time the prediction head, the encoder and a tree search on one CPU thread:

   ```bash
   python -m Analysis4.exp4_budget timing
   python -m Analysis4.exp4_head_share
   ```

Results are written to the two training folders above, to `experiment4_eval/` and to
`experiment4_budget/`.

## Figures and tables

Run `visualization/experiment4.ipynb`. It uses the functions in `Analysis4/exp4_figures.py`
and saves the figures to `figures/experiment4/`.
