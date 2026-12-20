# Experiment 1: whole-tour cost prediction

MatNet predicts the cost of the reference tour of an ATSP instance with 20 cities from its
cost matrix.

## Run

```bash
python -m Analysis1.run_experiment                 # all 52 runs
python -m Analysis1.run_experiment --list          # list the run names
python -m Analysis1.run_experiment --run n20_train2000_baseline_raw_lr1e-4
```

- There are 48 grid runs: 2 models × 2 input normalisations × 3 learning rates × 4 training
  sizes.
- The four configurations selected for Experiment 2 are run a second time, with a new data
  split and seed. These run names end in `_rep2`.
- Grid runs are set to 150 epochs, and the thesis analyses the first 100. The `_rep2` runs
  train for 100 epochs.

The data file `data/atsp_n20.h5` is included. To generate it yourself, delete it and run
`python -m Analysis1.ensure_data`. This also creates 30- and 40-city sets, which the thesis
does not use. The new OR-Tools reference tours will differ slightly from the included ones.

Results are written to `experiments_analysis1/<run name>/`.

## Figures and tables

Run `visualization/experiment1.ipynb`, or:

```bash
python -m Analysis1.exp1_figures
```

This prints the tables and saves the figures to `figures/experiment1/`.
