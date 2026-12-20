# Learned Value Estimates for Routing

Code for the master's thesis *Learned Value Estimates for Routing*. MatNet value models learn
to predict the cost of asymmetric TSP (ATSP) tours and partial tours. They are then used to
guide a tree search and a VROOM-like vehicle-routing solver.

## Setup

Use Python 3.11 and install the pinned packages:

```bash
pip install -r requirements.txt
```

Run every command from this folder, for example `python -m Analysis1.run_experiment`.
The code uses a CUDA or Apple (MPS) GPU when one is available, and the CPU otherwise.

## Experiments

| Thesis | Code | How to run |
|---|---|---|
| Experiment 1: whole-tour cost prediction | `Analysis1/` | [Analysis1/README.md](Analysis1/README.md) |
| Experiment 2: partial-tour cost prediction | `Analysis2/` | [Analysis2/README.md](Analysis2/README.md) |
| Experiment 3: search-guided value learning | `Analysis3/`, `Analysis3_VR_setting_free_jump/`, `vrp_shared/` | [Analysis3/README.md](Analysis3/README.md) |
| Experiment 4: value-guided VROOM-like search | `Analysis4/` | [Analysis4/README.md](Analysis4/README.md) |
| Experiment 5: modified vehicle-routing objective | `Analysis5/` | [Analysis5/README.md](Analysis5/README.md) |

Run the experiments in order. Experiment 3 starts from an Experiment 2 checkpoint, and the
Experiment 5 figures also read the results of Experiment 4. `vrp_shared/` holds the
vehicle-routing data generator and the VROOM wrapper used in Experiment 3.

## Data

`data/atsp_n20.h5` holds the 6,000 ATSP instances with 20 cities used in Experiments 1 to 3,
with their reference tours. The file is included because the reference tours come from
OR-Tools under a time limit, so they depend on the machine. All other data are generated
with fixed seeds the first time they are needed.

## Results, figures and tables

Each run writes its results to a folder in this directory. The README of each experiment
names these folders. Checkpoints and results are not included.

`visualization/` has one notebook per experiment. Each notebook makes that experiment's
figures and tables in the thesis from the results and saves the figures to
`figures/experimentN/`. The notebooks call the functions in `Analysis1/exp1_figures.py`,
`Analysis2/exp2_figures.py` and so on. They find the results under the folder names given
in the READMEs, so keep those names.

## License

MIT. See [LICENSE](LICENSE).
