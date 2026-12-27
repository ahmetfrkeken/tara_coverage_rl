# TARA: Complete Coverage of Unknown Disaster Environments with Deep RL

Course project for *Mobile Robots and Applications*, Bursa Technical University.

A robot starts in a 20×20 grid map it has never seen, senses only the 3×3 cells around it, and has to visit every
reachable cell. The controller is a **Dueling Double DQN with Prioritized Experience Replay (D3QN-PER)** written from
scratch in PyTorch. The network selects every move; no classical planner takes over.

![Visit counts with and without visit information](report/figures/loops.png)

*Same unseen map. Left: without visit information the agent loops until the step limit. Right: with it, the map is finished.*

## Results

Final test on three frozen maps, 100 runs per method and map (learned agents: 4 training seeds × 25 starts).

| Method | Success [%] (easy / medium / hard) | Median steps (easy / medium / hard) |
|---|---|---|
| D3QN-PER | 100 / 96 / 89 | 545.5 / 596 / 447.5 |
| D3QN (uniform replay) | 100 / 100 / 95 | 511.5 / 546.5 / 379.5 |
| Boustrophedon | 100 / 100 / 100 | **402 / 390 / 286.5** |
| Greedy frontier | 100 / 100 / 100 | 409 / 407 / 290 |
| Random | 0 / 0 / 0 | step limit |

- **Finishing the map:** showing the agent how often it has visited each cell, together with a revisit penalty that
  grows, raised success on 60 unseen maps from 12.5% to 100% (one seed; 96.7% on average over four seeds).
- **Prioritized replay did not help** in this task.
- **Classical planners still find shorter paths** on every map.

![Coverage over time](report/figures/coverage.png)

The full report is in [`report/`](report/), raw results are in [`results/final/`](results/final/).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                                     # 72 tests, about 1 minute
```

## Reproducing the results

The eight trained models used in the report are included under `runs/`, so no training is needed.

```bash
python evaluate.py --tag final --rl         # 1500 test runs, about 3 minutes; writes to results/final/
python tools/mann_whitney.py --tag final    # significance tests
python plots.py --tag final                 # figures
python make_gif.py --env zor --start 0      # side-by-side animation of the classical methods
```

Training one agent (about 1 hour on an Apple M1 Pro GPU) and the complete set of runs:

```bash
python train.py --seed 0 --out runs/my_run --size 20 --total-steps 500000 --egocentric --gamma 0.9 \
  --shaping-gamma 1.0 --stall-limit 100 --distance-channel relative --visit-channel --revisit-growth
python train.py --resume runs/my_run        # continue after an interruption
python tools/run_final.py                   # all runs of the seed study, four in parallel
```

Add `--method D3QN` for the agent without prioritized replay.

## Environment

| Item | Definition |
|---|---|
| Observation (7×20×20) | unknown, known free, known obstacle, covered, robot position, *compass*, *visits* |
| Compass | relative BFS distance to the nearest uncovered or unknown cell, computed only on the robot's own map |
| Visits | min(n, 10) / 10, where n is the number of times the robot has been in the cell |
| Actions | up, down, left, right; invalid moves are masked |
| Reward | new cell +1, revisit −0.1·min(n, 10), collision −1, step −0.01, completion +10, potential-based shaping |
| End of episode | all reachable cells covered (success), or 4 × the number of reachable cells in steps |

Training maps are generated on the fly with obstacle ratios 0.10, 0.20 and 0.30 in three structures (debris, rooms,
collapsed building). The test maps in `envs/test_maps/` (0.15, 0.25 and 0.40) are frozen, verified by SHA-256 when
loaded, and never used for training or model selection.

## Repository layout

```
envs/        environment, map generator, frozen test maps
agents/      network, D3QN agent, uniform and prioritized replay buffers, sum-tree
baselines/   random walk, greedy frontier, online Boustrophedon
train.py     training loop with validation, checkpoints and resume
evaluate.py  test protocol          plots.py  figures          make_gif.py  animations
tools/       diagnostics, training queue, significance tests
tests/       unit tests
runs/        trained models with their settings and validation curves
results/     raw test results and figures
report/      LaTeX source of the report and its figures
```

Code comments, command-line output and result column names are in Turkish; for example `basari` is success,
`izlem_suresi` is tracking time in steps and `zaman_s` is decision time in seconds.
