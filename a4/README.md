# Assignment 4: Q-learning vs PPO on Ms. Pac-Man

## Setup (Linux / WSL)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-a4.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m scripts.check_env          # sanity checks (maze graph, pellets, ghosts, random baseline)
```

## Reproduce the main experiment (one command)

```bash
JOBS=20 PYTHON=.venv/bin/python bash scripts/run_main.sh    # 30 runs: Q(λ) and PPO × A, B, C × seeds 0–4, B agents also on D
python -m scripts.summarise results/main                    # Part 2 tables + learning curves -> results/summary/
```

About 10–15 minutes on a 12-core AMD Ryzen 9 7900X with 20 parallel jobs; it uses the tuned config in `a4/tuned_hp.json`.

## Records

Everything the report cites, as produced by the commands below, is in the GitHub release
[`a4-results-v3`](https://github.com/al-basi/Data-Powered-Software/releases/tag/a4-results-v3). Unzip both files in
the repo root:

- `A4_results_main.zip` → `results/main/` (main experiment, incl. the per-decision traces used in Part 4)
- `A4_results_extra.zip` → `results/tune/`, `results/part3/`, `results/diag/`, `results/cross/`

Summaries (`results/summary/`, `results/states/`) are in git. Each run's `run.json` records its config, seed,
package versions and hardware; `requirements-a4.txt` pins the versions.

## Run

```bash
JOBS=22 PYTHON=.venv/bin/python bash scripts/overnight.sh   # everything: tuning -> main -> Part 3 (~75 min, 22 cores)
python -m scripts.summarise results/main results/part3      # tables + learning curves -> results/summary/
python -m a4.run --algo q --setting B --seed 0 --hp-file a4/tuned_hp.json   # one run with the tuned config
```

Pipeline (`scripts/jobs.py` writes the job lists, `scripts/run_jobs.sh` runs them in parallel and skips finished runs):

1. **Tuning, equal allowance** (`results/tune/`): 12 configurations per algorithm (default + 11 random draws from
   a fixed space), trained in A and B with tuning seeds 100–102. Chosen only on test-episode success at
   ≥ 225 000 decisions → `a4/tuned_hp.json` (+ `results/tune/selection.csv`).
2. **Main experiment** (`results/main/`): 2 algorithms × A, B, C × seeds 0–4 with the tuned config; B agents are
   also evaluated on D.
3. **Part 3** (`results/part3/`): one factor at a time around the tuned config, setting B, seeds 0–4.
4. **Part 3 checks** (after the above):
   - `python -m scripts.jobs diag | JOBS=20 PYTHON=.venv/bin/python bash scripts/run_jobs.sh results/diag`: diagnostic, B and C
     again with failure reward 0 (P4).
   - `python -m scripts.cross_eval results/main A B results/cross`: A agents played in B (P3).
   - `python -m scripts.predictions results/main results/cross results/diag > results/summary/predictions.md`: every
     Part 1 prediction checked against its own "Wrong if" rule, plus the three states in the evaluation traces.
   - `python -m scripts.place_states results/main results/states`: the three states placed by hand as the sheet
     planned (positions written into RAM, 5 variations per state, all 10 B agents), plus the same check at every
     qualifying place, with Ms. Pac-Man facing both ways in States 1 and 3. Writes `results/states/states.md`,
     `states_flipped.md` and `placements*.csv` (a few minutes).

Defaults in `a4/agents.py` are the starting point of tuning, not the reported config. Q-learning is Watkins's
Q(λ) (replacing traces, cut after exploratory actions, truncated below 0.001); `lam=0` gives one-step Q-learning.

Output per run, in `results/<algo>_<setting>_s<seed>[_<tag>]/`:

| File | Contents |
|---|---|
| `run.json` | config, hyperparameters, versions, hardware, runtimes, evaluation summary |
| `train_episodes.csv` | every training episode: training decisions so far, outcome, length, pellets, return |
| `tests.csv` | test every 25 000 decisions, 20 episodes, no learning (learning curves) |
| `eval_<S>.csv` | final evaluation, 200 episodes, own seeds, one row per episode |
| `trace_<S>.csv.gz` | every evaluation decision: positions, nearest ghost/pellet, action, the 5 Q-values or PPO probabilities, V, visit count (Q) |
| `q_table.npz` / `ppo.zip` | the trained agent (`QLearningAgent.load(dir)` / `PPOAgent.load(dir)`) |

## Code

| File | What |
|---|---|
| `a4/config.py` | everything fixed in the Part 1 sheet (settings A–D, goal, budget, seeds, eval) |
| `a4/maze.py` | maze graph (169 nodes) and pellet map read from the first screen; shortest paths |
| `a4/env.py` | the task: 5 actions, success/failure/timeout, step penalty, the two observations |
| `a4/agents.py` | `QLearningAgent` (table) and `PPOAgent` (Stable-Baselines3), same interface |
| `a4/run.py` | train → periodic tests → evaluation (+ D for B agents) → files above |

### Observations

- **Q-learning (`obs_type="table"`)**: one integer = Ms. Pac-Man's maze node (169) × nearest ghost (first move towards it along the maze: 4 × distance band near ≤ 2 / medium 3–5 / far > 5 maze steps: 3) × nearest pellet (first move towards it: 4) = 8 112 rows.
- **PPO (`obs_type="features"`)**: 51 numbers. Ms. Pac-Man's position and direction, the same nearest-ghost and nearest-pellet information, plus for each of the four ghosts: active flag, offset, maze distance, first move towards it.

### Facts checked in the emulator (ale-py 0.12.1)

- RAM: Ms. Pac-Man x/y = `ram[10]`/`ram[16]`, ghosts x = `ram[6..9]`, y = `ram[12..15]` (Sue, Inky, Pinky, Blinky), pellets eaten = `ram[119]`, **number of ghosts − 1 = `ram[19]`**. Screen pixel = (x − 8.3, y + 5.6).
- **Mode 1 (training) has 1 ghost (Sue); mode 0 (unseen map, D) has 4.** Modes 2 and 3 have 2 and 3. The maze is the same.
- **Death animation: `ram[39]` counts 73..83** from the moment Ms. Pac-Man is caught; the life counter drops
  19–20 decisions later. The env ends the episode (failure) at the catch.
- Random policy, 100 episodes (measured before the catch detection; failures now end ~20 decisions earlier): B 27 % success / 72 % failure; D 0 % success, median 187 decisions.
