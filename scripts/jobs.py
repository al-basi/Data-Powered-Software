"""Job lists for the experiments. Each printed line is: <log name> <arguments for python -m a4.run>.

    python -m scripts.jobs tune            # equal tuning allowance: 12 configs per algorithm
    python -m scripts.jobs select DIR      # pick the tuned config from DIR's test episodes -> JSON on stdout
    python -m scripts.jobs main            # Part 2: 2 algorithms x A,B,C x 5 seeds (tuned config)
    python -m scripts.jobs part3           # Part 3: one factor at a time around the tuned config, B, 5 seeds
    python -m scripts.jobs diag            # Part 3 diagnostic: B and C with failure reward 0 (P4)
Run them all with scripts/overnight.sh (tune -> select -> main -> part3).

Tuning protocol (same for both algorithms):
  * 12 configurations each: the default + 11 drawn at random (fixed RNG seed) from the spaces below.
  * Trained in A and B with tuning seeds 100-102, which are never used for the reported runs.
  * Scored only on the periodic test episodes (test seeds), never on evaluation seeds:
    mean test success over the last 4 checkpoints (>= 225 000 decisions), averaged over settings and seeds;
    ties broken by mean test pellets in the same window.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

TUNE_SEEDS = [100, 101, 102]
TRAIN_SEEDS = [0, 1, 2, 3, 4]
N_CONFIGS = 12
SPACES = {
    "q": dict(alpha=[0.05, 0.1, 0.2, 0.4], gamma=[0.98, 0.99, 0.995], lam=[0.0, 0.8, 0.9, 0.95],
              eps_decay_frac=[0.2, 0.5, 0.8], eps_end=[0.01, 0.05, 0.1], q_init=[0.0, 0.5],
              train_ties=["first", "random"]),
    "ppo": dict(learning_rate=[1e-4, 3e-4, 1e-3], n_steps=[512, 1024, 2048], batch_size=[64, 256],
                n_epochs=[4, 10, 20], gamma=[0.98, 0.99, 0.995], ent_coef=[0.0, 0.01, 0.05],
                gae_lambda=[0.9, 0.95], clip_range=[0.1, 0.2, 0.3]),
}


# --hp key=value arguments for a4.run.
def hp_args(hp):
    return ("--hp " + " ".join(f"{k}={v}" for k, v in hp.items())) if hp else ""


# The 12 configurations per algorithm: the default plus 11 random draws (fixed RNG seed).
def configs(algo):
    rng = np.random.default_rng(2026 if algo == "q" else 2027)
    out, seen = [{}], set()
    while len(out) < N_CONFIGS:
        c = {k: v[int(rng.integers(len(v)))] for k, v in SPACES[algo].items()}
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


# Tuning jobs: every configuration x A,B x tuning seeds, no final evaluation.
def tune():
    for algo in ["q", "ppo"]:
        for i, c in enumerate(configs(algo)):
            for s, seed in itertools.product("AB", TUNE_SEEDS):
                tag = f"cfg{i:02d}"
                print(f"{algo}_{s}_s{seed}_{tag} --algo {algo} --setting {s} --seed {seed} --tag {tag} "
                      f"--eval-episodes 0 --no-trace {hp_args(c)}".rstrip())


# Scores each configuration on its test episodes and prints the winners as JSON (protocol above).
def select(d):
    import pandas as pd
    rows = []
    for algo in ["q", "ppo"]:
        for i, c in enumerate(configs(algo)):
            for s, seed in itertools.product("AB", TUNE_SEEDS):
                t = pd.read_csv(Path(d) / f"{algo}_{s}_s{seed}_cfg{i:02d}" / "tests.csv")
                t = t[t.decisions >= 225_000]
                rows.append(dict(algo=algo, cfg=i, setting=s, seed=seed, success=t.success.mean(),
                                 pellets=t.mean_pellets.mean(), hp=json.dumps(c)))
    df = pd.DataFrame(rows)
    df.to_csv(Path(d) / "tune_runs.csv", index=False)
    g = df.groupby(["algo", "cfg", "hp"]).agg(success=("success", "mean"), pellets=("pellets", "mean"))
    per = df.pivot_table(index=["algo", "cfg", "hp"], columns="setting", values="success", aggfunc="mean")
    g = g.join(per.add_prefix("success_"))
    g = g.reset_index().sort_values(["algo", "success", "pellets"], ascending=[True, False, False])
    g.to_csv(Path(d) / "selection.csv", index=False)
    print(g.round(3).to_string(index=False), file=sys.stderr)
    best = {a: json.loads(g[g.algo == a].iloc[0].hp) for a in ["q", "ppo"]}
    best["_selected"] = {a: int(g[g.algo == a].iloc[0].cfg) for a in ["q", "ppo"]}
    print(json.dumps(best, indent=1))


# Part 2 jobs: both algorithms x A,B,C x 5 seeds with the tuned configuration.
def main_jobs(hp_file):
    for algo, s, seed in itertools.product(["q", "ppo"], "ABC", TRAIN_SEEDS):
        print(f"{algo}_{s}_s{seed} --algo {algo} --setting {s} --seed {seed} --hp-file {hp_file}")


# One-factor-at-a-time changes around the tuned configuration, per algorithm.
def part3_variants(algo, base):
    from a4.agents import PPO_DEFAULTS, Q_DEFAULTS
    b = {**(Q_DEFAULTS if algo == "q" else PPO_DEFAULTS), **base}
    v = []
    if algo == "q":
        v += [("eps_fast", dict(eps_decay_frac=0.2)), ("eps_slow", dict(eps_decay_frac=0.9)),
              ("eps_const0.1", dict(eps_start=0.1, eps_end=0.1))]
        v += [(f"gamma{g}", dict(gamma=g)) for g in (0.95, 0.999)]
        v += [(f"alpha{round(b['alpha'] * f, 4)}", dict(alpha=min(1.0, round(b["alpha"] * f, 4)))) for f in (0.5, 2)]
        v += [(f"lam{l}", dict(lam=l)) for l in (0.0, 0.5, 0.95)]   # 0.0 = one-step Q-learning
    else:
        v += [(f"ent{e}", dict(ent_coef=e)) for e in (0.0, 0.01, 0.05, 0.1)]
        v += [(f"gamma{g}", dict(gamma=g)) for g in (0.95, 0.999)]
        v += [(f"lr{b['learning_rate'] * f:.0e}", dict(learning_rate=float(f"{b['learning_rate'] * f:.0e}")))
              for f in (1 / 3, 3)]
        v += [(f"epochs{e}", dict(n_epochs=e)) for e in (3, 10, 30)]
    # drop variants identical to the tuned baseline (the baseline runs are the main B runs)
    return [(tag, hp) for tag, hp in v if any(b.get(k) != val for k, val in hp.items())]


# Part 3 jobs: each variant in B with 5 seeds.
def part3(hp_file):
    tuned = json.loads(Path(hp_file).read_text())
    for algo in ["q", "ppo"]:
        for tag, hp in part3_variants(algo, tuned[algo]):
            for seed in TRAIN_SEEDS:
                print(f"{algo}_B_s{seed}_{tag} --algo {algo} --setting B --seed {seed} --tag {tag} "
                      f"--hp-file {hp_file} --no-trace {hp_args(hp)}".rstrip())


def diag(hp_file):
    """Part 3 diagnostic: B and C again with the sheet's original failure reward (0 instead of -1).
    Tests whether the -1 for failure (Section 4.2) is why the step penalty did not shorten failures (P4)."""
    for algo, s, seed in itertools.product(["q", "ppo"], "BC", TRAIN_SEEDS):
        print(f"{algo}_{s}_s{seed}_fail0 --algo {algo} --setting {s} --seed {seed} --tag fail0 "
              f"--fail-reward 0 --hp-file {hp_file} --no-trace")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        tune()
    elif cmd == "select":
        select(sys.argv[2])
    elif cmd == "main":
        main_jobs(sys.argv[2] if len(sys.argv) > 2 else "a4/tuned_hp.json")
    elif cmd == "part3":
        part3(sys.argv[2] if len(sys.argv) > 2 else "a4/tuned_hp.json")
    elif cmd == "diag":
        diag(sys.argv[2] if len(sys.argv) > 2 else "a4/tuned_hp.json")
