"""Evaluate trained agents in another setting, without further training (for prediction P3).

    python -m scripts.cross_eval results/main A B results/cross

P3 compares agents trained in A with agents trained in B when both play the same game with sticky actions on.
The main runs evaluate A agents only in A, so this plays each <algo>_A_s<seed> agent in B with the same
200 evaluation seeds as the B agents. Writes <out>/<algo>_A_s<seed>_on_B.csv (one row per episode).
"""
import sys
from pathlib import Path

from a4 import config as C
from a4.agents import PPOAgent, QLearningAgent
from a4.run import play


# Loads every <algo>_<trained>_s<seed> agent and plays it in `evaluated` with the evaluation seeds.
def main(root, trained, evaluated, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(Path(root).glob(f"*_{trained}_s[0-9]")):
        algo = d.name.split("_")[0]
        agent = (QLearningAgent if algo == "q" else PPOAgent).load(d)
        df, _ = play(agent, evaluated, C.EVAL_EPISODES, C.EVAL_SEED_BASE)
        df.to_csv(out / f"{d.name}_on_{evaluated}.csv", index=False)
        print(d.name, "on", evaluated, df.outcome.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
