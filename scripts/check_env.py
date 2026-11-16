"""Sanity checks for a4.env: maze graph, pellet tracking, ghost coordinates, speed, random baseline.

    python -m scripts.check_env
"""
import time

import numpy as np

from a4.env import make_env, RAM_GHOST_X, RAM_GHOST_Y
from a4.maze import ram_to_px

SUE_RGB = (180, 122, 48)


# Plays random games in B and D and prints the checks listed at the top of this file.
def main(episodes=100):
    for setting in ["B", "D"]:
        env = make_env(setting, "features")
        bad_moves = moves = 0
        pellet_err = []
        ghost_err = []
        outcomes = {}
        lengths = []
        t0, steps = time.time(), 0
        for ep in range(episodes):
            obs, info = env.reset(seed=10_000 + ep)
            rng = np.random.default_rng(ep)
            prev = info["pac_node"]
            while True:
                obs, r, term, trunc, info = env.step(int(rng.integers(0, 5)))
                steps += 1
                n = info["pac_node"]
                if n != prev:
                    moves += 1
                    if n not in env.maze.nbr[prev].values():
                        bad_moves += 1
                prev = n
                pellet_err.append((150 - info["pellets_left"]) - info["pellets"])
                if setting == "B" and ep < 5:  # only Sue is active in mode 1: compare with her sprite
                    frame = env.env.unwrapped.ale.getScreenRGB()[:172]
                    m = np.all(frame == SUE_RGB, axis=-1)
                    if m.sum() > 10:
                        ys, xs = np.nonzero(m)
                        ram = env.env.unwrapped.ale.getRAM()
                        gx, gy = ram_to_px(int(ram[RAM_GHOST_X[0]]), int(ram[RAM_GHOST_Y[0]]))
                        ghost_err.append((xs.mean() - gx, ys.mean() - gy))
                if term or trunc:
                    break
            outcomes[info["outcome"]] = outcomes.get(info["outcome"], 0) + 1
            lengths.append(info["decisions"])
        dt = time.time() - t0
        pe = np.array(pellet_err)
        print(f"Setting {setting}: random policy, {episodes} episodes")
        print(f"  outcomes {outcomes}, median length {np.median(lengths):.0f}")
        print(f"  node moves {moves}, not along a maze edge: {bad_moves}")
        print(f"  tracked minus RAM pellet count: mean {pe.mean():.2f}, max |err| {np.abs(pe).max()}")
        if ghost_err:
            g = np.array(ghost_err)
            print(f"  Sue sprite minus RAM position (px): mean {g.mean(0).round(2)}, sd {g.std(0).round(2)}")
        print(f"  speed {steps / dt:.0f} decisions/s (one core, incl. checks)")


if __name__ == "__main__":
    main()
