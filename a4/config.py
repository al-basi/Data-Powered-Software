"""Frozen experiment configuration, taken from the Part 1 prediction sheet (12.11.2026).

Any change to a value here must also be logged in Section 4 of the prediction sheet.
"""

ENV_ID = "ALE/MsPacman-v5"
FRAMESKIP = 4  # one decision = 4 emulator frames (ALE v5 default)

# Table 1 of the prediction sheet. Sticky actions apply per emulator frame (ALE v5).
SETTINGS = {
    "A": dict(mode=1, sticky=0.0, step_penalty=0.0),     # predictable
    "B": dict(mode=1, sticky=0.25, step_penalty=0.0),    # uncertain
    "C": dict(mode=1, sticky=0.25, step_penalty=-0.001), # B + per-decision penalty
    "D": dict(mode=0, sticky=0.25, step_penalty=0.0),    # unseen map: evaluation only
}

# A1: goal, failure, timeout
PELLET_GOAL = 40        # success: 40 pellets eaten before the first life is lost
MAX_DECISIONS = 1_000   # timeout (truncation)
SUCCESS_REWARD = 1.0    # terminal rewards: +1 success, FAIL_REWARD failure; plus the step penalty in C
# Reward when Ms. Pac-Man is caught (the first life is lost). The sheet implied 0; changed to -1 on 15.11.2026 after the pilot
# (one-step Q-learning and PPO in A never learned with 0). Log in Section 4. --fail-reward overrides it.
FAIL_REWARD = -1.0

# A4: the 5 shared actions (indices into the ALE minimal action set)
ACTIONS = ["NOOP", "UP", "RIGHT", "LEFT", "DOWN"]
N_ACTIONS = len(ACTIONS)

# A5: budget and evaluation
BUDGET = 300_000         # training decisions per run
SMALL_BUDGET = 100_000   # "small interaction budget" (P1)
TRAIN_SEEDS = [0, 1, 2, 3, 4]   # same list for both algorithms
TEST_EVERY = 25_000      # periodic test during training (not counted in the budget)
TEST_EPISODES = 20
TEST_SEED_BASE = 500_000
EVAL_EPISODES = 200
EVAL_SEED_BASE = 1_000_000  # evaluation seeds never overlap training/test seeds

# State discretisation for the Q-table (A4): maze distance bands to the nearest ghost,
# in maze steps between neighbouring pellet positions (8 px across, 12 px down).
GHOST_NEAR = 2    # <= 2 steps: near
GHOST_MEDIUM = 5  # 3-5 steps: medium, > 5: far
