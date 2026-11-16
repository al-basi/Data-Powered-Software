"""The Ms. Pac-Man task used by both agents (settings A-D of the prediction sheet).

make_env(setting, obs_type) returns a Gymnasium env with:
  * 5 actions (NOOP, UP, RIGHT, LEFT, DOWN)
  * reward +1 when 40 pellets are eaten before the first life is lost (success, episode ends),
    FAIL_REWARD (-1) when Ms. Pac-Man is caught (failure, episode ends), timeout after 1 000 decisions;
    setting C adds -0.001 per decision. The game's own score is only logged.
    "Caught" = the death animation starts (ram[39] in 73..83). The game removes the life only when the
    animation ends, 19-20 decisions later, while Ms. Pac-Man is frozen; ending the episode at the catch
    puts the failure reward on the decision that led to it (checked 15.11.2026: 90/90 life losses in
    30 full random games, onset always 19-20 decisions before the life counter drops, no false onsets).
  * obs_type="table": a single integer state for Q-learning
        (Ms. Pac-Man's maze node, nearest ghost: first move towards it (4) x distance band (3),
         nearest pellet: first move towards it (4))
  * obs_type="features": a float vector for PPO (positions of Ms. Pac-Man and all four ghosts,
        nearest ghost and pellet, see FEATURES)
  info always carries the raw quantities needed for the episode traces (Part 4).
"""
import gymnasium as gym
import numpy as np
import ale_py

from . import config as C
from .maze import Maze, ram_to_px, INF, UP, RIGHT, LEFT, DOWN

gym.register_envs(ale_py)

GHOSTS = ["sue", "inky", "pinky", "blinky"]   # RAM order; active ghosts are the first ram[19]+1
RAM_GHOST_X, RAM_GHOST_Y = [6, 7, 8, 9], [12, 13, 14, 15]
RAM_PAC_X, RAM_PAC_Y, RAM_PAC_DIR, RAM_DOTS, RAM_NGHOST = 10, 16, 56, 119, 19
RAM_ANIM, DEATH_ANIM = 39, range(73, 84)   # ram[39] counts 73..83 during the death animation
MOVES = [UP, RIGHT, LEFT, DOWN]
DIST_NORM = 30.0  # maze distances are divided by this and clipped to 1

FEATURES = (["pac_x", "pac_y"] + [f"pac_dir_{i}" for i in range(4)]
            + [f"pellet_move_{m}" for m in "URLD"] + ["pellet_dist"]
            + [f"ghost_move_{m}" for m in "URLD"] + ["ghost_near", "ghost_medium", "ghost_far", "ghost_dist"]
            + [f"{g}_{k}" for g in GHOSTS for k in ["active", "dx", "dy", "dist", "mU", "mR", "mL", "mD"]])

_MAZE = None  # identical in every episode (first maze), built once per process


# Ghost distance band: 0 near, 1 medium, 2 far (thresholds in config.py).
def _band(d):
    return 0 if d <= C.GHOST_NEAR else (1 if d <= C.GHOST_MEDIUM else 2)


def _geom_move(dx, dy):
    """Fallback direction when no maze path exists (ghost in the pen)."""
    if abs(dx) / 8 >= abs(dy) / 12:
        return RIGHT if dx >= 0 else LEFT
    return DOWN if dy >= 0 else UP


# Turns the Atari game into our task: 5 actions, our rewards and outcomes, table or feature observations.
class PacmanTask(gym.Wrapper):
    def __init__(self, env, step_penalty=0.0, obs_type="features"):
        super().__init__(env)
        self.step_penalty = step_penalty
        self.obs_type = obs_type
        self.action_space = gym.spaces.Discrete(C.N_ACTIONS)
        self.maze = None
        if obs_type == "features":
            self.observation_space = gym.spaces.Box(-1.0, 1.0, (len(FEATURES),), np.float32)
        # table observation space is set on first reset (needs the maze size)

    # ------------------------------------------------------------------ helpers
    # Number of Q-table rows: maze nodes x ghost move (4) x ghost band (3) x pellet move (4).
    @property
    def n_states(self):
        return self.maze.n * 4 * 3 * 4

    # The console's 128-byte RAM (positions, ghost count, pellet counter, animation).
    def _ram(self):
        return self.env.unwrapped.ale.getRAM()

    # Marks pellets next to Ms. Pac-Man as eaten once their pixels are gone from the screen.
    def _update_pellets(self, frame, pac_px):
        near = np.nonzero(self.pellet_left
                          & (np.abs(self.maze.pellet_px[:, 0] - pac_px[0]) <= 8)
                          & (np.abs(self.maze.pellet_px[:, 1] - pac_px[1]) <= 12))[0]
        for i in near:
            x, y = self.maze.pellet_px[i]
            patch = frame[int(y - .5):int(y - .5) + 2, int(x - 1.5):int(x - 1.5) + 4]
            if not np.all(patch == (228, 111, 111)):
                self.pellet_left[i] = False

    def _nearest_pellet(self, pac_node, pac_px):
        """Maze distance to the nearest remaining pellet and the first move towards it."""
        m = self.maze
        left = np.nonzero(self.pellet_left)[0]
        if not len(left):
            return 0, UP
        d = m.dist[pac_node, m.pellet_node[left]]
        k = left[int(d.argmin())]
        move = int(m.first[pac_node, m.pellet_node[k]]) or _geom_move(*(m.pellet_px[k] - pac_px))
        return int(d.min()), move

    def _ghosts(self, ram, pac_node, pac_px):
        """Position, maze distance and first move towards each of the four ghosts (RAM order)."""
        m = self.maze
        n_active = int(ram[RAM_NGHOST]) + 1
        ghosts = []
        for g in range(4):
            gx, gy = ram_to_px(int(ram[RAM_GHOST_X[g]]), int(ram[RAM_GHOST_Y[g]]))
            gn = m.node_at(gx, gy)
            dist = int(m.dist[pac_node, gn])
            if 0 < dist < INF:
                move = int(m.first[pac_node, gn])
            else:                                   # same node, or ghost in its pen (no maze path)
                move = _geom_move(gx - pac_px[0], gy - pac_px[1])
            ghosts.append(dict(active=g < n_active, x=gx, y=gy, node=gn, dist=dist, move=move))
        return ghosts

    # Reads RAM and screen, returns the Q-table row or the PPO features, and keeps the details for info/traces.
    def _observe(self, frame):
        ram = self._ram()
        pac_px = ram_to_px(int(ram[RAM_PAC_X]), int(ram[RAM_PAC_Y]))
        self._update_pellets(frame, pac_px)
        pac_node = self.maze.node_at(*pac_px)
        p_dist, p_move = self._nearest_pellet(pac_node, pac_px)
        ghosts = self._ghosts(ram, pac_node, pac_px)
        near = min((g for g in ghosts if g["active"]), key=lambda g: g["dist"])
        g_band = _band(near["dist"])

        # Q-table row: node x ghost move (4) x ghost band (3) x pellet move (4)
        state = ((pac_node * 4 + MOVES.index(near["move"])) * 3 + g_band) * 4 + MOVES.index(p_move)
        self.last = dict(pac_x=pac_px[0], pac_y=pac_px[1], pac_node=pac_node, pac_dir=int(ram[RAM_PAC_DIR]),
                         pellet_dist=p_dist, pellet_move=p_move, pellets_left=int(self.pellet_left.sum()),
                         ghost_dist=near["dist"], ghost_move=near["move"], ghost_band=g_band,
                         n_ghosts=sum(g["active"] for g in ghosts), ghosts=ghosts, state=state)
        if self.obs_type == "table":
            return state
        return self._features(ram, pac_px, p_dist, p_move, near, g_band, ghosts)

    def _features(self, ram, pac_px, p_dist, p_move, near, g_band, ghosts):
        """PPO input, in the order of FEATURES. Distances are scaled by DIST_NORM and clipped to 1."""
        v = np.zeros(len(FEATURES), np.float32)
        v[0], v[1] = pac_px[0] / 160, pac_px[1] / 172          # position
        v[2 + (int(ram[RAM_PAC_DIR]) & 3)] = 1                 # facing direction (one-hot)
        v[6 + MOVES.index(p_move)] = 1                         # nearest pellet: first move (one-hot)
        v[10] = min(p_dist / DIST_NORM, 1)                     #                 distance
        v[11 + MOVES.index(near["move"])] = 1                  # nearest ghost: first move (one-hot)
        v[15 + g_band] = 1                                     #                band (one-hot)
        v[18] = min(near["dist"] / DIST_NORM, 1)               #                distance
        for g, gh in enumerate(ghosts):                        # each ghost: 8 numbers
            o = 19 + 8 * g
            if gh["active"]:
                v[o] = 1
                v[o + 1] = (gh["x"] - pac_px[0]) / 160
                v[o + 2] = (gh["y"] - pac_px[1]) / 172
                v[o + 3] = min(gh["dist"] / DIST_NORM, 1)
                v[o + 4 + MOVES.index(gh["move"])] = 1
            else:
                v[o + 3] = 1                                   # inactive ghost: "far away", no direction
        return v

    # ------------------------------------------------------------------ gym API
    # New episode: builds the maze once, then resets pellets, lives and counters.
    def reset(self, **kw):
        global _MAZE
        frame, info = self.env.reset(**kw)
        if _MAZE is None:
            _MAZE = Maze(frame)
        self.maze = _MAZE
        if self.obs_type == "table":
            self.observation_space = gym.spaces.Discrete(self.n_states)
        self.pellet_left = np.ones(len(self.maze.pellet_px), bool)
        self.lives0 = self.env.unwrapped.ale.lives()
        self.dots0 = int(self._ram()[RAM_DOTS])
        self.t = 0
        self.score = 0.0
        obs = self._observe(frame)
        return obs, self._info(info, outcome=None)

    # One decision: step penalty, then success (40 pellets), failure (caught) or timeout (1000 decisions).
    def step(self, action):
        frame, game_r, term, trunc, info = self.env.step(int(action))
        self.t += 1
        self.score += game_r
        ram = self._ram()
        pellets = int(ram[RAM_DOTS]) - self.dots0
        reward = self.step_penalty
        outcome = None
        if int(ram[RAM_ANIM]) in DEATH_ANIM or self.env.unwrapped.ale.lives() < self.lives0 or term:
            outcome, term = "failure", True          # caught (life about to be lost) counts as failure
            reward += C.FAIL_REWARD
        elif pellets >= C.PELLET_GOAL:
            outcome, term = "success", True
            reward += C.SUCCESS_REWARD
        elif self.t >= C.MAX_DECISIONS:
            outcome, trunc = "timeout", True
        obs = self._observe(frame)
        return obs, reward, term, trunc, self._info(info, outcome, pellets)

    # Adds what the agent saw and the outcome to info (used by the logs and traces).
    def _info(self, info, outcome, pellets=0):
        info = dict(info)
        info.update(self.last, outcome=outcome, pellets=pellets, decisions=self.t, game_score=self.score)
        return info


# Builds the game for one setting (mode, sticky actions, step penalty from config.SETTINGS).
def make_env(setting="B", obs_type="features", render_mode=None):
    s = C.SETTINGS[setting]
    env = gym.make(C.ENV_ID, mode=s["mode"], frameskip=C.FRAMESKIP,
                   repeat_action_probability=s["sticky"], full_action_space=False,
                   render_mode=render_mode)
    return PacmanTask(env, step_penalty=s["step_penalty"], obs_type=obs_type)
