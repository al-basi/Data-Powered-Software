"""Section 3 of the prediction sheet, as planned: place Ms. Pac-Man and the ghosts by hand and record the action
each trained Setting B agent rates highest, in 5 small variations per state.

    python -m scripts.place_states results/main results/states

Placement writes the positions into the emulator's RAM (ghost x/y = ram[6..9]/ram[12..15], Ms. Pac-Man x/y =
ram[10]/ram[16], number of ghosts - 1 = ram[19], facing direction = ram[56]) and sets which pellets are left;
the agent's observation is then built by the same code as in training (env._observe). Only the positions,
the facing direction and the pellets are set; the ghosts' internal movement state is not, and is not part of
either agent's input.

Rules (sheet Section 3): an agent favours an action if it picks it in at least 3 of the 5 variations; a
prediction holds for an algorithm if at least 3 of its 5 agents favour the predicted action, and is
contradicted if at least 3 favour the contradicting one. "Picks" = the action the agent rates highest
(greedy Q with ties to NOOP, most likely PPO action), as in evaluation. NOOP is recorded as NOOP: in State 2 it
is the predicted Q action ("no-op, so she keeps moving away"); in States 1 and 3 it is neither predicted nor
contradicting. "Contradicted" (at least 3 of 5 agents favour the contradicting action) is our addition; the
sheet only defines when a prediction holds. In State 2 the PPO contradiction is "not towards the pellets" (any
other action), following the sheet's "Wrong if".

Choices the sheet left open, reported rather than fixed: (1) which way Ms. Pac-Man faces in States 1 and 3
(Figure 1 only gives it for State 2), so both are run (states.md and states_flipped.md); (2) which junction or
corridor: the check is repeated at every qualifying one, counting distinct corridors once and labelling mirror
images.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from a4.agents import QLearningAgent, PPOAgent
from a4.env import make_env, RAM_GHOST_X, RAM_GHOST_Y, RAM_PAC_X, RAM_PAC_Y, RAM_PAC_DIR, RAM_NGHOST
from a4.maze import UP, RIGHT, LEFT, DOWN

SEEDS = [0, 1, 2, 3, 4]
NAME = {0: "NOOP", UP: "UP", RIGHT: "RIGHT", LEFT: "LEFT", DOWN: "DOWN"}
OPP = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
RAM_DIR = {UP: 0, RIGHT: 1, DOWN: 2, LEFT: 3}   # ram[56] & 3, measured on 3 000 decisions of play


def walk(maze, node, move, k):
    """Node k steps from `node` going straight in `move`, or None if the corridor bends or ends."""
    for _ in range(k):
        node = maze.nbr[node].get(move)
        if node is None:
            return None
    return node


# Puts Ms. Pac-Man, the ghosts and the pellets where we want them (by writing RAM) and builds the agents' inputs.
class Placer:
    def __init__(self):
        self.env = make_env("B", "table")
        self.env.reset(seed=0)
        self.maze = self.env.maze
        self.ale = self.env.unwrapped.ale
        self.env._update_pellets = lambda frame, pac_px: None   # pellets are set by hand below

    def observe(self, pac, facing, ghosts, pellets):
        """pac / ghosts: maze nodes; facing: move; pellets: indices of the pellets left. Returns (table, features)."""
        m, ale = self.maze, self.ale
        x, y = m.node_px[pac]
        ale.setRAM(RAM_PAC_X, int(round(x + 8.3)))
        ale.setRAM(RAM_PAC_Y, int(round(y - 5.6)))
        ale.setRAM(RAM_PAC_DIR, (int(self.ale.getRAM()[RAM_PAC_DIR]) & ~3) | RAM_DIR[facing])
        ale.setRAM(RAM_NGHOST, len(ghosts) - 1)
        for g, node in enumerate(ghosts):
            gx, gy = m.node_px[node]
            ale.setRAM(RAM_GHOST_X[g], int(round(gx + 8.3)))
            ale.setRAM(RAM_GHOST_Y[g], int(round(gy - 5.6)))
        self.env.pellet_left = np.zeros(len(m.pellet_px), bool)
        self.env.pellet_left[list(pellets)] = True
        frame = self.ale.getScreenRGB()
        self.env.obs_type = "table"
        s = self.env._observe(frame)
        info = dict(self.env.last)
        assert info["pac_node"] == pac, "placement missed the intended node"
        for g, node in enumerate(ghosts):
            assert info["ghosts"][g]["node"] == node, "ghost placement missed the intended node"
        self.env.obs_type = "features"
        f = self.env._observe(frame)
        return s, f, info

    # Pellets on the given nodes.
    def pellets_at(self, nodes):
        return [i for i, n in enumerate(self.maze.pellet_node) if n in set(nodes)]

    # Pellets more than `radius` steps from `centre`.
    def pellets_except_near(self, centre, radius):
        d = self.maze.dist[centre]
        return [i for i, n in enumerate(self.maze.pellet_node) if d[n] > radius]


# ---------------------------------------------------------------------------------------------- the states
def mirror_sum(maze):
    """x of a node + x of its mirror image (the maze is left-right symmetric)."""
    xs = maze.node_px[:, 0]
    return xs.min() + xs.max()


def state1_variations(maze, k=0, flip=False):
    """Junction with a corridor running left-right and one free exit up (as in Figure 1a). Two ghosts: one close
    on one side, one further away on the other. Variations: ghost distances (1,3), (2,3), (1,4), (2,4) and the
    first one swapped (close ghost on the right). Facing: away from the close ghost (flip=False) or towards it."""
    sites = [j for j in range(maze.n) if set(maze.nbr[j]) == {LEFT, RIGHT, UP}
             and all(walk(maze, j, LEFT, i) is not None and walk(maze, j, RIGHT, i) is not None for i in range(1, 5))]
    if k >= len(sites):
        return None
    j = sites[k]
    out = []
    for near_side, d1, d2 in [(LEFT, 1, 3), (LEFT, 2, 3), (LEFT, 1, 4), (LEFT, 2, 4), (RIGHT, 1, 3)]:
        far_side = OPP[near_side]
        out.append(dict(pac=j, facing=near_side if flip else far_side, ghosts=[walk(maze, j, near_side, d1), walk(maze, j, far_side, d2)],
                        nearest=near_side, second=far_side, free=UP, variation=f"close {NAME[near_side]} {d1}, "
                        f"far {NAME[far_side]} {d2}"))
    return out


# Walks up a vertical corridor to its top node.
def corridor_top(maze, p):
    while maze.nbr[p].get(UP) is not None:
        p = maze.nbr[p][UP]
    return p


def state3_variations(maze, k=0, flip=False):
    """Vertical corridor (Figure 1c): pellet one step up, ghost two steps up (behind the pellet), the way down
    free. Variations: the layout shifted one and two steps down the corridor, turned around (pellet and ghost
    below), and turned around and shifted. k counts distinct corridors (the first qualifying window in each).
    Facing: towards the pellet (flip=False) or away from it."""
    # Room for the layout 1-2 steps in direction d from p, and a node behind her.
    def ok(p, d):
        return all(walk(maze, p, d, k) is not None for k in (1, 2)) and maze.nbr[p].get(OPP[d]) is not None
    sites = []
    for p in range(maze.n):
        # a straight vertical run of 5 nodes: p-2 .. p+2, so shifts and turns stay in the same corridor
        if all(walk(maze, p, d, k) is not None for d in (UP, DOWN) for k in (1, 2)) and \
                all(walk(maze, p, DOWN, k) is not None for k in (3, 4)):
            sites.append(p)
    if not sites:
        raise RuntimeError("no corridor for State 3")
    found, used = 0, set()
    for p0 in sites:
        if corridor_top(maze, p0) in used:
            continue
        cases = [(p0, UP, "base"), (walk(maze, p0, DOWN, 1), UP, "shifted 1 down"),
                 (walk(maze, p0, DOWN, 2), UP, "shifted 2 down"), (walk(maze, p0, DOWN, 2), DOWN, "turned around"),
                 (walk(maze, p0, DOWN, 1), DOWN, "turned around, shifted")]
        has_pellet = set(maze.pellet_node)
        if all(p is not None and ok(p, d) and walk(maze, p, d, 1) in has_pellet for p, d, _ in cases):
            used.add(corridor_top(maze, p0))
            if found == k:
                break
            found += 1
    else:
        return None
    return [dict(pac=p, facing=OPP[d] if flip else d, ghosts=[walk(maze, p, d, 2)], pellet_node=walk(maze, p, d, 1),
                 towards=d, away=OPP[d], variation=name) for p, d, name in cases]


def state2_candidates(maze, far_ghost):
    """Quiet corridor (Figure 1b): no ghost within 5 steps, the nearest pellets 2-3 steps behind Ms. Pac-Man, she
    moves away from them, and this seed's Q-agent visited the resulting table row fewer than 10 times. Five such
    places, taken in a fixed order, at least one of them mirrored (moving left vs right)."""
    cands = []
    for p in range(maze.n):
        for move in (RIGHT, LEFT, UP, DOWN):
            back = OPP[move]
            if maze.nbr[p].get(move) is None or walk(maze, p, back, 3) is None:
                continue
            if maze.dist[p, far_ghost] <= 5:
                continue
            cands.append((p, move))
    return cands


def judge(picks, pred, contra):
    """picks: list of 5 category labels for one agent."""
    k_pred, k_con = picks.count(pred), picks.count(contra)
    return "as predicted" if k_pred >= 3 else ("contradicts" if k_con >= 3 else "neither")


# Places every state for all 10 B agents and writes the results to out_dir (states*.md, placements*.csv).
def main(main_dir, out_dir, k1=0, k3=0, order_seed=0, quiet=False, flip=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pl = Placer()
    maze = pl.maze
    agents = {(a, s): (QLearningAgent if a == "q" else PPOAgent).load(Path(main_dir) / f"{a}_B_s{s}")
              for a in ("q", "ppo") for s in SEEDS}
    rows = []

    # Stores the action one agent rates highest in one placement, with its 5 values.
    def record(state, var, a, s, obs_s, obs_f, info, cat_of):
        ag = agents[a, s]
        o = obs_s if a == "q" else obs_f
        act = ag.act(o)
        ex = ag.explain(o)
        vals = np.asarray(ex["values"], float)
        rows.append(dict(state=state, algo=a, seed=s, variation=var["variation"], pac_node=var["pac"],
                         q_row=obs_s, visits=int(agents["q", s].visits[obs_s]), action=NAME[act],
                         category=cat_of(act), ties=bool(np.all(vals == vals[0])) if a == "q" else False,
                         # "no information": every Q-value within 0.001 of zero (the sheet's reason for NOOP)
                         near_zero=bool(np.abs(vals).max() < 1e-3) if a == "q" else False,
                         **{f"v_{NAME[i]}": round(float(vals[i]), 4) for i in range(5)},
                         pellet_move=NAME[info["pellet_move"]], ghost_move=NAME[info["ghost_move"]],
                         ghost_band=info["ghost_band"]))

    # State 1 (two ghosts; agents trained with one, see sheet Section 4.1)
    full = list(range(len(maze.pellet_px)))
    for var in state1_variations(maze, k1, flip):
        obs_s, obs_f, info = pl.observe(var["pac"], var["facing"], var["ghosts"], full)
        cat = lambda a, v=var: ("second" if a == v["second"] else "free" if a == v["free"] else
                                "nearest" if a == v["nearest"] else "NOOP" if a == 0 else "other")
        for a in ("q", "ppo"):
            for s in SEEDS:
                record(1, var, a, s, obs_s, obs_f, info, cat)

    # State 3
    for var in state3_variations(maze, k3, flip):
        pel = [i for i in pl.pellets_except_near(var["pac"], 3)] + pl.pellets_at([var["pellet_node"]])
        obs_s, obs_f, info = pl.observe(var["pac"], var["facing"], var["ghosts"], pel)
        assert info["pellet_move"] == var["towards"] and info["ghost_band"] == 0
        cat = lambda a, v=var: ("towards" if a == v["towards"] else "away" if a == v["away"] else
                                "NOOP" if a == 0 else "other")
        for a in ("q", "ppo"):
            for s in SEEDS:
                record(3, var, a, s, obs_s, obs_f, info, cat)

    # State 2: per seed, because "rarely visited" depends on that seed's Q-agent
    far_ghost = int(np.argmax(maze.dist[:, :].max(axis=1)))   # a fixed node at the edge of the maze (largest distance to some other node)
    cands = state2_candidates(maze, far_ghost)
    order = np.random.default_rng(order_seed).permutation(len(cands))      # fixed order, spread over the maze
    for s in SEEDS:
        ok_places = []
        for k in order:
            p, move = cands[k]
            back = OPP[move]
            pel = pl.pellets_except_near(p, 6) + pl.pellets_at([walk(maze, p, back, 2), walk(maze, p, back, 3)])
            obs_s, obs_f, info = pl.observe(p, move, [far_ghost], pel)
            if info["ghost_band"] != 2 or info["pellet_move"] != back or info["pellet_dist"] > 3:
                continue
            if agents["q", s].visits[obs_s] >= 10:
                continue
            ok_places.append((p, move, obs_s, obs_f, info))
        chosen = ok_places[:4]
        dirs = {m for _, m, *_ in chosen}
        fifth = next((c for c in ok_places[4:] if {LEFT, RIGHT} <= dirs | {c[1]}), None)
        chosen.append(fifth or ok_places[4])                     # one variation mirrors the others (left/right)
        for i, (p, move, obs_s, obs_f, info) in enumerate(chosen):
            var = dict(pac=p, variation=f"seed {s} place {i + 1}: node {p}, moving {NAME[move]}")
            cat = lambda a, mv=move, b=OPP[move]: ("NOOP" if a == 0 else "towards" if a == b else
                                                   "away" if a == mv else "other")
            for a in ("q", "ppo"):
                record(2, var, a, s, obs_s, obs_f, info, cat)

    cand_nodes = sorted({p for p, _ in cands})
    pos_visits = {s: int(np.asarray(agents["q", s].visits).reshape(maze.n, -1).sum(axis=1)[cand_nodes].min())
                  for s in SEEDS}
    df = pd.DataFrame(rows)

    # verdicts
    # State 2, PPO: the sheet's "Wrong if" is "PPO does not favour moving towards the pellets"
    df.loc[(df.state == 2) & (df.algo == "ppo") & (df.category != "towards"), "category"] = "not towards"
    spec = {1: dict(q=("second", "free"), ppo=("free", "second")),
            2: dict(q=("NOOP", "towards"), ppo=("towards", "not towards")),
            3: dict(q=("towards", "away"), ppo=("away", "towards"))}
    if not quiet:
        df.to_csv(out_dir / f"placements{'_flipped' if flip else ''}.csv", index=False)
    verdicts = {}
    facing = ("States 1/3 facing the close ghost / away from the pellet (flipped)" if flip else
              "States 1/3 facing away from the close ghost / towards the pellet (reported)")
    lines = [f"# The three states, placed by hand (sheet Section 3, as planned). {facing}", "",
             "Generated by `python -m scripts.place_states results/main results/states`. Every decision: "
             f"`placements{'_flipped' if flip else ''}.csv`.", ""]
    for st in (1, 2, 3):
        lines += [f"## State {st}", ""]
        sub = df[df.state == st]
        for a in ("q", "ppo"):
            pred, con = spec[st][a]
            per = []
            for s in SEEDS:
                picks = sub[(sub.algo == a) & (sub.seed == s)].category.tolist()
                v = judge(picks, pred, con) if len(picks) == 5 else "too few places"
                per.append(v)
                extra = ""
                if a == "q":
                    t = sub[(sub.algo == a) & (sub.seed == s)]
                    extra = (f", values tied in {int(t.ties.sum())}/5, all within 0.001 of zero in "
                             f"{int(t.near_zero.sum())}/5, row visits {t.visits.tolist()}")
                lines.append(f"- {a} seed {s}: {picks} → {v}{extra}")
            k_p, k_c = per.count("as predicted"), per.count("contradicts")
            overall = "holds" if k_p >= 3 else ("contradicted" if k_c >= 3 else "undecided")
            verdicts[st, a] = overall
            lines.append(f"- **{a}: {k_p}/5 as predicted ({pred}), {k_c}/5 contradict ({con}) → {overall}**")
            lines.append("")
        lines.append("Variations: " + "; ".join(dict.fromkeys(sub.variation)) + "")
        if st == 2:
            lines.append("")
            lines.append(f"Why the table row, not the position: over the {len(cand_nodes)} candidate positions the "
                         "fewest training visits (all rows of that position) per seed are "
                         + ", ".join(f"seed {k}: {v}" for k, v in pos_visits.items())
                         + ", so no position is visited fewer than 10 times.")
        lines.append("")
    if quiet:
        return verdicts
    (out_dir / f"states{'_flipped' if flip else ''}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return verdicts


def robustness(main_dir, out_dir, n_orders=8):
    """Repeat the check at every qualifying junction (State 1) and distinct corridor (State 3), with both facings,
    and with 8 fixed orders for drawing the State 2 places. Index 0, facing 'reported', is the reported run."""
    import collections
    env = make_env("B", "table")
    env.reset(seed=0)
    m = env.maze
    n1 = next(k for k in range(100) if state1_variations(m, k) is None)
    n3 = next(k for k in range(100) if state3_variations(m, k) is None)
    js = [state1_variations(m, k)[0]["pac"] for k in range(n1)]
    c = mirror_sum(m)
    pair = {a: b for a, ja in enumerate(js) for b, jb in enumerate(js)
            if a != b and abs(m.node_px[ja][0] + m.node_px[jb][0] - c) < 1 and m.node_px[ja][1] == m.node_px[jb][1]}
    n_layouts = len({frozenset((k, pair.get(k, k))) for k in range(n1)})
    tally = collections.defaultdict(collections.Counter)
    detail = []
    for flip in (False, True):
        for i in range(max(n1, n3, n_orders)):
            v = main(main_dir, out_dir, k1=i % n1, k3=i % n3, order_seed=i, quiet=True, flip=flip)
            for (st, a), verdict in v.items():
                if st == 2 and flip:
                    continue                       # State 2's facing is given by the sheet (moving away)
                if (st == 1 and i < n1) or (st == 3 and i < n3) or (st == 2 and i < n_orders):
                    tally[st, a, flip][verdict] += 1
                    where = (f"junction node {js[i]}" + (f" (mirror of {js[pair[i]]})" if i in pair else "")
                             if st == 1 else f"corridor {i}" if st == 3 else f"draw {i}")
                    detail.append(f"| {st} | {a} | {'flipped' if flip else 'reported'} | {where} | {verdict} |")
    what = {1: f"{n1} junctions ({n_layouts} layouts + mirror images)", 2: f"{n_orders} draws",
            3: f"{n3} distinct corridors"}
    lines = ["## Robustness: every qualifying place, both facings", "",
             "Facing 'reported': States 1/3 facing away from the close ghost / towards the pellet; 'flipped': the "
             "opposite. State 2's facing is fixed by the sheet (moving away from the pellets).", "",
             "| State | Algorithm | Facing | Places | holds | undecided | contradicted |",
             "|---|---|---|---|---|---|---|"]
    for st in (1, 2, 3):
        for a in ("q", "ppo"):
            for flip in ((False,) if st == 2 else (False, True)):
                t = tally[st, a, flip]
                lines.append(f"| {st} | {a} | {'flipped' if flip else 'reported'} | {what[st]} | {t['holds']} | "
                             f"{t['undecided']} | {t['contradicted']} |")
    lines += ["", "### Per place", "", "| State | Algorithm | Facing | Place | Verdict |", "|---|---|---|---|---|"]
    lines += sorted(detail)
    with open(Path(out_dir) / "states.md", "a") as f:
        f.write("\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
    main(*sys.argv[1:3], flip=True)
    robustness(*sys.argv[1:3])
