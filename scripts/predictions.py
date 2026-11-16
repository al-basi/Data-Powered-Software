"""Part 3: check every Part 1 prediction against its own "Wrong if" rule.

    python -m scripts.predictions results/main results/cross results/diag > results/summary/predictions.md

Each check uses the numbers and thresholds the sheet fixed before training (A6: 5 percentage points for
rates, 10 % for lengths and pellet counts). Inputs:
    results/main    the main runs (Part 2)
    results/cross   A agents played in B (scripts/cross_eval.py), for P3
    results/diag    the diagnostic runs with failure reward 0 (scripts/jobs.py diag), for P4
The three states are checked in evaluation traces (the sheet's fallback, "watching evaluation episodes"),
as a second check next to the hand placement (scripts/place_states.py); see the notes printed with them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from a4.maze import UP, RIGHT, LEFT, DOWN

SEEDS = range(5)
ALGOS = {"ppo": "PPO", "q": "Q(λ)"}
OPPOSITE = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
DIRNAME = {0: "NOOP", UP: "UP", RIGHT: "RIGHT", LEFT: "LEFT", DOWN: "DOWN"}


# Evaluation episodes of one run, played in setting `on`.
def ev(root, algo, setting, seed, on, tag=""):
    return pd.read_csv(Path(root) / f"{algo}_{setting}_s{seed}{'_' + tag if tag else ''}" / f"eval_{on}.csv")


# Share of episodes with outcome k.
def rate(df, k):
    return (df.outcome == k).mean()


# Text verdict from a prediction's 'Wrong if' test.
def verdict(wrong):
    return "**not supported** (the 'Wrong if' condition holds)" if wrong else "supported"


# ---------------------------------------------------------------------------------------------- P1-P6
# P1: pellets at 100k decisions, Q-learning vs PPO, Setting A.
def p1(main):
    out = ["### P1. Fastest with a small budget: Q-learning, in A",
           "Rule: wrong if, in the test at 100 000 decisions, PPO eats as many pellets as Q-learning (within 10 %) "
           "or more, mean over the 5 seeds.", "",
           "| | pellets at 100k, per seed | mean | test success at 100k (mean) |", "|---|---|---|---|"]
    m = {}
    for algo in ALGOS:
        rows = [pd.read_csv(Path(main) / f"{algo}_A_s{s}" / "tests.csv").set_index("decisions").loc[100_000]
                for s in SEEDS]
        p = [r.mean_pellets for r in rows]
        m[algo] = np.mean(p)
        out.append(f"| {ALGOS[algo]} | {' / '.join(f'{v:.1f}' for v in p)} | {m[algo]:.1f} | "
                   f"{np.mean([r.success for r in rows]):.2f} |")
    wrong = m["ppo"] >= 0.9 * m["q"]
    out += ["", f"PPO / Q(λ) = {m['ppo'] / m['q']:.2f}. P1 is {verdict(wrong)}.", ""]
    return out


# P2: sd of evaluation success over the 5 seeds, Setting B.
def p2(main):
    sd = {a: np.std([rate(ev(main, a, "B", s, "B"), "success") for s in SEEDS], ddof=1) for a in ALGOS}
    wrong = not (sd["ppo"] <= sd["q"] - 0.05)
    return ["### P2. Largest variation across seeds: Q-learning, in B",
            "Rule: wrong if the sd of evaluation success over the 5 seeds is not at least 5 points smaller for PPO.", "",
            f"sd of B evaluation success: PPO {sd['ppo']:.2f}, Q(λ) {sd['q']:.2f}. P2 is {verdict(wrong)}.", ""]


# P3: ghost distance and decisions per pellet, A agents vs B agents, both played in B.
def p3(main, cross):
    out = ["### P3. Stochastic transitions give safer, longer routes",
           "Rule: wrong if, in successful episodes played with sticky actions on, the B agents do not keep at least "
           "10 % more distance to the nearest ghost (median over the episode) than the A agents, or do not need at "
           "least 10 % more decisions per pellet. A agents were played in B for this (results/cross).", "",
           "| | trained | seeds with successes | successful episodes | median ghost distance | decisions per pellet |",
           "|---|---|---|---|---|---|"]
    res = {}
    for algo in ALGOS:
        for tr in "AB":
            seeds, n, gd, dpp = 0, 0, [], []
            for s in SEEDS:
                df = (pd.read_csv(Path(cross) / f"{algo}_A_s{s}_on_B.csv") if tr == "A" else ev(main, algo, "B", s, "B"))
                ok = df[df.outcome == "success"]
                if len(ok):
                    seeds += 1
                    n += len(ok)
                    gd.append(ok.median_ghost_dist.mean())        # per seed, then mean over seeds
                    dpp.append((ok.length / ok.pellets).mean())
            res[algo, tr] = (np.mean(gd) if gd else np.nan, np.mean(dpp) if dpp else np.nan)
            out.append(f"| {ALGOS[algo]} | {tr} | {seeds} | {n} | {res[algo, tr][0]:.2f} | {res[algo, tr][1]:.2f} |")
    out.append("")
    for algo in ALGOS:
        (ga, da), (gb, db) = res[algo, "A"], res[algo, "B"]
        if np.isnan(ga):
            out.append(f"- {ALGOS[algo]}: the A agents never succeed in B, so P3 cannot be checked.")
            continue
        wrong = not (gb >= 1.1 * ga and db >= 1.1 * da)
        out.append(f"- {ALGOS[algo]}: distance B/A = {gb / ga:.2f}, decisions per pellet B/A = {db / da:.2f}. "
                   f"P3 is {verdict(wrong)}.")
    return out + [""]


# Success, timeout, failure and failed-episode length, B vs C (also used for the diagnostic).
def p4_table(root, tag, title):
    out = [title, "", "| | trained | success | timeout | failure | failed-episode length | seeds with failures |",
           "|---|---|---|---|---|---|---|"]
    res = {}
    for algo in ALGOS:
        for s_ in "BC":
            dfs = [ev(root, algo, s_, s, s_, tag) for s in SEEDS]
            fl = [d[d.outcome == "failure"].length.mean() for d in dfs if (d.outcome == "failure").any()]
            r = dict(success=np.mean([rate(d, "success") for d in dfs]),
                     timeout=np.mean([rate(d, "timeout") for d in dfs]),
                     failure=np.mean([rate(d, "failure") for d in dfs]),
                     flen=np.mean(fl) if fl else np.nan, nf=len(fl))
            res[algo, s_] = r
            out.append(f"| {ALGOS[algo]} | {s_} | {r['success']:.2f} | {r['timeout']:.2f} | {r['failure']:.2f} | "
                       f"{r['flen']:.0f} | {r['nf']} |")
    out.append("")
    for algo in ALGOS:
        b, c = res[algo, "B"], res[algo, "C"]
        parts = [f"failed episodes C/B = {c['flen'] / b['flen']:.2f} (needs ≤ 0.90)",
                 f"timeouts {b['timeout']:.2f} → {c['timeout']:.2f} (needs a drop)",
                 f"success {b['success']:.2f} → {c['success']:.2f} (must not rise ≥ 0.05)"]
        wrong = not (c["flen"] <= 0.9 * b["flen"]) or c["timeout"] >= b["timeout"] or c["success"] >= b["success"] + 0.05
        out.append(f"- {ALGOS[algo]}: " + "; ".join(parts) + f". P4 is {verdict(wrong)}.")
    return out + [""]


# P4: does the step penalty (C) shorten failures and cut timeouts?
def p4(main):
    return (["### P4. A step penalty shortens failures, fewer timeouts, success same or lower",
             "Rule: wrong if C's failed episodes are not at least 10 % shorter than B's, C's timeout rate is as high "
             "as B's or higher, or C's success is at least 5 points higher. Means over the 5 seeds; failed-episode "
             "length is the mean over the seeds that have failures."]
            + p4_table(main, "", "Main runs (failure reward −1):"))


# P5: evaluation success minus late training success, Q-learning vs PPO.
def p5(main):
    out = ["### P5. Evaluation gain larger for Q-learning than for PPO",
           "Rule: wrong if PPO's gain is as large as Q-learning's or larger, or Q-learning's gain is below 5 points. "
           "Gain = evaluation success − success over the training episodes that end in the last 20 000 decisions, "
           "Setting B.", "", "| | training success (last 20k), per seed | evaluation success, per seed | mean gain |",
           "|---|---|---|---|"]
    g = {}
    for algo in ALGOS:
        tr, evs = [], []
        for s in SEEDS:
            t = pd.read_csv(Path(main) / f"{algo}_B_s{s}" / "train_episodes.csv")
            tr.append((t[t.decisions > 280_000].outcome == "success").mean())
            evs.append(rate(ev(main, algo, "B", s, "B"), "success"))
        g[algo] = np.mean(np.array(evs) - np.array(tr))
        out.append(f"| {ALGOS[algo]} | {' / '.join(f'{v:.2f}' for v in tr)} | {' / '.join(f'{v:.2f}' for v in evs)} "
                   f"| {g[algo]:+.2f} |")
    wrong = g["ppo"] >= g["q"] or g["q"] < 0.05
    return out + ["", f"P5 is {verdict(wrong)}.", ""]


# P6: the four conditions behind the sheet's recommendation.
def p6(main):
    m = {(a, on): [ev(main, a, "B", s, on) for s in SEEDS] for a in ALGOS for on in "BD"}
    fail = {a: np.mean([rate(d, "failure") for d in m[a, "B"]]) for a in ALGOS}
    succ = {(a, on): [rate(d, "success") for d in m[a, on]] for a in ALGOS for on in "BD"}
    sd = {a: np.std(succ[a, "B"], ddof=1) for a in ALGOS}
    share = {a: np.mean(succ[a, "D"]) / np.mean(succ[a, "B"]) for a in ALGOS}
    undecided = all(np.mean(succ[a, "D"]) < 0.05 for a in ALGOS)
    c1 = fail["q"] <= fail["ppo"]
    c2 = sd["ppo"] > sd["q"]
    c3 = (not undecided) and share["ppo"] < share["q"]
    c4 = all(np.mean(succ[a, "B"]) < 0.24 for a in ALGOS)
    yn = lambda b: "yes" if b else "no"
    return ["### P6. Recommend PPO for real use, Q-learning only for a quick demo",
            "Rule: wrong if at least one of (1)–(4) happens.", "",
            f"1. Q(λ) fails as rarely as PPO in B or more rarely: failure {fail['q']:.2f} vs {fail['ppo']:.2f} → {yn(c1)}",
            f"2. PPO varies more across seeds than Q(λ): sd {sd['ppo']:.2f} vs {sd['q']:.2f} → {yn(c2)}",
            f"3. On D, PPO keeps a smaller share of its B success: PPO {np.mean(succ['ppo', 'D']):.2f}/"
            f"{np.mean(succ['ppo', 'B']):.2f} = {share['ppo']:.2f}, Q(λ) {np.mean(succ['q', 'D']):.2f}/"
            f"{np.mean(succ['q', 'B']):.2f} = {share['q']:.2f} → {'undecided' if undecided else yn(c3)}",
            f"4. Neither beats random (24 %) in B → {yn(c4)}", "",
            f"P6 is {verdict(c1 or c2 or c3 or c4)}.", ""]


# ---------------------------------------------------------------------------------------------- states
def _moves(tr):
    """Ms. Pac-Man's current movement (from the previous decision's position) and the direction she actually
    goes after the action: the action itself, or her current movement for NOOP (Ms. Pac-Man keeps moving)."""
    tr = tr.sort_values(["episode", "t"]).copy()
    dx = tr.groupby("episode").pac_x.diff()
    dy = tr.groupby("episode").pac_y.diff()
    horiz = dx.abs() / 8 >= dy.abs() / 12                  # dominant axis in grid steps (8 px across, 12 down)
    mv = np.select([horiz & (dx > 0), horiz & (dx < 0), ~horiz & (dy > 0), ~horiz & (dy < 0)],
                   [RIGHT, LEFT, DOWN, UP], 0)
    mv[(dx.abs() > 20).to_numpy()] = 0                     # tunnel wrap
    tr["moving"] = mv
    tr["goes"] = np.where(tr.action == 0, tr.moving, tr.action)
    return tr


MIN_EPISODES = 5   # an agent is judged on a state only if it meets it in at least 5 evaluation episodes


def _judge(sel, cats, pred, contra):
    """Judge one agent on one state with the sheet's rule: it favours a category when > 50 % of its qualifying
    decisions fall in it. Categories may overlap, so the predicted and the contradicting category are each
    tested directly. Also reports the share on the first qualifying decision of each episode, so that one long
    stuck loop does not dominate."""
    n, n_ep = len(sel), (sel.episode.nunique() if len(sel) else 0)
    shares = {k: float(v.mean()) if n else np.nan for k, v in cats.items()}
    first_pred = float(cats[pred][~sel.episode.duplicated()].mean()) if n else np.nan
    if n_ep < MIN_EPISODES:
        verdict = "too few"
    elif shares[pred] > 0.5:
        verdict = "as predicted"
    elif shares[contra] > 0.5:
        verdict = "contradicts"
    else:
        verdict = "neither"
    return n, n_ep, shares, first_pred, verdict


# One markdown row of a state check.
def _row(algo, s, res, cats):
    n, n_ep, sh, first_pred, verdict = res
    return (f"| {ALGOS[algo]} | {s} | {n} | {n_ep} | " + " | ".join(f"{sh[k]:.2f}" for k in cats)
            + f" | {first_pred:.2f} | {verdict} |")


# Overall verdict per algorithm: holds / contradicted if at least 3 of 5 agents agree, else undecided.
def _tally(out, results):
    for algo in ALGOS:
        v = [r[-1] for r in results[algo]]
        k_pred, k_con = v.count("as predicted"), v.count("contradicts")
        overall = "holds" if k_pred >= 3 else ("contradicted" if k_con >= 3 else "undecided")
        out.append(f"- {ALGOS[algo]}: {k_pred}/5 agents as predicted, {k_con}/5 contradict, "
                   f"{v.count('too few')}/5 meet the state in fewer than {MIN_EPISODES} episodes → **{overall}**.")
    out.append("")


# The three states searched for in the evaluation traces (the second, weaker check).
def states(main):
    out = ["## The three states in evaluation traces (second check; hand placement: results/states)",
           "The states were placed by hand as the sheet planned (scripts/place_states.py, results/states). As a "
           "second, weaker check we also searched the recorded evaluation decisions. 'Goes' is the action, "
           "or Ms. Pac-Man's current movement when the action is NOOP (she keeps moving); her movement is inferred "
           "from the change in position since the previous decision. An agent favours a category when > 50 % of its "
           f"qualifying decisions fall in it; it is only judged if it meets the state in >= {MIN_EPISODES} episodes. "
           "A prediction holds for an algorithm if >= 3 of its 5 agents favour the predicted category and is "
           "contradicted if >= 3 favour the contradicting one (the sheet's 'Wrong if'). 'First per episode' is the "
           "predicted share using only the first qualifying decision of each episode. Frightened (blue) ghosts are "
           "not excluded; the trace has no flag for them.", ""]
    from a4.env import make_env
    env = make_env("D", "table")
    env.reset(seed=0)
    maze = env.get_wrapper_attr("maze")
    visits = {s: np.load(Path(main) / f"q_B_s{s}" / "q_table.npz")["visits"] for s in SEEDS}

    # All evaluation decisions of one B agent, with her movement added.
    def trace(algo, s, on):
        return _moves(pd.read_csv(Path(main) / f"{algo}_B_s{s}" / f"trace_{on}.csv.gz"))

    # State 2
    out += ["### State 2. Quiet, rarely visited corridor (Setting B)",
            "Qualifies: nearest ghost in the far band (> 5 steps), the Q(λ) agent of the same seed visited this table "
            "row (position x ghost x pellet, looser than the sheet's 'position') fewer than 10 times in training, "
            "and Ms. Pac-Man is moving directly away from the nearest pellet. Predicted: Q(λ) NOOP (keeps moving "
            "away), PPO turns towards the pellets. Contradicted if Q(λ) favours turning towards the pellets, or PPO "
            "keeps moving away.", "",
            "| | seed | decisions | episodes | NOOP | towards pellet | keeps moving away | first per episode | verdict |",
            "|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for algo in ALGOS:
        results[algo] = []
        for s in SEEDS:
            tr = trace(algo, s, "B")
            v = visits[s][tr.state.to_numpy()]
            sel = tr[(tr.ghost_band == 2) & (v < 10) & (tr.moving > 0) & (tr.moving == tr.pellet_move.map(OPPOSITE))]
            cats = {"NOOP": sel.action == 0, "towards": sel.goes == sel.pellet_move, "away": sel.goes == sel.moving}
            pred, contra = ("NOOP", "towards") if algo == "q" else ("towards", "away")
            res = _judge(sel, cats, pred, contra)
            results[algo].append(res)
            out.append(_row(algo, s, res, cats))
    out.append("")
    _tally(out, results)

    # State 3
    out += ["### State 3. Pellet next to an approaching ghost (Setting B)",
            "Qualifies: nearest pellet <= 1 step away, nearest ghost <= 2 steps away and closer than at the previous "
            "decision (approaching), and the first move towards both is the same. Predicted: Q(λ) goes towards the "
            "pellet, PPO goes away from the ghost (another open direction). Contradicted if Q(λ) favours moving away "
            "or PPO favours the pellet.", "",
            "| | seed | decisions | episodes | towards pellet/ghost | away (other open direction) | standing still "
            "| into a wall | first per episode | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for algo in ALGOS:
        results[algo] = []
        for s in SEEDS:
            tr = trace(algo, s, "B")
            closer = tr.groupby("episode").ghost_dist.diff() < 0
            sel = tr[(tr.pellet_dist <= 1) & (tr.ghost_band == 0) & (tr.ghost_move == tr.pellet_move) & closer]
            exit_ok = np.array([g in maze.nbr[nd] for g, nd in zip(sel.goes, sel.pac_node)], bool)
            cats = {"towards": sel.goes == sel.pellet_move,
                    "away": (sel.goes != sel.pellet_move) & (sel.goes > 0) & exit_ok,
                    "still": sel.goes == 0,
                    "wall": (sel.goes > 0) & ~exit_ok & (sel.goes != sel.pellet_move)}
            pred, contra = ("towards", "away") if algo == "q" else ("away", "towards")
            res = _judge(sel, cats, pred, contra)
            results[algo].append(res)
            out.append(_row(algo, s, res, cats))
    out.append("")
    _tally(out, results)

    # State 1: only possible in D (mode 1 has one ghost)
    out += ["### State 1. Caught between two ghosts (only possible in D)",
            "Qualifies: two ghosts within 5 maze steps, reached by different first moves, and at least one other "
            "exit at Ms. Pac-Man's node. Predicted: Q(λ) goes towards the second ghost (away from the nearest), "
            "PPO takes a free exit. Contradicted if Q(λ) favours the free exit or PPO favours the second ghost.", "",
            "| | seed | decisions | episodes | towards second ghost | free exit | towards nearest ghost | "
            "first per episode | verdict |", "|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for algo in ALGOS:
        results[algo] = []
        for s in SEEDS:
            tr = trace(algo, s, "D")
            rows = []
            for r in tr.itertuples():
                gs = []
                for g in ["sue", "inky", "pinky", "blinky"]:
                    gx, gy = getattr(r, f"{g}_x"), getattr(r, f"{g}_y")
                    if np.isnan(gx):
                        continue
                    gn = maze.node_at(gx, gy)
                    d = int(maze.dist[r.pac_node, gn])
                    if 0 < d <= 5:
                        gs.append((d, int(maze.first[r.pac_node, gn])))
                gs.sort()
                if len(gs) < 2:
                    continue
                m1 = gs[0][1]
                m2 = next((m for _, m in gs[1:] if m != m1), None)
                free = set(maze.nbr[r.pac_node]) - {m for _, m in gs}
                if m2 is not None and free:
                    rows.append(dict(episode=r.episode, second=r.goes == m2, free=r.goes in free, nearest=r.goes == m1))
            sel = pd.DataFrame(rows, columns=["episode", "second", "free", "nearest"])
            cats = {k: sel[k].astype(bool) for k in ["second", "free", "nearest"]}
            pred, contra = ("second", "free") if algo == "q" else ("free", "second")
            res = _judge(sel, cats, pred, contra)
            results[algo].append(res)
            out.append(_row(algo, s, res, cats))
    out.append("")
    _tally(out, results)
    return out


# Runs every check and writes results/summary/predictions.md.
def main(main_dir, cross, diag):
    out = ["# Part 1 predictions checked against the results", "",
           "Generated by `python -m scripts.predictions results/main results/cross results/diag`.", ""]
    out += p1(main_dir) + p2(main_dir) + p3(main_dir, cross) + p4(main_dir) + p5(main_dir) + p6(main_dir)
    if Path(diag).exists() and any(Path(diag).glob("*_fail0")):
        out += p4_table(diag, "fail0", "### Diagnostic: B and C again with failure reward 0 (the sheet's reward)")
    out += states(main_dir)
    print("\n".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
