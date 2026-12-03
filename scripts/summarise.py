"""Tables and figures from the run folders.

    python -m scripts.summarise results/main [results/part3]

Writes into results/summary/:
    part2_by_seed.csv     one row per run x evaluation setting (seed-level, never pooled across seeds)
    part2_table.csv/.md   mean and sd over the 5 training seeds, per algorithm x evaluation setting
    part3_table.csv/.md   Part 3 variants (B, 5 seeds) next to the tuned baseline (main B runs)
    learning_curves.png   test success (20 episodes, no learning) every 25 000 decisions; thin = seed, thick = mean
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"ppo": "#2a78d6", "q": "#eb6834"}      # categorical slots 1-2 of the validated reference palette
NAME = {"ppo": "PPO", "q": "Q(λ)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# One row per run x evaluation setting, read from run.json and eval_*.csv.
def run_rows(root):
    rows = []
    for d in sorted(Path(root).glob("*_s*")):
        if not (d / "run.json").exists():
            continue
        info = json.loads((d / "run.json").read_text())
        for f in sorted(d.glob("eval_*.csv")):
            ev = f.stem.split("_")[1]
            e = pd.read_csv(f)
            succ, fail = e[e.outcome == "success"], e[e.outcome == "failure"]
            rows.append(dict(
                run=d.name, algo=info["algo"], trained=info["setting"], evaluated=ev, seed=info["seed"],
                tag=info.get("tag", ""), success=(e.outcome == "success").mean(),
                failure=(e.outcome == "failure").mean(), timeout=(e.outcome == "timeout").mean(),
                mean_return=e.ret.mean(), mean_pellets=e.pellets.mean(),
                len_success=succ.length.mean() if len(succ) else np.nan,
                len_failure=fail.length.mean() if len(fail) else np.nan,
                n_success=len(succ), n_failure = len(fail),
                decisions_per_s=info["training_decisions"] / info["runtime_s"]["train"],
                train_decisions=info["training_decisions"], train_s=info["runtime_s"]["train"],
                episodes=len(e), cpu=info["hardware"]["cpu"]))
    return pd.DataFrame(rows)


# Mean and sd over seeds per group, plus the per-seed success list.
def agg(df, keys):
    m = ["success", "failure", "timeout", "mean_return", "mean_pellets", "len_success", "len_failure", "train_s", "decisions_per_s"]
    g = df.groupby(keys)
    out = g[m].mean().add_suffix("_mean").join(g[["success", "failure", "timeout", "mean_return", "train_s"]].std(ddof=1).add_suffix("_sd"))
    out["seeds"] = g.size()
    out["len_success_seeds"] = g.len_success.count()
    out["len_failure_seeds"] = g.len_failure.count()
    out["n_success"] = g.n_success.sum()
    out["n_failure"] = g.n_failure.sum()
    out["success_by_seed"] = g.success.apply(lambda s: " / ".join(f"{v:.2f}" for v in s))
    return out.reset_index()


# Writes a table as markdown (floats to 2 decimals).
def to_md(df, cols, path):
    d = df[cols].copy()
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    Path(path).write_text("\n".join(lines) + "\n")


# Learning-curve figure: test success against training decisions, one panel per setting.
def curves(root, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, s in zip(axes, "ABC"):
        for algo in ["q", "ppo"]:
            ts = []
            for d in sorted(Path(root).glob(f"{algo}_{s}_s[0-9]")):
                t = pd.read_csv(d / "tests.csv")
                ax.plot(t.decisions / 1000, t.success, color=COL[algo], lw=0.8, alpha=0.35)
                ts.append(t.set_index("decisions").success)
            if ts:
                m = pd.concat(ts, axis=1).mean(axis=1)
                ax.plot(m.index / 1000, m.values, color=COL[algo], lw=2, label=NAME[algo])
                ax.annotate(NAME[algo], (m.index[-1] / 1000, m.values[-1]), xytext=(4, 0),
                            textcoords="offset points", color=INK, fontsize=8, va="center")
        ax.set_title(f"Setting {s}", color=INK, fontsize=10)
        ax.set_xlabel("training decisions (thousands)", color=MUTED, fontsize=9)
        ax.grid(color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlim(0, 330)
    axes[0].set_ylabel("test success rate", color=MUTED, fontsize=9)
    axes[0].set_ylim(-0.03, 1.03)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.93))
    fig.suptitle("Test success during training (20 episodes per point, no smoothing; thin lines = seeds 0–4, "
                 f"thick = mean). Source: {Path(root).name}/*_s0-4", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200)


# Builds the Part 2 table, the learning curves and, if a Part 3 folder is given, the Part 3 table.
def main():
    main_dir = Path(sys.argv[1])
    out = main_dir.parent / "summary"
    out.mkdir(exist_ok=True)
    df = run_rows(main_dir)
    df.to_csv(out / "part2_by_seed.csv", index=False)
    t = agg(df, ["algo", "trained", "evaluated"])
    t.to_csv(out / "part2_table.csv", index=False)
    cols = ["algo", "trained", "evaluated", "seeds", "success_mean", "success_sd", "success_by_seed",
            "failure_mean", "failure_sd", "timeout_mean", "timeout_sd", "mean_return_mean", "mean_return_sd",
            "len_success_mean", "len_success_seeds", "n_success",
            "len_failure_mean", "len_failure_seeds", "n_failure",
            "train_s_mean", "train_s_sd", "decisions_per_s_mean"]
    to_md(t, cols, out / "part2_table.md")
    print(t[cols].round(2).to_string(index=False))
    print("hardware:", df.cpu.unique().tolist())
    curves(main_dir, out / "learning_curves.png")
    if len(sys.argv) > 2:
        p3 = run_rows(sys.argv[2])
        base = df[df.trained == "B"].assign(tag="tuned (main)")
        p = pd.concat([base, p3])
        t3 = agg(p, ["algo", "tag", "evaluated"])
        t3.to_csv(out / "part3_table.csv", index=False)
        c3 = ["algo", "tag", "evaluated", "seeds", "success_mean", "success_sd", "success_by_seed",
              "failure_mean", "timeout_mean", "len_success_mean"]
        to_md(t3, c3, out / "part3_table.md")
        print(t3[c3].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
