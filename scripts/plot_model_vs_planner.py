"""Model or planner? Real-env return against REAL-ENV steps: SAC trained in the
real env, SAC trained entirely inside the exact true dynamics or a learned
(coverage-trained) model, and MBPO with its learned model, on the true dynamics
and on coverage data. SAC inside a model takes no real-env steps, so it is drawn
flat from x = 0 at its final return (mean of its last 10% of evals); the
learned model's offline coverage data is not counted, as for MBPO's coverage arm.

    python scripts/plot_model_vs_planner.py [--runs runs] [--old-runs DIR]

``--old-runs``: the exp/eig-sufficiency runs dir, for the Walker SAC and MBPO
baselines (eigsuff_o2o, eigsuff_d4rl_mbpo_nd). Pendulum MBPO is the
action-scaling-fixed rerun (eigsuff_pendulum_fixed). Bands: ±1 standard error
over seeds; seeds still running count up to the steps they have reached.
"""

import argparse
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import plot_eigsuff_grid as grid

TAG = "eval/mean_return"
OLD = "/home/steven/Github/model-uncertainty-exploration/.claude/worktrees/exp-eig-sufficiency/runs"


def is_sac(train_env):
    return lambda c: c.get("algo") == "sac" and not c.get("dataset") and (
        c.get("train_env") or "real"
    ) == train_env


def is_label(label):
    return lambda c: c.get("label") == label


# (legend label, color, line style, {env: [(runs key, experiment, match)]})
# Colors: the validated default categorical slots 1-6, in order.
SERIES = [
    ("SAC, real env", "#257de0", "-", {
        "Pendulum-v1": [("new", "eigsuff_pendulum_long", is_sac("real"))],
        "D4RL-Walker2d": [("old", "eigsuff_o2o", is_sac("real"))],
    }),
    ("SAC in true dynamics (0 real steps)", "#f47230", ":", {
        "Pendulum-v1": [("new", "eigsuff_sac_in_true_sim", is_sac("true_model"))],
        "D4RL-Walker2d": [("new", "eigsuff_sac_in_true_sim", is_sac("true_model"))],
    }),
    ("SAC in learned model (0 real steps)", "#00b894", ":", {
        "Pendulum-v1": [("new", "eigsuff_pendulum_sac_in_model", is_sac("learned_model"))],
        "D4RL-Walker2d": [("new", "eigsuff_walker_sac_in_model", is_sac("learned_model"))],
    }),
    ("MBPO, learned model", "#f2a600", (0, (4, 2)), {
        "Pendulum-v1": [("new", "eigsuff_pendulum_fixed", is_label("mbpo_R_scratch"))],
        "D4RL-Walker2d": [("old", "eigsuff_d4rl_mbpo_nd", is_label("mbpo_R_scratch"))],
    }),
    ("MBPO, true dynamics", "#ee7fac", (0, (4, 2)), {
        "Pendulum-v1": [("new", "eigsuff_pendulum_fixed", is_label("mbpo_R_oracle"))],
        # Walker2d omitted: its true_step oracle dropped MuJoCo's contact warm
        # start (see ModelEnvironment.true_sim); MBPO branches from buffer obs.
    }),
    ("MBPO, coverage data", "#008a17", (0, (4, 2)), {
        "Pendulum-v1": [("new", "eigsuff_pendulum_fixed", is_label("mbpo_R_cov"))],
        "D4RL-Walker2d": [("old", "eigsuff_d4rl_mbpo_nd", is_label("mbpo_R_cov"))],
    }),
]
xmax = {"Pendulum-v1": 40_000, "D4RL-Walker2d": 100_000}
PANELS = [("Pendulum-v1", "Pendulum (40k steps, 30 seeds)"), ("D4RL-Walker2d", "Walker2d (100k steps, 5 seeds)")]


def seed_curves(runs, exp, env, match, complete=False):
    out = []
    for task in sorted(glob.glob(os.path.join(runs, exp, "task_*"))):
        if complete and not os.path.exists(os.path.join(task, "COMPLETE")):
            continue
        try:
            with open(os.path.join(task, "config.json")) as f:
                cfg = json.load(f)
        except FileNotFoundError:
            continue
        if cfg.get("env") != env or not match(cfg):
            continue
        for d in grid.seed_dirs((task,)):
            s = grid.seed_series(d, TAG)
            if s:
                out.append(s)
    return out


def band(curves):
    steps = sorted(set().union(*curves))
    xs, mean, se, n = [], [], [], []
    for t in steps:
        v = np.array([c[t] for c in curves if t in c])
        if len(v) < max(2, len(curves) // 2):  # too few seeds have reached t
            continue
        xs.append(t)
        mean.append(v.mean())
        se.append(v.std(ddof=1) / np.sqrt(len(v)))
        n.append(len(v))
    return np.array(xs), np.array(mean), np.array(se), n


def main(args):
    dirs = {"new": args.runs, "old": args.old_runs}
    needed = {(k, e) for *_, per_env in SERIES for srcs in per_env.values() for k, e, _ in srcs}
    for k, e in needed:
        grid.refresh_caches(dirs[k], args.workers, [e])
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 4.2))
    for ax, (env, title) in zip(axes, PANELS):
        for label, color, ls, per_env in SERIES:
            flat = "0 real steps" in label  # a final value: finished runs only
            curves = [
                c
                for k, e, m in per_env.get(env, [])
                for c in seed_curves(dirs[k], e, env, m, complete=flat)
            ]
            if not curves:
                print(f"{env:15s} {label}: no {'finished ' if flat else ''}runs yet")
                continue
            x, m, se, n = band(curves)
            partial = len(set(n)) > 1 or n[-1] < len(curves)
            if flat:  # all its experience is in the model
                finals = np.array([
                    np.mean([c[t] for t in sorted(c)[-max(1, len(c) // 10):]]) for c in curves
                ])
                m = np.full(2, finals.mean())
                se = np.full(2, finals.std(ddof=1) / np.sqrt(len(finals)) if len(finals) > 1 else 0.0)
                x = np.array([0, xmax[env]])
            ax.plot(x / 1e3, m, color=color, ls=ls, lw=2, label=label)
            ax.fill_between(x / 1e3, m - se, m + se, color=color, alpha=0.15, lw=0)
            print(f"{env:15s} {label:22s} last {x[-1]:>6d}: {m[-1]:8.1f} ± {se[-1]:.1f}  n={n[-1]}/{len(curves)}{' running' if partial else ''}")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Real-env steps (×10³)")
        ax.set_xlim(0, xmax[env] / 1e3)
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Return in the real env")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = os.path.join(args.runs, "eigsuff_plots", f"{args.name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--old-runs", default=OLD)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="model_vs_planner")
    main(ap.parse_args())
