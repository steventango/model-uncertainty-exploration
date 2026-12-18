"""Model-vs-planner matrix (eigsuff_matrix_*): real-env return against REAL-ENV
steps. Rows: planner (standalone SAC, MBPO); columns: env. Colour = where the
planner's experience comes from; in the SAC row a dashed line is the same arm with
MBPO's two learners (--dual). 1-iteration arms take no real steps and are drawn
flat from x = 0 at their final eval. Bands: ±1 standard error over seeds; seeds
still running count up to the steps they have reached (marked "running").

    python scripts/plot_matrix.py [--runs runs]
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_eigsuff_grid as grid  # isort: skip
from slurm.experiments import EXPERIMENTS

TAG = "eval/mean_return"
ENVS = {
    "Pendulum-v1": ("Pendulum", ["eigsuff_matrix_pendulum", "eigsuff_matrix_eigonly_pendulum"]),
    "D4RL-Walker2d": ("Walker2d", ["eigsuff_matrix_walker", "eigsuff_matrix_eigonly_walker"]),
}
# condition -> (legend label, colour): validated default categorical slots 1-7
COND = {
    "real": ("Model-free (real env)", "#257de0"),
    "true": ("True dynamics", "#f47230"),
    "R": ("Learned model, R", "#00b894"),
    "REIG": ("Learned model, R+EIG", "#f2a600"),
    "EIG": ("Learned model, EIG only", "#ee7fac"),
    "1itdata": ("1 iteration: coverage data", "#008a17"),
    "1itmodel": ("1 iteration: coverage-trained model", "#6a4ce2"),
}
# label -> (row, condition, dual, flat)
ARMS = {
    "sac_real": ("SAC", "real", False, False),
    "sac_trueonline": ("SAC", "true", False, False),
    "sac_learnedonline": ("SAC", "R", False, False),
    "sac_learnedonlineEIG": ("SAC", "REIG", False, False),
    "sac_learnedonlineDual": ("SAC", "R", True, False),
    "sac_learnedonlineEIGDual": ("SAC", "REIG", True, False),
    "sac_learnedonlineEIGonlyDual": ("SAC", "EIG", True, False),
    "sac_1itdata": ("SAC", "1itdata", False, True),
    "sac_1itmodel": ("SAC", "1itmodel", False, True),
    "mbpo_R_true": ("MBPO", "true", False, False),
    "mbpo_R_scratch": ("MBPO", "R", False, False),
    "mbpo_REIG_scratch": ("MBPO", "REIG", False, False),
    "mbpo_EIG_scratch": ("MBPO", "EIG", False, False),
    "mbpo_R_1itdata": ("MBPO", "1itdata", False, True),
    "mbpo_R_1itmodel": ("MBPO", "1itmodel", False, True),
}
ROWS = ["SAC", "MBPO"]
XMAX = 20_000


def arm_curves(runs, exp_name):
    """{label: (curves, all tasks COMPLETE)} for one experiment."""
    exp = EXPERIMENTS[exp_name]
    out = {}
    for task in sorted(glob.glob(os.path.join(runs, exp_name, "task_*"))):
        tid = int(os.path.basename(task).split("_")[1])
        if tid >= exp.num_tasks:
            continue
        label = exp.config(tid).label
        curves, done = out.setdefault(label, ([], [True]))
        done[0] &= os.path.exists(os.path.join(task, "COMPLETE"))
        for d in grid.seed_dirs((task,)):
            s = grid.seed_series(d, TAG)
            if s:
                curves.append(s)
    return {k: (c, d[0]) for k, (c, d) in out.items()}


def band(curves):
    steps = sorted(set().union(*curves))
    xs, mean, se, n = [], [], [], []
    for t in steps:
        v = np.array([c[t] for c in curves if t in c])
        if len(v) < max(2, len(curves) // 2):
            continue
        xs.append(t)
        mean.append(v.mean())
        se.append(v.std(ddof=1) / np.sqrt(len(v)))
        n.append(len(v))
    return np.array(xs), np.array(mean), np.array(se), n


def main(args):
    for _, exps in ENVS.values():
        grid.refresh_caches(args.runs, args.workers, exps)
    fig, axes = plt.subplots(2, len(ENVS), figsize=(12, 8.2), squeeze=False)
    for c, (env, (title, exps)) in enumerate(ENVS.items()):
        arms = {}
        for e in exps:
            arms.update(arm_curves(args.runs, e))
        for label, (row, cond, dual, flat) in ARMS.items():
            ax = axes[ROWS.index(row), c]
            color = COND[cond][1]
            curves, done = arms.get(label, ([], False))
            if not curves:
                print(f"{title:9s} {label:30s} no data yet")
                continue
            if flat and not done:  # its final value is not in yet
                print(f"{title:9s} {label:30s} running (1 iteration)")
                continue
            if flat:  # 0 real steps: the final eval of each seed
                finals = np.array([c_[max(c_)] for c_ in curves])
                x = np.array([0, XMAX])
                m = np.full(2, finals.mean())
                se = np.full(2, finals.std(ddof=1) / np.sqrt(len(finals)))
                n, partial = [len(finals)], not done
                ls = ":"
            else:
                x, m, se, n = band(curves)
                partial = not done
                ls = "--" if dual else "-"
            ax.plot(x / 1e3, m, color=color, ls=ls, lw=2)
            ax.fill_between(x / 1e3, m - se, m + se, color=color, alpha=0.12, lw=0)
            tail = [c_[max(c_)] for c_ in curves]
            print(
                f"{title:9s} {label:30s} at {int(x[-1]):>6d}: {m[-1]:8.1f} ± {se[-1]:6.1f}"
                f"  n={n[-1]}{'  (running)' if partial else ''}"
                + (f"  [last eval of each seed {np.mean(tail):.0f}]" if not flat else "")
            )
        # model-free reference in the MBPO row too
        curves, _ = arms.get("sac_real", ([], False))
        if curves:
            x, m, se, _ = band(curves)
            axes[1, c].plot(x / 1e3, m, color=COND["real"][1], lw=2)
            axes[1, c].fill_between(x / 1e3, m - se, m + se, color=COND["real"][1], alpha=0.12, lw=0)
        for r, row in enumerate(ROWS):
            ax = axes[r, c]
            ax.set_title(f"{title}: {row}", fontsize=11)
            ax.set_xlim(0, XMAX / 1e3)
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 1:
                ax.set_xlabel("Real-env steps (×10³)")
            if c == 0:
                ax.set_ylabel("Return in the real env")
    handles = [Line2D([], [], color=col, lw=2.5, label=lab) for lab, col in COND.values()]
    handles += [
        Line2D([], [], color="#555", lw=2, ls="--", label="SAC with MBPO's two learners"),
        Line2D([], [], color="#555", lw=2, ls=":", label="1 iteration (0 real steps)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    out = os.path.join(args.runs, "eigsuff_plots", f"{args.name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="matrix")
    main(ap.parse_args())
