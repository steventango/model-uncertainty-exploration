"""Model-or-planner matrix (eigsuff_matrix_{pendulum,walker}): real-env return
against real-env steps. Top row SAC (offline_to_online.py), bottom row MBPO;
one hue per data/dynamics source in both rows. "1 iteration" arms take no real
steps and are drawn flat from x = 0: SAC on the coverage data and MBPO's
jumpstart at their step-0 eval, SAC in the frozen coverage model at the mean of
its last 10% of evals. Bands: ±1 standard error over seeds.

    python scripts/plot_matrix.py [--runs runs] [--name matrix]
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
EXPS = {"Pendulum-v1": "eigsuff_matrix_pendulum", "D4RL-Walker2d": "eigsuff_matrix_walker"}
COLS = [("Pendulum-v1", "Pendulum"), ("D4RL-Walker2d", "Walker2d")]
# validated default categorical slots, one per data/dynamics source
REAL, TRUE, LEARNED, EIG, DATA1, MODEL1 = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
)


def sac(c, te="real", beta=0.0, dual=False):
    return (
        c.get("algo") == "sac"
        and (c.get("train_env") or "real") == te
        and float(c.get("beta") or 0.0) == beta
        and bool(c.get("dual")) == dual
        and not c.get("dataset")
        and c.get("online_steps") == 20_000
    )


# (label, color, line style, match(config), how: "curve" | "step0" | "final")
ROWS = [
    ("SAC", [
        ("model-free, real env", REAL, "-", lambda c: sac(c), "curve"),
        ("true dynamics (Dyna)", TRUE, "-", lambda c: sac(c, "true_online"), "curve"),
        ("learned model, R", LEARNED, "-", lambda c: sac(c, "learned_online"), "curve"),
        ("learned model, R+EIG", EIG, "-", lambda c: sac(c, "learned_online", 1.0), "curve"),
        ("learned model, R, 2 learners", LEARNED, (0, (4, 2)),
         lambda c: sac(c, "learned_online", 0.0, True), "curve"),
        ("learned model, R+EIG, 2 learners", EIG, (0, (4, 2)),
         lambda c: sac(c, "learned_online", 1.0, True), "curve"),
        ("1 it: coverage data", DATA1, ":",
         lambda c: c.get("algo") == "sac" and bool(c.get("dataset")), "step0"),
        ("1 it: model of coverage data", MODEL1, ":",
         lambda c: c.get("algo") == "sac" and c.get("train_env") == "learned_model", "final"),
    ]),
    ("MBPO", [
        ("SAC model-free (reference)", REAL, "-", lambda c: sac(c), "curve"),
        ("true dynamics", TRUE, "-", lambda c: c.get("label") == "mbpo_R_true", "curve"),
        ("learned model, R", LEARNED, "-", lambda c: c.get("label") == "mbpo_R_scratch", "curve"),
        ("learned model, R+EIG", EIG, "-", lambda c: c.get("label") == "mbpo_REIG_scratch", "curve"),
        ("1 it: coverage data", DATA1, ":", lambda c: c.get("label") == "mbpo_R_1itdata", "step0"),
        ("1 it: model of coverage data", MODEL1, ":",
         lambda c: c.get("label") == "mbpo_R_1itmodel", "step0"),
    ]),
]


def curves(runs, exp, match):
    out = []
    for task in sorted(glob.glob(os.path.join(runs, exp, "task_*"))):
        try:
            with open(os.path.join(task, "config.json")) as f:
                cfg = json.load(f)
        except FileNotFoundError:
            continue
        if not match(cfg) or not os.path.exists(os.path.join(task, "COMPLETE")):
            continue
        for d in grid.seed_dirs((task,)):
            s = grid.seed_series(d, TAG)
            if s:
                out.append(s)
    return out


def summary(cs, how):
    """(x, mean, se) of a curve, or of a flat line over [0, 20k]."""
    if how == "curve":
        steps = sorted(set().union(*cs))
        v = [np.array([c[t] for c in cs if t in c]) for t in steps]
        m = np.array([x.mean() for x in v])
        se = np.array([x.std(ddof=1) / np.sqrt(len(x)) for x in v])
        return np.array(steps), m, se
    if how == "step0":
        f = np.array([c[0] for c in cs if 0 in c])
    else:
        f = np.array([np.mean([c[t] for t in sorted(c)[-max(1, len(c) // 10):]]) for c in cs])
    return np.array([0, 20_000]), np.full(2, f.mean()), np.full(2, f.std(ddof=1) / np.sqrt(len(f)))


def main(args):
    for exp in EXPS.values():
        grid.refresh_caches(args.runs, args.workers, [exp])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), sharex=True)
    for r, (row_name, series) in enumerate(ROWS):
        for c, (env, title) in enumerate(COLS):
            ax = axes[r, c]
            for label, color, ls, match, how in series:
                cs = curves(args.runs, EXPS[env], match)
                if not cs:
                    print(f"{row_name:4s} {env:14s} {label:34s} -- no finished runs")
                    continue
                x, m, se = summary(cs, how)
                ax.plot(x / 1e3, m, color=color, ls=ls, lw=2, label=label)
                ax.fill_between(x / 1e3, m - se, m + se, color=color, alpha=0.13, lw=0)
                print(f"{row_name:4s} {env:14s} {label:34s} final {m[-1]:8.1f} ± {se[-1]:5.1f}  n={len(cs)}")
            ax.set_title(f"{row_name}: {title}", fontsize=11)
            ax.set_xlim(0, 20)
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 1:
                ax.set_xlabel("Real-env steps (×10³)")
            if c == 0:
                ax.set_ylabel("Return in the real env")
        h, lab = axes[r, 0].get_legend_handles_labels()
        axes[r, 1].legend(h, lab, loc="center left", bbox_to_anchor=(1.02, 0.5),
                          frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(args.runs, "eigsuff_plots", f"{args.name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="matrix")
    main(ap.parse_args())
