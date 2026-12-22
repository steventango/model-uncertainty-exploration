"""MPC planners on Walker2d 100k (R): does a better world model fix them, and does horizon matter?

Left: PETS (CEM, H30, 20 particles, + terminal Q) and TD-MPC2 explicit on the old
ENN (eigsuff_pets_walker, eigsuff_tdmpc2_walker), the epinet v2 recipe and MBPO's
probabilistic ensemble (eigsuff_planner_models_walker); references SAC on the real
env and faithful MBPO (eigsuff_mbpo_faithful_walker). Runs still in progress are
drawn up to where they are and marked "running" in the legend.
Right: PETS return (last 10% of training) against planning horizon, with and
without the terminal Q (eigsuff_pets_horizon_walker, H30 from eigsuff_pets_walker).
Bands and bars: ±1 standard error over seeds.

    python scripts/plot_planners_walker.py [--runs runs]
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
from plot_matrix import TAG, summary

OLD, V2, PE = "#8a8a8a", "#00b894", "#257de0"
REF_SAC, REF_MBPO = "#5b3fd1", "#f47230"
EXPS = [
    "eigsuff_planner_models_walker",
    "eigsuff_pets_walker",
    "eigsuff_pets_horizon_walker",
    "eigsuff_tdmpc2_walker",
    "eigsuff_mbpo_faithful_walker",
]


def curves(runs, exp, label):
    """Seed curves of every task labelled ``label`` (or whose config ``label(cfg)`` accepts),
    and whether all are COMPLETE."""
    match = label if callable(label) else (lambda c: c.get("label") == label)
    out, done = [], True
    for task in sorted(glob.glob(os.path.join(runs, exp, "task_*"))):
        try:
            with open(os.path.join(task, "config.json")) as f:
                if not match(json.load(f)):
                    continue
        except FileNotFoundError:
            continue
        done &= os.path.exists(os.path.join(task, "COMPLETE"))
        out += [s for d in grid.seed_dirs((task,)) if (s := grid.seed_series(d, TAG))]
    return out, done


def last10(cs):
    f = np.array([np.mean([c[t] for t in sorted(c) if t >= 90_000]) for c in cs])
    return f.mean(), f.std(ddof=1) / np.sqrt(len(f))


def main(args):
    grid.refresh_caches(args.runs, args.workers, [e for e in EXPS if os.path.isdir(os.path.join(args.runs, e))])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})

    series = [
        ("PETS+Q, old ENN", OLD, "-", "eigsuff_pets_walker", "pets_q_R"),
        ("PETS+Q, epinet v2", V2, "-", "eigsuff_planner_models_walker", "pets_q_ennv2_R"),
        ("PETS+Q, PE", PE, "-", "eigsuff_planner_models_walker", "pets_q_pe_R"),
        ("TD-MPC2, old ENN", OLD, (0, (4, 2)), "eigsuff_tdmpc2_walker", "tdmpc2_explicit_R_scratch"),
        ("TD-MPC2, epinet v2", V2, (0, (4, 2)), "eigsuff_planner_models_walker", "tdmpc2_ennv2_R"),
        ("TD-MPC2, PE", PE, (0, (4, 2)), "eigsuff_planner_models_walker", "tdmpc2_pe_R"),
        ("SAC, real env", REF_SAC, ":", "eigsuff_mbpo_faithful_walker",
         lambda c: c.get("algo") == "sac" and c.get("train_env") == "real"),
        ("MBPO faithful, old ENN", REF_MBPO, ":", "eigsuff_mbpo_faithful_walker", "mbpoF_R_k1"),
    ]
    for name, color, ls, exp, label in series:
        cs, done = curves(args.runs, exp, label)
        if not cs:
            print(f"{name:26s} -- no runs")
            continue
        x, m, se = summary(cs, "curve")
        tag = "" if done else f", running ({x[-1] / 1e3:.0f}k)"
        ax.plot(x / 1e3, m, color=color, ls=ls, lw=2, label=f"{name}{tag}")
        ax.fill_between(x / 1e3, m - se, m + se, color=color, alpha=0.12, lw=0)
        print(f"{name:26s} at {x[-1]:6d}: {m[-1]:7.1f} ± {se[-1]:5.1f}  n={len(cs)}{'' if done else '  (running)'}")
    ax.set(xlim=(0, 100), xlabel="Real-env steps (×10³)", ylabel="Return in the real env",
           title="Walker2d: planners on the old vs fixed world models")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    hs = [5, 10, 15, 30]
    for q, color, off in ((False, OLD, -0.6), (True, "#f2a600", 0.6)):
        pts = []
        for h in hs:
            exp, lab = (("eigsuff_pets_walker", f"pets{'_q' if q else ''}_R") if h == 30 else
                        ("eigsuff_pets_horizon_walker", f"pets{'_q' if q else ''}_h{h}_R"))
            cs, _ = curves(args.runs, exp, lab)
            pts.append(last10(cs))
            print(f"PETS H{h:2d} {'+Q' if q else 'no Q'}: {pts[-1][0]:.0f} ± {pts[-1][1]:.0f}  n={len(cs)}")
        m, se = np.array(pts).T
        bx.errorbar(np.array(hs) + off, m, se, color=color, marker="o", lw=2, capsize=3,
                    label="with terminal Q" if q else "no value function")
    bx.set(xticks=hs, xlabel="Planning horizon H", ylabel="Return, last 10% of training",
           title="PETS on the old ENN: horizon barely matters", ylim=(0, None))
    bx.legend(frameon=False, fontsize=8, loc="lower right")

    for a in (ax, bx):
        a.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(args.runs, "eigsuff_plots", "planners_walker.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--workers", type=int, default=8)
    main(ap.parse_args())
