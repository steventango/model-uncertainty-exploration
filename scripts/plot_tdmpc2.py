"""TD-MPC2 vs SAC / MBPO: real-env return against real-env steps.

Rows: TD-MPC2 planning in our world model (explicit), in its own latent model
(latent). Columns: Pendulum (eigsuff_tdmpc2_pendulum, 20k), Walker2d
(eigsuff_tdmpc2_walker, 100k). Each panel: the acting learner's reward R /
R+EIG / EIG (the evaluated learner always plans on R), and references from the
model-vs-planner matrix (20k: SAC on real data, MBPO on its learned model, R)
and, on Walker, eigsuff_mbpo_faithful_walker (100k: SAC, faithful MBPO R k=1)
when synced. Bands: ±1 standard error over seeds.

    python scripts/plot_tdmpc2.py [--runs runs] [--name tdmpc2]
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import plot_eigsuff_grid as grid
from plot_matrix import curves, sac, summary

# plot_matrix's validated categorical slots
R, REIG, EIG = "#00b894", "#f2a600", "#ee7fac"
REF_SAC, REF_MBPO = "#257de0", "#f47230"

COLS = [
    ("Pendulum-v1", "Pendulum", "eigsuff_tdmpc2_pendulum", "eigsuff_matrix_pendulum", 20_000),
    ("D4RL-Walker2d", "Walker2d", "eigsuff_tdmpc2_walker", "eigsuff_matrix_walker", 100_000),
]
FAITH = "eigsuff_mbpo_faithful_walker"


def label_is(name):
    return lambda c: c.get("label") == name


def main(args):
    exps = [e for _, _, t, m, _ in COLS for e in (t, m)] + [FAITH]
    exps = [e for e in exps if os.path.isdir(os.path.join(args.runs, e))]
    grid.refresh_caches(args.runs, args.workers, exps)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    for r, variant in enumerate(("explicit", "latent")):
        for c, (env, title, exp, matrix, steps) in enumerate(COLS):
            ax = axes[r, c]
            series = [
                (f"TD-MPC2 {variant}, R", R, "-", exp, label_is(f"tdmpc2_{variant}_R_scratch")),
                (f"TD-MPC2 {variant}, R+EIG", REIG, "-", exp, label_is(f"tdmpc2_{variant}_REIG_scratch")),
                (f"TD-MPC2 {variant}, EIG", EIG, "-", exp, label_is(f"tdmpc2_{variant}_EIG_scratch")),
                ("SAC, real env (20k)", REF_SAC, (0, (4, 2)), matrix, lambda cfg: sac(cfg)),
                ("MBPO, learned model, R (20k)", REF_MBPO, (0, (4, 2)), matrix,
                 label_is("mbpo_R_scratch")),
            ]
            if env == "D4RL-Walker2d":
                series += [
                    ("SAC, real env (100k)", REF_SAC, ":", FAITH, label_is("sac_real_100k")),
                    ("MBPO faithful, R, k=1 (100k)", REF_MBPO, ":", FAITH, label_is("mbpoF_R_k1")),
                ]
            for label, color, ls, e, match in series:
                cs = curves(args.runs, e, match)
                if not cs:
                    print(f"{variant:8s} {title:9s} {label:32s} -- no finished runs")
                    continue
                x, m, se = summary(cs, "curve")
                ax.plot(x / 1e3, m, color=color, ls=ls, lw=2, label=label)
                ax.fill_between(x / 1e3, m - se, m + se, color=color, alpha=0.13, lw=0)
                print(f"{variant:8s} {title:9s} {label:32s} final {m[-1]:8.1f} ± {se[-1]:5.1f}  n={len(cs)}")
            ax.set_title(f"TD-MPC2 {variant}: {title}", fontsize=11)
            ax.set_xlim(0, steps / 1e3)
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 1:
                ax.set_xlabel("Real-env steps (×10³)")
            if c == 0:
                ax.set_ylabel("Return in the real env")
        for c in range(2):
            h, lab = axes[r, c].get_legend_handles_labels()
            axes[r, c].legend(h, lab, frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    out = os.path.join(args.runs, "eigsuff_plots", f"{args.name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="tdmpc2")
    main(ap.parse_args())
