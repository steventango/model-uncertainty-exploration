"""One figure for the EIG-sufficiency grid: metrics down, env/dataset across.

Reads the scalar caches plot_eigsuff.py writes beside each event file (run that
first). A seed restarted after a node failure has two event files; the later
file's values win at each step. Bands are bootstrap 95% CIs over seeds.
"""

import argparse
import glob
import json
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from plot_eigsuff import EXPERIMENTS, normalize

COLUMNS = [
    ("D4RL-HalfCheetah", "scratch", "HalfCheetah Scratch"),
    ("D4RL-HalfCheetah", "mr", "HalfCheetah Medium-Replay"),
    ("D4RL-Walker2d", "scratch", "Walker2d Scratch"),
    ("D4RL-Walker2d", "mr", "Walker2d Medium-Replay"),
    ("Pendulum-v1", "scratch", "Pendulum"),
    ("MountainCarContinuous-v0", "scratch", "MountainCar"),
]
# (tag, y label, normalize D4RL returns, log scale)
ROWS = [
    ("eval/mean_return", "Normalized\nScore", True, False),
    ("model_return/eval", "Normalized\nScore\nin model", True, False),
    ("model_eval/online/mse", "Model MSE\n(online data)", False, True),
    ("model_eval/coverage/mse", "Model MSE\n(coverage set)", False, True),
]
DASH = (0, (3, 1.5))
DOT = (0, (1, 1.2))
# (solver, arm) -> label, color, line style. Hues follow fig5_extended.
SERIES = [
    (("o2o", "inac"), "InAC", "#0050e6", DASH),
    (("o2o", "sac_from_inac"), "InAC+SAC", "#f57600", DASH),
    (("o2o", "sac"), "SAC", "#009e73", DASH),
    (("mbpo", "R"), "MBPO (R)", "#8c564b", "-"),
    (("mbpo", "EIG"), "MBPO (EIG)", "#17becf", "-"),
    (("mbpo", "REIG"), "MBPO (R+EIG)", "#d81b60", "-"),
    (("mbpo", "cov"), "MBPO (R), coverage data", "#999999", "-"),
    (("ppo", "R"), "PPO (R)", "#8c564b", DOT),
    (("ppo", "EIG"), "PPO (EIG)", "#17becf", DOT),
    (("ppo", "REIG"), "PPO (R+EIG)", "#d81b60", DOT),
    (("ppo", "cov"), "PPO (R), coverage data", "#999999", DOT),
]
N_D4RL = sum(env.startswith("D4RL-") for env, _, _ in COLUMNS)
rng = np.random.default_rng(0)


def identity(task):
    with open(os.path.join(task, "config.json")) as f:
        cfg = json.load(f)
    if "algo" in cfg:
        return cfg["env"], "mr" if cfg.get("dataset") else "scratch", "o2o", cfg["algo"]
    solver, reward, data = cfg["label"].split("_")
    if data == "cov":
        return cfg["env"], "scratch", solver, "cov"
    return cfg["env"], data, solver, reward


def seed_series(seed_dir, tag):
    """{step: value} for one seed; later event files override earlier ones."""
    out = {}
    for f in sorted(
        glob.glob(os.path.join(seed_dir, "events.*.scalars.pkl")),
        key=lambda p: int(os.path.basename(p).split(".")[3]),
    ):
        with open(f, "rb") as fh:
            out.update(dict(pickle.load(fh).get(tag, [])))
    return out


def band(task, tag, norm):
    seeds = [
        seed_series(d, tag) for d in sorted(glob.glob(os.path.join(task, "seed_*")))
    ]
    seeds = [s for s in seeds if s]
    if not seeds:
        return None
    steps = sorted(set.intersection(*(set(s) for s in seeds)))
    if not steps:
        return None
    Y = np.array([[s[k] for k in steps] for s in seeds])
    if norm:
        Y = normalize(identity(task)[0], Y)
    idx = rng.integers(0, len(Y), (2000, len(Y)))
    boot = Y[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return np.array(steps) / 1e3, Y.mean(0), lo, hi


def main(args):
    tasks = {}
    for exp in EXPERIMENTS:
        for t in sorted(glob.glob(os.path.join(args.runs, exp, "task_*"))):
            if os.path.exists(os.path.join(t, "config.json")):
                env, data, solver, arm = identity(t)
                tasks[(env, data, solver, arm)] = t
    fig, axes = plt.subplots(
        len(ROWS),
        len(COLUMNS),
        figsize=(3.1 * len(COLUMNS), 2.6 * len(ROWS) + 1.0),
        squeeze=False,
    )
    # Share y along each row: D4RL columns together (normalized score), classic
    # columns each on their own scale for returns, everything together for MSE.
    for r, (_, _, norm, _) in enumerate(ROWS):
        for c in range(1, len(COLUMNS)):
            if not norm or c < N_D4RL:
                axes[r, c].sharey(axes[r, 0])
    for c, (env, data, title) in enumerate(COLUMNS):
        xmax = 0
        for r, (tag, ylab, norm, log) in enumerate(ROWS):
            ax = axes[r, c]
            for (solver, arm), lab, col, ls in SERIES:
                t = tasks.get((env, data, solver, arm))
                b = t and band(t, tag, norm and env.startswith("D4RL-"))
                if not b:
                    continue
                x, m, lo, hi = b
                xmax = max(xmax, x[-1])
                ax.fill_between(x, lo, hi, color=col, alpha=0.25, lw=0)
                ax.plot(
                    x,
                    m,
                    color=col,
                    lw=2.0 if solver == "mbpo" else 1.5,
                    ls=ls,
                    marker="o" if len(x) < 8 else None,
                    ms=4,
                    label=lab,
                )
            if log:
                ax.set_yscale("log")
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=11)
            if c not in (0, N_D4RL) and (c < N_D4RL or not norm):
                ax.tick_params(axis="y", labelleft=False)
            if r == 0:
                ax.set_title(title, fontsize=13)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=12, rotation=0, ha="right", va="center")
            if c == N_D4RL:  # classic control: raw returns on their own scale
                ax.set_ylabel(
                    ylab.replace("Normalized\nScore", "Return") if norm else ylab,
                    fontsize=12,
                    rotation=0,
                    ha="right",
                    va="center",
                )
            if r < len(ROWS) - 1:
                ax.tick_params(axis="x", labelbottom=False)
        for r in range(len(ROWS)):
            axes[r, c].set_xlim(0, xmax)
    h, labels = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in labels:
                h.append(hh)
                labels.append(ll)
    order = [s[1] for s in SERIES]
    pairs = sorted(zip(h, labels), key=lambda p: order.index(p[1]))
    fig.legend(
        *zip(*pairs),
        loc="upper center",
        ncol=6,
        frameon=False,
        fontsize=11,
        handlelength=2.2,
    )
    fig.supxlabel("Step (×10$^3$)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / fig.get_figheight()))
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, "grid")
    fig.savefig(stem + ".png", dpi=130)
    fig.savefig(stem + ".pdf")
    print(os.path.abspath(stem + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/eigsuff_plots")
    main(p.parse_args())
