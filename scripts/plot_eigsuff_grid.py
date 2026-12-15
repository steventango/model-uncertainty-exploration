"""One figure for the EIG-sufficiency grid: metrics down, env/dataset across.

Reads the scalar caches beside each event file (plot_eigsuff.load_events), building
the missing or stale ones first. A seed restarted after a node failure has two event files; the later
file's values win at each step. Bands are bootstrap 95% CIs over seeds.
"""

import argparse
import functools
import glob
import json
import multiprocessing
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from plot_eigsuff import EXPERIMENTS, load_events, normalize

COLUMNS = [
    ("D4RL-HalfCheetah", "scratch", "HalfCheetah Scratch"),
    ("D4RL-HalfCheetah", "mr", "HalfCheetah Medium-Replay"),
    ("D4RL-Walker2d", "scratch", "Walker2d Scratch"),
    ("D4RL-Walker2d", "mr", "Walker2d Medium-Replay"),
    ("Pendulum-v1", "scratch", "Pendulum\n(return)"),
    ("MountainCarContinuous-v0", "scratch", "MountainCarContinuous\n(return)"),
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


def refresh_caches(runs, workers):
    """Write the scalar cache of every event file that has none or an older one."""
    stale = [
        ev
        for exp in EXPERIMENTS
        for ev in glob.glob(os.path.join(runs, exp, "task_*", "seed_*", "events.*"))
        if not ev.endswith(".pkl")
        and (
            not os.path.exists(ev + ".scalars.pkl")
            or os.path.getmtime(ev + ".scalars.pkl") < os.path.getmtime(ev)
        )
    ]
    if stale:
        print(f"caching {len(stale)} event files")
        with multiprocessing.Pool(workers) as pool:
            pool.map(load_events, stale, chunksize=1)


@functools.cache
def seed_scalars(seed_dir):
    """{tag: {step: value}} of the grid's rows for one seed, each cache read once;
    later event files override earlier ones."""
    out = {tag: {} for tag, *_ in ROWS}
    for f in sorted(
        glob.glob(os.path.join(seed_dir, "events.*.scalars.pkl")),
        key=lambda p: int(os.path.basename(p).split(".")[3]),
    ):
        with open(f, "rb") as fh:
            scalars = pickle.load(fh)
        for tag, series in out.items():
            series.update(scalars.get(tag, []))
    return out


def seed_series(seed_dir, tag):
    return seed_scalars(seed_dir)[tag]


@functools.cache
def reach(task, tag="eval/mean_return"):
    """Last step that every seed of the task has logged (where its band ends)."""
    seeds = [set(seed_series(d, tag)) for d in glob.glob(os.path.join(task, "seed_*"))]
    common = set.intersection(*seeds) if seeds and all(seeds) else set()
    return max(common, default=-1)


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
    refresh_caches(args.runs, args.workers)
    tasks = {}
    for exp in EXPERIMENTS:
        for t in sorted(glob.glob(os.path.join(args.runs, exp, "task_*"))):
            if os.path.exists(os.path.join(t, "config.json")):
                key = identity(t)
                # a rerun replaces the original once its curve reaches further
                if key not in tasks or reach(t) > reach(tasks[key]):
                    tasks[key] = t
    fig, axes = plt.subplots(
        len(ROWS),
        len(COLUMNS),
        figsize=(3.1 * len(COLUMNS), 2.6 * len(ROWS) + 1.0),
        squeeze=False,
    )
    # Share y only within one metric (row) and one env (its dataset columns).
    first = {}
    for c, (env, _, _) in enumerate(COLUMNS):
        first.setdefault(env, c)
        for r in range(len(ROWS)):
            if first[env] != c:
                axes[r, c].sharey(axes[r, first[env]])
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
                ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
                ax.plot(
                    x,
                    m,
                    color=col,
                    alpha=0.6,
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
            if first[env] != c:
                ax.tick_params(axis="y", labelleft=False)
            if r == 0:
                ax.set_title(title, fontsize=13)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=12, rotation=0, ha="right", va="center")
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
    H = fig.get_figheight()
    fig.subplots_adjust(
        left=0.105,
        right=0.995,
        bottom=0.6 / H,
        top=1 - 1.25 / H,
        wspace=0.3,
        hspace=0.12,
    )
    fig.supxlabel("Step (×10$^3$)", fontsize=13, y=0.05 / H)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, "grid")
    fig.savefig(stem + ".png", dpi=130)
    fig.savefig(stem + ".pdf")
    print(os.path.abspath(stem + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/eigsuff_plots")
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args())
