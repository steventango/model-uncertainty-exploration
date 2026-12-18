"""One figure for the EIG-sufficiency grid: metrics down, env/dataset across.

Reads the scalar caches beside each event file (plot_eigsuff.load_events), building
the missing or stale ones first. An arm's tasks in one experiment (seed shards) are
pooled into one run; a later experiment's run of the same arm replaces it once its
curve reaches further. A seed restarted after a node failure has two event files; the later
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
from plot_eigsuff import EXPERIMENTS, cache_fresh, load_events, normalize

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


def refresh_caches(runs, workers, experiments):
    """Write the scalar cache of every event file that has none or an older one."""
    stale = [
        ev
        for exp in experiments
        for ev in glob.glob(os.path.join(runs, exp, "task_*", "seed_*", "events.*"))
        if not ev.endswith(".pkl") and not cache_fresh(ev)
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


def seed_dirs(run):
    """Every seed of a run: the seed_* dirs of all its tasks (seed shards)."""
    return sorted(d for task in run for d in glob.glob(os.path.join(task, "seed_*")))


@functools.cache
def reach(run, tag="eval/mean_return"):
    """Last step that every seed of the run has logged (where its band ends)."""
    seeds = [set(seed_series(d, tag)) for d in seed_dirs(run)]
    common = set.intersection(*seeds) if seeds and all(seeds) else set()
    return max(common, default=-1)


def band(run, tag, norm):
    seeds = [seed_series(d, tag) for d in seed_dirs(run)]
    seeds = [s for s in seeds if s]
    if not seeds:
        return None
    steps = sorted(set.intersection(*(set(s) for s in seeds)))
    if not steps:
        return None
    Y = np.array([[s[k] for k in steps] for s in seeds])
    if norm:
        Y = normalize(identity(run[0])[0], Y)
    idx = rng.integers(0, len(Y), (2000, len(Y)))
    boot = Y[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return np.array(steps) / 1e3, Y.mean(0), lo, hi


def main(args):
    experiments = args.experiments or EXPERIMENTS
    columns = [c for c in COLUMNS if not args.envs or c[0] in args.envs]
    refresh_caches(args.runs, args.workers, experiments)
    tasks = {}
    for exp in experiments:
        runs = {}  # this experiment's tasks per arm: its seed shards
        for t in sorted(glob.glob(os.path.join(args.runs, exp, "task_*"))):
            if os.path.exists(os.path.join(t, "config.json")):
                runs.setdefault(identity(t), []).append(t)
        for key, run in runs.items():
            run = tuple(run)
            # a rerun replaces the original once its curve reaches further
            if key not in tasks or reach(run) > reach(tasks[key]):
                tasks[key] = run
    fig, axes = plt.subplots(
        len(ROWS),
        len(columns),
        figsize=(max(3.1 * len(columns), 6.0), 2.6 * len(ROWS) + 1.0),
        squeeze=False,
    )
    # Share y only within one metric (row) and one env (its dataset columns).
    first = {}
    for c, (env, _, _) in enumerate(columns):
        first.setdefault(env, c)
        for r in range(len(ROWS)):
            if first[env] != c:
                axes[r, c].sharey(axes[r, first[env]])
    for c, (env, data, title) in enumerate(columns):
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
    ncol = 6 if len(columns) > 2 else 2
    fig.legend(
        *zip(*pairs),
        loc="upper center",
        ncol=ncol,
        frameon=False,
        fontsize=11,
        handlelength=2.2,
    )
    H, W = fig.get_figheight(), fig.get_figwidth()
    legend_rows = -(-len(pairs) // ncol)
    fig.subplots_adjust(
        left=max(0.105, 1.95 / W),
        right=0.995,
        bottom=0.6 / H,
        top=1 - (0.65 + 0.3 * legend_rows) / H,
        wspace=0.3,
        hspace=0.12,
    )
    fig.supxlabel("Step (×10$^3$)", fontsize=13, y=0.05 / H)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, args.name)
    fig.savefig(stem + ".png", dpi=130)
    fig.savefig(stem + ".pdf")
    print(os.path.abspath(stem + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/eigsuff_plots")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--experiments", nargs="+", help="experiments to read (default: plot_eigsuff's)"
    )
    p.add_argument("--envs", nargs="+", help="only these envs' columns")
    p.add_argument("--name", default="grid", help="output file stem")
    main(p.parse_args())
