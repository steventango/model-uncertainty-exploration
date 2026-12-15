"""Figures and summary table for the eigsuff_* experiments (slurm/experiments.py).

    uv run python scripts/plot_eigsuff.py [--runs runs] [--out runs/eigsuff_plots]

Per env, one PNG each for:
  eval_<env>.png        real-env eval return (D4RL: normalized score) per data regime
  model_<env>.png       return of the evaluated learner INSIDE the model vs in the
                        real env (the gap is model exploitation / model bias)
  modelerr_<env>.png    model error (model_eval/<set>/mse) on held-out D4RL rows, the
                        uniform-coverage set, rollout states re-simulated in the
                        engine and the newest online data
  probe_<env>.png       frozen-model planning probe: real return after k extra
                        planning budgets, one line per probe point
  ppoinner_<env>.png    model-based PPO's learning curve inside the model within each
                        planning round (does PPO converge before the next rollout?)
and summary.csv with one row per (env, data, arm).
"""

import argparse
import csv
import glob
import json
import multiprocessing
import os
import pickle
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PPOConfig
from slurm.experiments import EXPERIMENTS as LAUNCHED

EXPERIMENTS = (
    "eigsuff_d4rl_mbpo",
    "eigsuff_d4rl_ppo",
    "eigsuff_classic",
    "eigsuff_o2o",
    "eigsuff_sac_classic",
    # Reruns without GPU determinism; listed last so they replace the
    # time-limited runs above in plot_eigsuff_grid.py.
    "eigsuff_d4rl_mbpo_nd",
    "eigsuff_classic_mbpo_nd",
)
# D4RL d4rl/infos.py: every v2 dataset uses the env's -random-v0 reference scores.
D4RL_REF = {"halfcheetah": (-280.178953, 12135.0), "walker2d": (1.629008, 4592.3)}
REWARD_COLOR = {"R": "#1f77b4", "REIG": "#ff7f0e", "EIG": "#2ca02c"}
BASELINE_COLOR = {
    "cov": "#7f7f7f",
    "sac": "#9467bd",
    "inac": "#8c564b",
    "sac_from_inac": "#e377c2",
}
SOLVER_STYLE = {"mbpo": "-", "ppo": "--", "o2o": ":"}
MODEL_ERR_SETS = ("rollout_eval", "online", "coverage", "d4rl_mean")


def normalize(env, x):
    for body, (lo, hi) in D4RL_REF.items():
        if body in env.lower():
            return 100 * (np.asarray(x) - lo) / (hi - lo)
    return np.asarray(x)


def cache_fresh(ev):
    """The event file's cache exists and postdates the file's last write. ctime too:
    rsync -a keeps the source mtime, which can predate a cache of a partial copy."""
    cache = ev + ".scalars.pkl"
    if not os.path.exists(cache):
        return False
    st = os.stat(ev)
    return os.path.getmtime(cache) >= max(st.st_mtime, st.st_ctime)


def load_events(ev):
    """{tag: [(step, value)]} for one event file, cached beside it."""
    cache = ev + ".scalars.pkl"
    if cache_fresh(ev):
        with open(cache, "rb") as f:
            return thin(pickle.load(f))
    ea = EventAccumulator(
        ev, size_guidance={"scalars": 0, "histograms": 1, "tensors": 1, "images": 1}
    )
    ea.Reload()
    out = {t: [(e.step, e.value) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return thin(out)


def thin(scalars, keep=3000):
    """At most `keep` evenly spaced points per tag: PPO logs every update."""
    return {
        t: pts[:: -(-len(pts) // keep)] if len(pts) > keep else pts
        for t, pts in scalars.items()
    }


task_dir_events = {}


def load_task(task_dir):
    """{tag: {step: [value per seed]}} for one task, plus its parsed identity."""
    # main.py and offline_to_online.py each overwrite the launcher's config.json:
    # main.py keeps {env, model, label}, offline_to_online.py its full Args.
    with open(os.path.join(task_dir, "config.json")) as f:
        cfg = json.load(f)
    if "algo" in cfg:
        env = cfg["env"]
        data = "mr" if cfg.get("dataset") else "scratch"
        solver, arm = "o2o", cfg["algo"]
    else:
        env = cfg["env"]
        solver, reward, data = cfg["label"].split("_")
        arm = "cov" if data == "cov" else reward
        data = "scratch" if data == "cov" else data
    tags = defaultdict(lambda: defaultdict(list))
    for scalars in task_dir_events[task_dir]:
        for t, points in scalars.items():
            for step, value in points:
                tags[t][step].append(value)
    return {
        "env": env,
        "data": data,
        "solver": solver,
        "arm": arm,
        "tags": tags,
        "dir": task_dir,
        "ppo_timesteps": ppo_timesteps(task_dir),
    }


def ppo_timesteps(task_dir):
    """PPO's per-round budget: logger.log_ppo_returns steps each point at
    round * TOTAL_TIMESTEPS + within-round timestep."""
    exp = LAUNCHED[os.path.basename(os.path.dirname(task_dir))]
    task_id = int(os.path.basename(task_dir).removeprefix("task_"))
    ov = dict(exp.configs[task_id].overrides)
    return int(float(ov.get("ppo.total_timesteps", PPOConfig.total_timesteps)))


def curve(run, tag):
    """steps, mean, 95% CI half-width over seeds (normal approx)."""
    d = run["tags"].get(tag)
    if not d:
        return None
    steps = np.array(sorted(d))
    vals = [np.asarray(d[s], float) for s in steps]
    mean = np.array([v.mean() for v in vals])
    ci = np.array(
        [1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0 for v in vals]
    )
    return steps, mean, ci


def style(run):
    color = BASELINE_COLOR.get(run["arm"], REWARD_COLOR.get(run["arm"], "k"))
    name = f"{run['solver']} {run['arm']}" if run["solver"] != "o2o" else run["arm"]
    return {"color": color, "ls": SOLVER_STYLE[run["solver"]], "label": name}


def plot_lines(ax, runs, tag, env, norm=False):
    for run in runs:
        c = curve(run, tag)
        if c is None:
            continue
        s, m, ci = c
        if norm:
            m, ci = normalize(env, m), normalize(env, m + ci) - normalize(env, m)
        st = style(run)
        ax.plot(s, m, color=st["color"], ls=st["ls"], label=st["label"], lw=1.5)
        ax.fill_between(s, m - ci, m + ci, color=st["color"], alpha=0.12, lw=0)


def final(run, tag, n=2):
    c = curve(run, tag)
    return float(np.mean(c[1][-n:])) if c is not None else np.nan


def probe_gain(run):
    """Mean over probe points of real return after the last extra budget minus k=0."""
    ks = sorted(
        int(t.rsplit("k", 1)[1])
        for t in run["tags"]
        if t.startswith("probe/real_return/k")
    )
    if len(ks) < 2:
        return np.nan, np.nan
    first, last = (
        curve(run, f"probe/real_return/k{ks[0]}"),
        curve(run, f"probe/real_return/k{ks[-1]}"),
    )
    gain = last[1] - first[1]
    return float(gain.mean()), float(np.abs(first[1]).mean())


def main(args):
    tasks = [
        task
        for exp in EXPERIMENTS
        for task in sorted(glob.glob(os.path.join(args.runs, exp, "task_*")))
        if os.path.exists(os.path.join(task, "config.json"))
    ]
    files = {
        t: sorted(glob.glob(os.path.join(t, "**", "events.*[!l]"), recursive=True))
        for t in tasks
    }
    flat = [ev for t in tasks for ev in files[t]]
    with multiprocessing.Pool(args.workers) as pool:
        loaded = dict(zip(flat, pool.map(load_events, flat, chunksize=1)))
    for t in tasks:
        task_dir_events[t] = [loaded[ev] for ev in files[t]]
    runs = [load_task(t) for t in tasks]
    os.makedirs(args.out, exist_ok=True)
    by_env = defaultdict(list)
    for r in runs:
        by_env[r["env"]].append(r)
    rows = []
    for env, er in sorted(by_env.items()):
        datas = sorted({r["data"] for r in er}, key=lambda d: d != "scratch")
        d4rl = env.startswith("D4RL-")
        # 1) real eval return
        fig, axes = plt.subplots(
            1, len(datas), figsize=(6 * len(datas), 4), squeeze=False
        )
        for ax, data in zip(axes[0], datas):
            plot_lines(
                ax,
                [r for r in er if r["data"] == data],
                "eval/mean_return",
                env,
                norm=d4rl,
            )
            ax.set(
                title=f"{env} {data}",
                xlabel="real env steps",
                ylabel="normalized score" if d4rl else "eval return",
            )
            ax.legend(fontsize=7)
        (
            fig.tight_layout(),
            fig.savefig(os.path.join(args.out, f"eval_{env}.png"), dpi=130),
        )
        plt.close(fig)
        mb = [r for r in er if r["solver"] in ("mbpo", "ppo")]
        # 2) in-model vs real return of the evaluated learner
        fig, axes = plt.subplots(
            2, len(datas), figsize=(6 * len(datas), 7), squeeze=False
        )
        for j, data in enumerate(datas):
            for i, solver in enumerate(("mbpo", "ppo")):
                ax = axes[i, j]
                for run in [
                    r for r in mb if r["data"] == data and r["solver"] == solver
                ]:
                    st = style(run)
                    for tag, ls in (
                        ("eval/mean_return", "-"),
                        ("model_return/eval", "--"),
                    ):
                        c = curve(run, tag)
                        if c is not None:
                            ax.plot(
                                c[0],
                                normalize(env, c[1]) if d4rl else c[1],
                                color=st["color"],
                                ls=ls,
                                label=f"{run['arm']} {'real' if ls == '-' else 'in model'}",
                            )
                ax.set(
                    title=f"{solver} {data}: real (solid) vs in model (dashed)",
                    xlabel="real env steps",
                )
                ax.legend(fontsize=7)
        (
            fig.tight_layout(),
            fig.savefig(os.path.join(args.out, f"model_{env}.png"), dpi=130),
        )
        plt.close(fig)
        # 3) model error
        fig, axes = plt.subplots(
            len(MODEL_ERR_SETS),
            len(datas),
            figsize=(6 * len(datas), 3 * len(MODEL_ERR_SETS)),
            squeeze=False,
        )
        for i, sset in enumerate(MODEL_ERR_SETS):
            for j, data in enumerate(datas):
                ax = axes[i, j]
                plot_lines(
                    ax,
                    [r for r in mb if r["data"] == data],
                    f"model_eval/{sset}/mse",
                    env,
                )
                ax.set(
                    title=f"{data}: {sset} standardized MSE",
                    yscale="log",
                    xlabel="real env steps",
                )
                ax.legend(fontsize=6)
        (
            fig.tight_layout(),
            fig.savefig(os.path.join(args.out, f"modelerr_{env}.png"), dpi=130),
        )
        plt.close(fig)
        # 4) planning probe
        probed = [
            r for r in mb if any(t.startswith("probe/real_return") for t in r["tags"])
        ]
        if probed:
            fig, axes = plt.subplots(
                1, len(probed), figsize=(3.2 * len(probed), 3.2), squeeze=False
            )
            for ax, run in zip(axes[0], probed):
                ks = sorted(
                    int(t.rsplit("k", 1)[1])
                    for t in run["tags"]
                    if t.startswith("probe/real_return/k")
                )
                steps = sorted(run["tags"][f"probe/real_return/k{ks[0]}"])
                for s in steps:
                    y = [np.mean(run["tags"][f"probe/real_return/k{k}"][s]) for k in ks]
                    ax.plot(
                        ks,
                        normalize(env, y) if d4rl else y,
                        marker="o",
                        label=f"step {s}",
                    )
                ax.set(
                    title=f"{run['solver']} {run['arm']} {run['data']}",
                    xlabel="extra planning budgets k",
                )
                ax.legend(fontsize=6)
            (
                fig.tight_layout(),
                fig.savefig(os.path.join(args.out, f"probe_{env}.png"), dpi=130),
            )
            plt.close(fig)
        # 5) PPO learning curve inside the model, within each planning round
        ppo = [r for r in mb if r["solver"] == "ppo" and "ppo/eval_return" in r["tags"]]
        if ppo:
            fig, axes = plt.subplots(
                1, len(ppo), figsize=(3.2 * len(ppo), 3.2), squeeze=False
            )
            for ax, run in zip(axes[0], ppo):
                d = run["tags"]["ppo/eval_return"]
                steps = np.array(sorted(d))
                vals = np.array([np.mean(d[s]) for s in steps])
                rnd = steps // run["ppo_timesteps"]
                n = rnd.max() + 1
                cmap = plt.get_cmap("viridis")
                for k in range(n):
                    m = rnd == k
                    if not m.any():
                        continue
                    x = steps[m] % run["ppo_timesteps"]
                    ax.plot(
                        x,
                        normalize(env, vals[m]) if d4rl else vals[m],
                        color=cmap(k / max(n - 1, 1)),
                        lw=0.8,
                    )
                ax.set(
                    title=f"ppo {run['arm']} {run['data']}",
                    xlabel="PPO timesteps in round (dark=early)",
                )
            (
                fig.tight_layout(),
                fig.savefig(os.path.join(args.out, f"ppoinner_{env}.png"), dpi=130),
            )
            plt.close(fig)
        for run in er:
            gain, _base = probe_gain(run)
            rows.append(
                dict(
                    env=env,
                    data=run["data"],
                    solver=run["solver"],
                    arm=run["arm"],
                    seeds=len(
                        next(
                            iter(run["tags"].get("eval/mean_return", {0: []}).values()),
                            [],
                        )
                    ),
                    final_real=round(
                        float(
                            normalize(env, final(run, "eval/mean_return"))
                            if d4rl
                            else final(run, "eval/mean_return")
                        ),
                        2,
                    ),
                    final_in_model=round(
                        float(
                            normalize(env, final(run, "model_return/eval"))
                            if d4rl
                            else final(run, "model_return/eval")
                        ),
                        2,
                    ),
                    probe_gain_real=round(
                        float(
                            normalize(env, gain) - normalize(env, 0) if d4rl else gain
                        ),
                        2,
                    ),
                    **{
                        f"mse_{s}": round(final(run, f"model_eval/{s}/mse"), 4)
                        for s in MODEL_ERR_SETS
                    },
                )
            )
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(runs)} tasks, {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="runs/eigsuff_plots")
    p.add_argument("--workers", type=int, default=24)
    main(p.parse_args())
