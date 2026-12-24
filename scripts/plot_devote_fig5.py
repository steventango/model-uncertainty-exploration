"""Replicate Figure 5 of the DEVOTE paper (arXiv 2609.35525): state coverage."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

EXPERIMENTS = ("devote_fig5", "devote_fig5_baselines")
# env: title, env steps, and plotted steps per env step. The paper's logger counts
# PointMaze and Cheetah steps twice (action repeat 2, which PointMaze ignores).
PANELS = {
    "DeepSea-50": ("DeepSea", 500_000, 1),
    "PointMaze-largespiral": ("PointMaze", 2_500_000, 2),
    "cheetah-run": ("Cheetah", 2_500_000, 2),
}
METHODS = {
    "sac": ("SAC", "#575757"),
    "sombrl": ("SOMBRL", "#117163"),
    "ts": ("TS", "#550063"),
    "rnd": ("RND", "#f0d000"),
    "devote": ("DEVOTE", "#f3535b"),
}
NUM_BINS = 500
SMOOTHING_BINS = 50


def load_seed(seed_dir: Path) -> pd.DataFrame:
    config = json.loads((seed_dir.parent / "config.json").read_text())
    events = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0}).Reload()
    scalars = events.Scalars("coverage/percent")
    return pd.DataFrame(
        {
            "env": config["env"],
            "method": config["label"],
            "seed": seed_dir.name,
            "step": [s.step for s in scalars],
            "coverage": [s.value for s in scalars],
        }
    )


def curves(runs: pd.DataFrame, max_steps: int) -> pd.DataFrame:
    """The paper's processing: bin, interpolate, then smooth mean and standard error."""
    bins = np.ceil(runs["step"] / max_steps * NUM_BINS).clip(1, NUM_BINS)
    binned = runs.groupby([bins.rename("bin"), "seed"])["coverage"].mean().unstack()
    binned = binned.reindex(np.arange(1, NUM_BINS + 1)).interpolate()
    stats = pd.DataFrame({"mean": binned.mean(axis=1), "se": binned.sem(axis=1)})
    return stats.rolling(SMOOTHING_BINS, min_periods=1).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("devote_fig5.pdf"))
    parser.add_argument(
        "--published",
        type=Path,
        help="CSV of the paper's curves (env, method, stat, step_m, coverage) to overlay",
    )
    args = parser.parse_args()

    seed_dirs = [
        seed_dir
        for name in EXPERIMENTS
        for seed_dir in sorted((args.runs / name).glob("task_*/seed_*"))
    ]
    with ProcessPoolExecutor() as pool:
        data = pd.concat(pool.map(load_seed, seed_dirs))
    published = pd.read_csv(args.published) if args.published else None

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    summary = []
    for ax, (env, (title, max_steps, multiplier)) in zip(axes, PANELS.items()):
        for method, (label, color) in METHODS.items():
            runs = data[(data["env"] == env) & (data["method"] == method)]
            if runs.empty:
                continue
            curve = curves(runs, max_steps)
            x = curve.index / NUM_BINS * max_steps * multiplier / 1e6
            low, high = curve["mean"] - curve["se"], curve["mean"] + curve["se"]
            ax.plot(x, curve["mean"], color=color, label=label)
            ax.fill_between(x, low, high, color=color, alpha=0.2, linewidth=0)
            row = {
                "env": title,
                "method": label,
                "seeds": runs["seed"].nunique(),
                "step_m": runs["step"].max() * multiplier / 1e6,
                "mean": curve["mean"].iloc[-1],
                "se": curve["se"].iloc[-1],
            }
            if published is not None:
                paper = published.query(
                    "env == @title.lower() and method == @method and stat == 'mean'"
                )
                ax.plot(paper["step_m"], paper["coverage"], color=color, ls=":")
                row["paper"] = paper["coverage"].iloc[-1]
            summary.append(row)
        ax.set(title=title, xlabel="step (M)", ylabel="Coverage (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5
    )
    fig.savefig(args.output, dpi=200)
    print(pd.DataFrame(summary).to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
