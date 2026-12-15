# model-uncertainty-exploration

## Submitting jobs

Jobs are submitted from your own machine with [cluv](https://mila-iqia.github.io/cluv/).

1. From the repository root, log in to the clusters: `cluv login vulcan rocky fir ...`
2. Preview the commands: `uv run python -m slurm submit --dry-run <experiment>`
3. Submit: `uv run python -m slurm submit <experiment>`. Add `--cluster <name>` to pick a cluster; by default cluv picks the allocation that starts first.

Experiments are defined in `slurm/experiments.py`. Cluster accounts and GPU requests are in `[tool.cluv]` in `pyproject.toml`.

## Fetching results

`scripts/sync.sh` runs `cluv sync` and plots the results. Results land in `runs/` of the checkout named `model-uncertainty-exploration`, so worktrees share one results directory. Run cluv and the launcher from the repository root.
