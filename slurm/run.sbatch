#!/bin/bash
# One array task of an experiment grid. Submit via `python -m slurm submit EXP`
# (which calls `cluv submit`), not by hand.

set -euo pipefail

EXPERIMENT="${1:-${EXPERIMENT:-}}"
: "${EXPERIMENT:?usage: run.sbatch EXPERIMENT (submit via python -m slurm submit)}"
task_id="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set}"


project_root="$SLURM_SUBMIT_DIR"
project_name="$(basename "$project_root")"
workdir="${SLURM_TMPDIR:?SLURM_TMPDIR not set}/$project_name"

# Results go through the project's `runs` symlink, which cluv points at results_path on
# $SCRATCH. Refuse to run without it rather than writing results to $HOME or $SLURM_TMPDIR.
if [[ ! -L "$project_root/runs" ]]; then
    echo "No runs symlink in $project_root; check results_symlink in pyproject.toml and run cluv sync."
    exit 1
fi
if [[ ! -d "$project_root/.venv" ]]; then
    echo "Missing .venv in $project_root; run cluv sync first."
    exit 1
fi

# Run from a private clone at the submitted commit, so later `cluv sync` calls can't change
# the code or virtualenv before a submitted job runs
: "${GIT_COMMIT:?GIT_COMMIT not set; submit with cluv}"
echo "Cloning $project_root at $GIT_COMMIT into $workdir"
git clone --quiet "$project_root" "$workdir"
git -C "$workdir" checkout --quiet --detach "$GIT_COMMIT"
# Copy the virtualenv (compute nodes may be offline), then make it match the lockfile.
cp -r "$project_root/.venv" "$workdir/.venv"
if [[ -e /dev/kfd ]]; then
    # AMD GPU (Nibi's MI300A): swap the CUDA plugin for ROCm. Fetches the ROCm wheels unless
    # the uv cache has them. JAX_PLATFORMS makes a broken ROCm setup fail instead of
    # silently running on the CPU.
    uv sync --frozen --directory "$workdir" --no-group cuda --group rocm
    export JAX_PLATFORMS=rocm
    # MI300A's GPU memory is the node's RAM: grabbing 90% of it up front starves the other jobs.
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
else
    uv sync --frozen --directory "$workdir"
fi
# runs/ is gitignored, so the clone lacks it; point it at the shared results dir.
ln -s "$(readlink -f "$project_root/runs")" "$workdir/runs"

export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_cpu_multi_thread_eigen=false"



cd "$workdir"
VENV="$workdir/.venv/bin/python"
eval "$("$VENV" -m slurm.prepare_task "$EXPERIMENT" "$task_id")"
echo "experiment=${EXPERIMENT} task=${task_id} commit=${GIT_COMMIT}: ${MAIN_ARGS}"
exec "$VENV" ${MAIN_ARGS}
