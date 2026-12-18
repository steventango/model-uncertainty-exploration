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
uv sync --frozen --directory "$workdir"
# runs/ is gitignored, so the clone lacks it; point it at the shared results dir.
ln -s "$(readlink -f "$project_root/runs")" "$workdir/runs"

# GPU determinism is opt-in (export XLA_FLAGS=--xla_gpu_deterministic_ops=true):
# it makes SAC's scatter-add gradients ~16x slower.
export XLA_FLAGS="${XLA_FLAGS:-} --xla_cpu_multi_thread_eigen=false"
# Raw D4RL hdf5 files for d4rl:<name> datasets (offline_data.d4rl_dataset_path).
export D4RL_DATA_DIR="${D4RL_DATA_DIR:-$SCRATCH/data/d4rl_raw}"
export MODEL_EVAL_COVERAGE_DIR="${MODEL_EVAL_COVERAGE_DIR:-$SCRATCH/data/coverage}"



cd "$workdir"
VENV="$workdir/.venv/bin/python"

run_task() {
    eval "$("$VENV" -m slurm.prepare_task "$EXPERIMENT" "$1")"
    echo "experiment=${EXPERIMENT} task=$1 commit=${GIT_COMMIT}: ${MAIN_ARGS}"
    exec "$VENV" ${MAIN_ARGS}
}

# `cluv submit --pack` gives an array element several tasks to run side by side on its GPU.
read -r -a tasks <<< "$("$VENV" -m slurm.prepare_task --tasks "$task_id")"
if (( ${#tasks[@]} == 1 )); then
    run_task "${tasks[0]}"
fi

# Each task gets an equal share of the GPU memory, and MPS (where available) lets their kernels
# run at the same time instead of taking turns.
XLA_PYTHON_CLIENT_MEM_FRACTION="$(awk "BEGIN { print 0.9 / ${CLUV_TASKS_PER_JOB} }")"
export XLA_PYTHON_CLIENT_MEM_FRACTION
if command -v nvidia-cuda-mps-control > /dev/null; then
    export CUDA_MPS_PIPE_DIRECTORY="$SLURM_TMPDIR/mps-pipe" CUDA_MPS_LOG_DIRECTORY="$SLURM_TMPDIR/mps-log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d && trap 'echo quit | nvidia-cuda-mps-control' EXIT
fi
echo "Running tasks ${tasks[*]} on one GPU (XLA memory fraction ${XLA_PYTHON_CLIENT_MEM_FRACTION})"
pids=()
for task in "${tasks[@]}"; do
    (run_task "$task") > >(sed -u "s/^/[task $task] /") 2>&1 &
    pids+=("$!")
done
failed=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        echo "task ${tasks[$i]} failed"
        failed=1
    fi
done
exit "$failed"
