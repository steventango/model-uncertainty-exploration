"""CLI for SLURM experiment grids.

Usage (from repo root):
  python -m slurm list
  python -m slurm submit EXPERIMENT [--dry-run] [--include-active] [--cluster CLUSTER]

Accounts and GPUs come from [tool.cluv] in pyproject.toml. `cluv submit --pack` (steventango/cluv
fork) runs as many tasks on each GPU as fit its VRAM (vram_gb per task) and its share of the node's
CPUs and memory, and splits each label's tasks across clusters and GPU types by free GPUs.
"""

import argparse
import subprocess
import sys
from collections import defaultdict

from slurm.experiments import EXPERIMENTS
from slurm.grid import (
    REPO_ROOT,
    Experiment,
    job_name,
    tasks_to_submit,
)
from slurm.queue import QueueCheckFailed, array_spec

MEM_PER_CPU_GB = (
    32  # every cluster's mem-per-cpu in pyproject.toml; trillium ties memory to CPUs
)


def _submission_command(
    exp: Experiment, label: str, to_submit: list[int], cluster: str = "first"
) -> list[str]:
    name = job_name(exp, label)
    args = [
        "cluv",
        "submit",
        cluster,
        f"--job-name={name}",
        f"--time={exp.time_limit}",
        f"--cpus-per-task={-(-exp.memory_gb // MEM_PER_CPU_GB)}",
        f"--array={array_spec(to_submit)}",
        f"--vram={exp.vram_gb}GB",
        "--pack" if exp.pack else "--spread",
        "--parsable",
        "--no-fetch-results",
        "--",
        exp.name,
    ]
    return args


def _tasks_by_label(exp: Experiment, task_ids: list[int]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for task_id in task_ids:
        groups[exp.config(task_id).label].append(task_id)
    return dict(groups)


def _cmd_list(experiments: dict[str, Experiment]) -> int:
    for name in sorted(experiments):
        print(f"{name}: {experiments[name].grid_line()}")
    return 0


def _cmd_submit(args: argparse.Namespace, experiments: dict[str, Experiment]) -> int:
    exp = experiments[args.experiment]

    if not (REPO_ROOT / ".venv").is_dir():
        print(f"No .venv in {REPO_ROOT} — run cluv sync locally", file=sys.stderr)
        return 1

    try:
        to_submit, complete, in_progress = tasks_to_submit(
            exp, skip_active=not args.include_active
        )
    except QueueCheckFailed as error:
        print(
            f"Can't tell which tasks are queued: {error}\n"
            "Run `cluv login`, or pass --include-active to submit without checking.",
            file=sys.stderr,
        )
        return 1
    by_label = _tasks_by_label(exp, to_submit)

    if args.dry_run:
        print(f"Experiment: {exp.name}")
        print(f"Grid: {exp.grid_line()}")
        print(
            f"Complete: {complete} | In progress: {in_progress} | "
            f"To submit: {len(to_submit)}"
        )
        for label, task_ids in sorted(by_label.items()):
            submission_command = _submission_command(exp, label, task_ids, args.cluster)
            label_note = f" (label={label!r})" if label else ""
            print(f"Would run{label_note}: {' '.join(submission_command)}")
        return 0

    if not to_submit:
        print("Nothing to submit (all tasks complete or already queued/running).")
        return 0

    for label, task_ids in sorted(by_label.items()):
        name = job_name(exp, label)
        result = subprocess.run(
            _submission_command(exp, label, task_ids, args.cluster),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            print(
                f"cluv submit failed for {name}:\n{result.stderr}{result.stdout}\n"
                f"sbatch errors are in ~/.cache/cluv/{REPO_ROOT.name}/submission_logs/",
                file=sys.stderr,
            )
            return 1
        # --pack --parsable prints one "<cluster>:<job_id>:<array tasks>" line per job.
        for line in result.stdout.split():
            cluster, job_id, tasks = line.split(":", 2)
            label_note = f", label={label!r}" if label else ""
            print(
                f"Submitted {name} array job {job_id} "
                f"(tasks {tasks} on {cluster}, {exp.time_limit} "
                f"{exp.memory_gb} GB and {exp.vram_gb} GB of VRAM each{label_note})"
            )
            print(f"Monitor: ssh {cluster} squeue --me -j {job_id}")
            print(f"Logs:    runs/{cluster}_{job_id}/slurm-{job_id}_*.out on {cluster}")
    return 0


def main() -> int:
    names = sorted(EXPERIMENTS)
    parser = argparse.ArgumentParser(description="SLURM experiment grids.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list registered experiments").set_defaults(
        func=lambda args: _cmd_list(EXPERIMENTS)
    )

    submit = sub.add_parser("submit", help="submit pending tasks to SLURM")
    submit.add_argument("experiment", choices=names)
    submit.add_argument("--dry-run", action="store_true")
    submit.add_argument("--include-active", action="store_true")
    submit.add_argument(
        "--cluster",
        default="first",
        help="cluster to submit experiments to (default: first)",
    )
    submit.set_defaults(func=lambda args: _cmd_submit(args, EXPERIMENTS))

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
