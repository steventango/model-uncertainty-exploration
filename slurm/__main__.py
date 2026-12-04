"""CLI for SLURM experiment grids.

Usage (from repo root):
  python -m slurm list
  python -m slurm submit EXPERIMENT [--dry-run] [--include-active]
  python -m slurm submit EXPERIMENT --account ACCT

Set SLURM_ACCOUNT or pass --account for sbatch.
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from slurm.experiments import EXPERIMENTS
from slurm.grid import (
    REPO_ROOT,
    Experiment,
    job_name,
    tasks_to_submit,
)
from slurm.queue import array_spec


def _submission_command(
    exp: Experiment,
    label: str,
    to_submit: list[int],
    cluster: str = "first"
) -> list[str]:
    name = job_name(exp, label)
    args = [
        "cluv",
        "submit",
        cluster,
        f"--job-name={name}",
        f"--time={exp.time_limit}",
        *([f"--mem-per-cpu={exp.mem_per_cpu}"] if exp.mem_per_cpu else []),
        f"--array={array_spec(to_submit)}",
        "--parsable",
        "--no-fetch-results",
        "--", #separate sbatch args from experiment args
        exp.name,
    ]
    return args


def _tasks_by_label(exp: Experiment, task_ids: list[int]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for task_id in task_ids:
        groups[exp.configs[task_id].label].append(task_id)
    return dict(groups)


def _cmd_list(experiments: dict[str, Experiment]) -> int:
    for name in sorted(experiments):
        print(f"{name}: {experiments[name].grid_line()}")
    return 0


def _cmd_submit(args: argparse.Namespace, experiments: dict[str, Experiment]) -> int:
    exp = experiments[args.experiment]

    if not (REPO_ROOT / ".venv").is_dir():
        print(
            f"No .venv in {REPO_ROOT} — run cluv sync locally", file=sys.stderr
        )
        return 1

    to_submit, complete, in_progress = tasks_to_submit(
        exp, skip_active=not args.include_active
    )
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

    # One `cluv submit` per label group, all started at once: each one blocks until its array
    # starts running on some cluster. If one fails, the others almost certainly will too, so
    # stop them all and exit.
    procs: list[subprocess.Popen] = []
    stopping = threading.Event()

    def submit(label: str, task_ids: list[int]) -> tuple[int, str, str]:
        if stopping.is_set():
            return 1, "", "not started: another submission failed"
        command = _submission_command(exp, label, task_ids, args.cluster)
        # Own process group, so stopping it also stops cluv's children (e.g. ssh).
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        procs.append(proc)
        stdout, stderr = proc.communicate()
        return proc.returncode, stdout, stderr

    print(f"Submitting {len(by_label)} array job(s); each returns once it starts running.")
    #run all of the `cluv submit`s in parallel
    with ThreadPoolExecutor(max_workers=len(by_label)) as pool:
        futures = {
            pool.submit(submit, label, task_ids): (label, task_ids)
            for label, task_ids in sorted(by_label.items())
        }
        for future in as_completed(futures):
            label, task_ids = futures[future]
            name = job_name(exp, label)
            returncode, stdout, stderr = future.result()
            #if cluv returns an error, kill all of the ongoing submissions
            if returncode != 0:
                stopping.set()
                for proc in procs:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                print(
                    f"cluv submit failed for {name}; stopped the other submissions.\n"
                    f"{stderr}{stdout}\n"
                    "Arrays a stopped submission had already queued may still be "
                    "queued: check `cluv status`.",
                    file=sys.stderr,
                )
                return 1
            #parse the jobID and cluster for monitoring and logs hints. Happens for each submitted job
            # --parsable prints "<cluster>:<job_id>" for `first`, just "<job_id>" otherwise.
            cluster, _, job_id = stdout.strip().rpartition(":")
            cluster = cluster or args.cluster
            label_note = f", label={label!r}" if label else ""
            print(
                f"Submitted {name} array job {job_id} "
                f"({len(task_ids)} tasks, 1 full GPU on {cluster} x {exp.time_limit} "
                f"/ {exp.mem_per_cpu or 'default'} memory per CPU each{label_note})"
            )
            print(f"Monitor: ssh {cluster} squeue --me -j {job_id}")
            # cluv prefixes job names with "cluv-"; %x in the log path is the job name.
            print(f"Logs:    runs/slurm/cluv-{name}_{job_id}_*.out on {cluster}")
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
        "--account",
        default=os.environ.get("SLURM_ACCOUNT"),
        help="SLURM account (default: $SLURM_ACCOUNT)",
    )
    submit.add_argument(
        "--cluster", default="first",
        help="cluster to submit experiments to (default: first)"
        )
    submit.set_defaults(func=lambda args: _cmd_submit(args, EXPERIMENTS))

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
