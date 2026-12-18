"""Set up one array task and print MAIN_ARGS for run.sbatch (not user-facing).

`python -m slurm.prepare_task EXPERIMENT TASK_ID` writes the task's config and prints MAIN_ARGS.
`python -m slurm.prepare_task --tasks ARRAY_INDEX` prints the tasks this array element runs: the
bundle `cluv submit --pack` gave it (CLUV_ARRAY_TASKS, CLUV_TASKS_PER_JOB), or just ARRAY_INDEX.
"""

import os
import sys

from slurm.experiments import EXPERIMENTS
from slurm.grid import prepare_task


def bundle(array_index: int) -> list[int]:
    if "CLUV_TASKS_PER_JOB" not in os.environ:
        return [array_index]
    from cluv.cli.submit_utils.spread import packed_tasks

    return packed_tasks(
        os.environ["CLUV_ARRAY_TASKS"],
        int(os.environ["CLUV_TASKS_PER_JOB"]),
        array_index,
    )


def main() -> None:
    if sys.argv[1] == "--tasks":
        print(*bundle(int(sys.argv[2])))
        return
    prepare_task(EXPERIMENTS[sys.argv[1]], int(sys.argv[2]))


if __name__ == "__main__":
    main()
