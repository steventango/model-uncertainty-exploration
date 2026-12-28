"""SLURM queue helpers."""

import re
import shlex
import subprocess

# One array task per line, as `[<cluster>: ]<job name>,<array job id>_<task id>`.
# clush adds the cluster prefix; cluv also echoes its own command line, which never matches.
_SQUEUE_TASK = re.compile(r"^(?:[\w.-]+: )?(?P<name>[^,\s]+),\d+_(?P<task>\d+)$")


class QueueCheckFailed(RuntimeError):
    pass


def active_task_ids(job_names: set[str]) -> set[int]:
    """Array task ids of `job_names` queued or running on every cluster cluv is connected to."""
    squeue = shlex.join(
        [
            "squeue",
            "--me",
            "-r",  # one line per array task, so pending arrays aren't shown as 123_[0-9]
            "-h",
            "-n",
            ",".join(sorted(job_names)),
            "-o",
            "%j,%i",
        ]
    )
    # A login shell: killarney only puts squeue on PATH there.
    cmd = ["cluv", "sh", f"bash -lc {shlex.quote(squeue)}"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", "") or error
        raise QueueCheckFailed(f"cluv sh squeue failed: {detail}") from error
    if "Not currently connected" in result.stdout:
        raise QueueCheckFailed(result.stdout.strip())

    active: set[int] = set()
    for line in result.stdout.splitlines():
        match = _SQUEUE_TASK.match(line.strip())
        if match and match["name"] in job_names:
            active.add(int(match["task"]))
    return active


def array_spec(task_ids: list[int]) -> str:
    return ",".join(str(t) for t in task_ids)
