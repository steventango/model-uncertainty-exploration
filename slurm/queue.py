"""SLURM queue helpers."""

import subprocess


#return the job name and array task ids of each running job,
#or None if the job is non-array
def _parse_squeue_array_line(line: str) -> tuple:
    line = line.strip()
    if not line or line == "N/A" or len(line.split(" ")) != 3:
        return None, None
    job_name = line.split(" ")[-2]
    for sep in ("_", "."):
        if sep in line:
            suffix = line.rsplit(sep, 1)[-1]
            if suffix.isdigit():
                return job_name, int(suffix)
    return None, None


def active_task_ids(job_name: str) -> set[int]:
    cmd = [
        "cluv",
        "sh",
        "squeue",
        "--me", #display only jobs by my user
        "-n", job_name, #display only jobs with specified name
        "-r", #display each job in an array
        "-h", #display data with no header
        "-o", "%j %i", #format as `cluster: job_name jobid_arrayid`
        #cluv will add the cluster name but isn't required to
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return set()

    active: set[int] = set()
    for line in result.stdout.splitlines():
        name, task_id = _parse_squeue_array_line(line)
        if task_id is not None and name == job_name:
            active.add(task_id)
    return active


def array_spec(task_ids: list[int]) -> str:
    return ",".join(str(t) for t in task_ids)
