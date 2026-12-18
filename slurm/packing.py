"""Which tasks a `cluv submit --pack` array element runs.

A copy of cluv's contract (cluv/cli/submit_utils/spread.py), so jobs need no cluv on the cluster:
each array element runs a bundle of up to CLUV_TASKS_PER_JOB consecutive tasks from
CLUV_ARRAY_TASKS, and its array index is the bundle's first task. The job comment says the same.
"""

import re

TASKS_COMMENT_RE = re.compile(r"cluv tasks: (?P<tasks>\S+) per job: (?P<per_job>\d+)")
_ARRAY_RANGE_RE = re.compile(r"^(\d+)(?:-(\d+)(?::(\d+))?)?$")


def parse_array_spec(spec: str) -> list[int]:
    """Task ids of an `--array` value (any `%` throttle ignored).

    >>> parse_array_spec("0-3,7,10-14:2%5")
    [0, 1, 2, 3, 7, 10, 12, 14]
    """
    task_ids: list[int] = []
    for part in spec.partition("%")[0].split(","):
        match = _ARRAY_RANGE_RE.match(part.strip())
        if not match:
            raise ValueError(f"Invalid --array value: {spec!r}")
        first, last, step = match.groups()
        task_ids.extend(range(int(first), int(last or first) + 1, int(step or 1)))
    return sorted(set(task_ids))


def packed_tasks(array_tasks: str, per_job: int, array_index: int) -> list[int]:
    """The tasks the array element `array_index` runs.

    >>> packed_tasks("0-2,7,9", per_job=2, array_index=2)
    [2, 7]
    """
    ids = parse_array_spec(array_tasks)
    for i in range(0, len(ids), per_job):
        if ids[i] == array_index:
            return ids[i : i + per_job]
    raise ValueError(
        f"No bundle of {array_tasks!r} (by {per_job}) starts at {array_index}"
    )
