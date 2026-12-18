"""Tests for the cluv launcher: what `python -m slurm submit` sends to cluv, how it reads
queues and results, the [tool.cluv] config, and the run.sbatch job script."""

import os
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from slurm import grid, queue
from slurm.experiments import EXPERIMENTS

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SBATCH = REPO_ROOT / "slurm" / "run.sbatch"
CLUV = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["cluv"]
GPU_KEYS = ("gpus", "gpus-per-node", "gres")


def _allocations(cluster: dict) -> list[dict]:
    args = cluster.get("sbatch_args", {})
    return args if isinstance(args, list) else [args]


def _executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


# --------------------------------------------------------------- what submit sends to cluv


@pytest.fixture
def submit(monkeypatch, tmp_path):
    """Run `python -m slurm submit ...` against a fake `cluv` on PATH.

    Returns `submit(*cli_args, exit_codes=())` -> (exit code, argv of each cluv call). The fake
    exits with the next of `exit_codes` (0 once they run out) and fails if two calls overlap.
    """
    from slurm import __main__ as cli

    calls, codes, lock = tmp_path / "calls", tmp_path / "codes", tmp_path / "lock"
    (tmp_path / "bin").mkdir()
    _executable(
        tmp_path / "bin" / "cluv",
        "#!/bin/bash\n"
        f"mkdir {lock} 2>/dev/null || exit 9\n"
        f"trap 'rmdir {lock}' EXIT\n"
        f'echo "$*" >> {calls}\n'
        f"code=$(head -n1 {codes}); sed -i 1d {codes}\n"
        'sleep 0.1; echo vulcan:1234:0-1; echo fir:99:2; exit "${code:-0}"\n',
    )
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(
        cli,
        "tasks_to_submit",
        lambda exp, skip_active: (list(range(exp.num_tasks)), 0, 0),
    )

    def run(*cli_args: str, exit_codes=()) -> tuple[int, list[list[str]]]:
        codes.write_text("".join(f"{c}\n" for c in exit_codes))
        monkeypatch.setattr(sys, "argv", ["slurm", "submit", *cli_args])
        code = cli.main()
        lines = calls.read_text().splitlines() if calls.exists() else []
        return code, [line.split() for line in lines]

    return run


def test_submits_one_array_per_label_in_order_never_overlapping(submit):
    code, calls = submit("small_experiment")
    assert code == 0, (
        "concurrent cluv submits race on git fetch in the cluster checkout"
    )
    arrays = [next(a for a in call if a.startswith("--array=")) for call in calls]
    assert arrays == ["--array=0,1", "--array=2,3"]


def test_submit_stops_at_first_failed_cluv_submit(submit):
    code, calls = submit("small_experiment", exit_codes=[1, 0])
    assert (code, len(calls)) == (1, 1)


def test_submit_command(submit):
    exp = EXPERIMENTS["small_experiment"]
    _, (argv, _) = submit(exp.name)

    assert argv[:2] == ["submit", "first"]
    assert argv[-2:] == ["--", exp.name], "run.sbatch reads the experiment from $1"
    flags = argv[2:-2]
    assert all(f.startswith("--") for f in flags), "cluv uses job_script_path"
    for flag in (
        f"--job-name={grid.job_name(exp, exp.configs[0].label)}",
        f"--time={exp.time_limit}",
        f"--vram={exp.vram_gb}GB",
        "--cpus-per-task=1",
        "--pack",
        "--parsable",
        "--no-fetch-results",
    ):
        assert flag in flags
    for banned in ("--account", "--export", "--gres", "--gpus", "--mem"):
        assert not any(f.startswith(banned) for f in flags), (
            f"{banned} comes from [tool.cluv]; trillium rejects --gpus and --mem"
        )


def test_submit_reports_every_job_cluv_spread_the_array_over(submit, capsys):
    submit("small_experiment")
    out = capsys.readouterr().out
    assert "array job 1234 (tasks 0-1 on vulcan" in out
    assert "array job 99 (tasks 2 on fir" in out
    assert "runs/fir_99/slurm-99_*.out on fir" in out


def test_submit_asks_for_memory_as_cpus(submit):
    _, calls = submit("classic_plan_every_cheap_model_long")
    assert "--cpus-per-task=4" in calls[0], "128 GB at 32G per CPU"


def test_submit_can_pin_a_cluster(submit):
    _, calls = submit("small_experiment", "--cluster", "vulcan")
    assert calls[0][:2] == ["submit", "vulcan"]


# --------------------------------------------------------------------------- queue detection


def _fake_run(stdout: str, calls: list):
    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return run


# `cluv sh squeue ... -o %j,%i,%k` output from fir, plus a line from another job, one without
# the cluster prefix, which cluv sh prints for the cluster it runs on, and one from a job of
# `cluv submit --pack`: its bundles of 2 tasks are [11, 12], [20, 21] and [30, 31], each array
# index being its bundle's first task, so index 20 runs tasks 20 and 21.
CLUV_SH_STDOUT = """\
[16:09:41] $ uvx --from=clustershell clush -S --hostfile                sh.py:76
           /tmp/tmpfgh6_c2w.txt squeue --me -r -h -n
           cluv-small_experiment-ln_off,cluv-small_experiment-ln_on -o
           %j,%i,%k
fir: cluv-small_experiment-ln_on,10625009_2,cluv estimated start: 2026-12-17T10:00:00Z
fir: cluv-small_experiment-ln_on,10625009_3,(null)
fir: cluv-small_experiment-ln_off,10625010_0,(null)
vulcan: cluv-other_exp,555_7,(null)
cluv-small_experiment-ln_off,10625010_1,(null)
rocky: cluv-small_experiment-ln_on,42_20,cluv tasks: 11-12,20-21,30-31 per job: 2; cluv estimated start: 2026-12-17T10:00:00Z
"""
JOB_NAMES = {"cluv-small_experiment-ln_off", "cluv-small_experiment-ln_on"}


def test_active_task_ids_reads_every_cluster(monkeypatch):
    calls: list = []
    monkeypatch.setattr(queue.subprocess, "run", _fake_run(CLUV_SH_STDOUT, calls))
    assert queue.active_task_ids(JOB_NAMES) == {0, 1, 2, 3, 20, 21}
    assert calls[0][:2] == ["cluv", "sh"]


def test_squeue_arguments_survive_clush_unquoted(monkeypatch):
    calls: list = []
    monkeypatch.setattr(queue.subprocess, "run", _fake_run("", calls))
    queue.active_task_ids(JOB_NAMES)
    # clush joins the arguments and the remote shell re-splits them once.
    remote = shlex.split(" ".join(calls[0][2:]))
    assert remote[:2] == ["bash", "-lc"]
    squeue = shlex.split(remote[2])
    assert squeue[0] == "squeue"
    assert squeue[squeue.index("-n") + 1] == ",".join(sorted(JOB_NAMES))
    assert squeue[squeue.index("-o") + 1] == "%j,%i,%k"


@pytest.mark.parametrize(
    "outcome",
    [
        FileNotFoundError("cluv"),
        subprocess.CalledProcessError(1, "cluv", "", "squeue: error"),
        subprocess.CompletedProcess(
            "cluv", 0, "Not currently connected to any cluster. Use `cluv login`.\n", ""
        ),
    ],
)
def test_active_task_ids_fails_when_a_queue_is_unreadable(monkeypatch, outcome):
    def run(cmd, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(queue.subprocess, "run", run)
    with pytest.raises(queue.QueueCheckFailed):
        queue.active_task_ids(JOB_NAMES)


# --------------------------------------------------------------------------- results layout


def test_log_dir_is_under_repo_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    exp = EXPERIMENTS["classic_grid"]
    assert exp.log_dir(3) == tmp_path / "runs" / "classic_grid" / "task_0003"


def test_completed_tasks_are_read_where_cluv_sync_fetches_them(monkeypatch, tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cluv]\nresults_path = "$SCRATCH/mue/runs"\n'
        f'[tool.cluv.local]\nenv = {{ SCRATCH = "{tmp_path}/scratch" }}\n'
    )
    monkeypatch.setenv("SCRATCH", "/cluster/scratch")
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    exp = EXPERIMENTS["small_experiment"]
    fetched = tmp_path / "scratch" / "mue" / "runs" / exp.name
    for task_id in (0, 2):
        (fetched / exp.task_dir_name(task_id)).mkdir(parents=True)
        (fetched / exp.task_dir_name(task_id) / "COMPLETE").touch()

    to_submit, complete, _ = grid.tasks_to_submit(exp, skip_active=False)
    assert (to_submit, complete) == ([1, 3], 2)


def test_local_results_land_in_the_main_checkout(monkeypatch):
    monkeypatch.setenv("PWD", str(REPO_ROOT))
    main_checkout = REPO_ROOT.parent / "model-uncertainty-exploration"
    assert grid.local_results_dir().resolve() == main_checkout / "runs"


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_every_task_builds_main_argv(name):
    exp = EXPERIMENTS[name]
    for task_id in range(exp.num_tasks):
        argv = grid._main_argv(exp, task_id)
        assert argv[0] == exp.config(task_id).script
        assert argv[argv.index("--log-dir") + 1] == str(exp.log_dir(task_id))


# --------------------------------------------------------------------------- cluv config


def test_every_allocation_requests_one_gpu():
    for key in (*GPU_KEYS, "mem-per-cpu"):
        assert key not in CLUV["sbatch_args"], (
            f"{key} belongs per cluster: trillium rejects --gpus and memory requests"
        )
    for name, cluster in CLUV["clusters"].items():
        for args in _allocations(cluster):
            keys = [k for k in GPU_KEYS if k in args]
            assert len(keys) == 1, f"{name}: no GPU request runs the job on CPU"
            (key,) = keys
            assert "mi300a" not in args[key], f"{name}: mi300a is AMD; JAX needs CUDA"
            assert "g." not in args[key], f"{name}: --vram picks MIG slices"
            if name in ("fir", "nibi"):
                assert ":" in args["gpus"], f"{name} needs a GPU model"
            if name == "tamia":
                assert args["gpus-per-node"] == "h100:4", "tamia allocates whole nodes"
            if name.startswith("trillium"):
                assert key == "gpus-per-node", f"{name} rejects --gpus"
                assert not any(k.startswith("mem") for k in args), (
                    f"{name} rejects memory requests"
                )


def test_every_cluster_grants_the_same_memory_per_cpu():
    from slurm.__main__ import MEM_PER_CPU_GB

    for name, cluster in CLUV["clusters"].items():
        for args in _allocations(cluster):
            if not name.startswith("trillium"):
                assert args["mem-per-cpu"] == f"{MEM_PER_CPU_GB}G", name


def test_project_dirs():
    for name, cluster in CLUV["clusters"].items():
        project_dir = cluster.get("project_dir", CLUV["project_dir"])
        assert project_dir.endswith("/model-uncertainty-exploration"), name
    # killarney: "Submitting jobs from directories residing in /home is not permitted".
    # trillium: "Job output requested to be written to a filesystem not available on
    # compute nodes".
    for name in ("killarney", "trillium", "trillium-gpu"):
        assert CLUV["clusters"][name]["project_dir"].startswith("$SCRATCH/"), name


def test_cluv_config_matches_run_sbatch():
    assert CLUV["job_script_path"] == "slurm/run.sbatch"
    assert CLUV["results_symlink"] == "runs", "run.sbatch writes through runs/"
    assert CLUV["results_path"].endswith("model-uncertainty-exploration/runs")
    for key in ("output", "error"):
        assert key not in CLUV["sbatch_args"], "cluv sets the log path"


# --------------------------------------------------------------------------- run.sbatch


def test_run_sbatch_has_no_sbatch_directives():
    assert "#SBATCH" not in RUN_SBATCH.read_text(), "sbatch options live in [tool.cluv]"


@pytest.fixture
def fake_cluster(tmp_path):
    """A cluv-style project checkout plus fake uv/python, enough to run run.sbatch."""
    project = tmp_path / "project"
    scratch_runs = tmp_path / "scratch" / "runs"
    tmpdir = tmp_path / "slurm_tmpdir"
    bin_dir = tmp_path / "bin"
    for d in (project, scratch_runs, tmpdir, bin_dir):
        d.mkdir(parents=True)

    def git(*args) -> str:
        return subprocess.run(
            ["git", "-C", str(project), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (project / "VERSION").write_text("old\n")
    git("add", "VERSION")
    git("commit", "-qm", "old")
    old_commit = git("rev-parse", "HEAD")
    (project / "VERSION").write_text("new\n")
    git("commit", "-qam", "new")

    (project / "runs").symlink_to(scratch_runs)
    (project / ".venv" / "bin").mkdir(parents=True)
    # Fake interpreter: answers prepare_task with MAIN_ARGS, then records where main ran.
    _executable(
        project / ".venv" / "bin" / "python",
        "#!/bin/bash\n"
        'if [[ "$1 $3" == "-m --tasks" ]]; then\n'
        '  echo "${FAKE_BUNDLE:-$4}"\n'
        'elif [[ "$1" == "-m" ]]; then\n'
        "  echo \"MAIN_ARGS='main.py --exp $3 --task $4'\"\n"
        "else\n"
        '  { echo "args=$*"; echo "pwd=$PWD"; echo "version=$(cat VERSION)";\n'
        '    echo "runs=$(readlink runs)"; } > "$RESULT_FILE"\n'
        '  echo "$* mem=$XLA_PYTHON_CLIENT_MEM_FRACTION" >> "$RESULT_FILE.all"\n'
        '  echo "hello from ${@: -1}"\n'
        '  [[ "${@: -1}" != "${FAIL_TASK:-}" ]]\n'
        "fi\n",
    )
    _executable(bin_dir / "uv", '#!/bin/bash\necho "uv $*" >> "$UV_LOG"\n')

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "SLURM_SUBMIT_DIR": str(project),
        "SCRATCH": str(tmp_path / "scratch"),
        "SLURM_TMPDIR": str(tmpdir),
        "SLURM_ARRAY_TASK_ID": "7",
        "GIT_COMMIT": old_commit,
        "RESULT_FILE": str(tmp_path / "result.txt"),
        "UV_LOG": str(tmp_path / "uv.log"),
    }
    return {
        "project": project,
        "scratch_runs": scratch_runs,
        "tmpdir": tmpdir,
        "env": env,
        "result": tmp_path / "result.txt",
        "uv_log": tmp_path / "uv.log",
    }


def _run_sbatch(env, *args):
    return subprocess.run(
        ["bash", str(RUN_SBATCH), *args],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        cwd=env["SLURM_SUBMIT_DIR"],
    )


def _assert_refused(fake_cluster, proc, reason: str) -> None:
    assert proc.returncode != 0
    assert reason in proc.stdout + proc.stderr
    assert not fake_cluster["result"].exists(), "main.py must not run"


def test_run_sbatch_runs_task_from_clone_at_commit(fake_cluster):
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    assert proc.returncode == 0, proc.stderr + proc.stdout

    result = dict(
        line.split("=", 1) for line in fake_cluster["result"].read_text().splitlines()
    )
    workdir = fake_cluster["tmpdir"] / "project"
    assert result["args"] == "main.py --exp classic_grid --task 7"
    assert Path(result["pwd"]).resolve() == workdir.resolve()
    assert result["version"] == "old"  # GIT_COMMIT, not the checkout's HEAD
    assert Path(result["runs"]).resolve() == fake_cluster["scratch_runs"].resolve()
    assert "sync --frozen" in fake_cluster["uv_log"].read_text()


@pytest.mark.parametrize("fail_task", ["", "8"], ids=["ok", "one-fails"])
def test_run_sbatch_runs_a_packed_bundle_side_by_side(fake_cluster, fail_task):
    env = {
        **fake_cluster["env"],
        "CLUV_TASKS_PER_JOB": "4",
        "FAKE_BUNDLE": "7 8 9",
        "FAIL_TASK": fail_task,
    }
    proc = _run_sbatch(env, "classic_grid")

    assert proc.returncode == (1 if fail_task else 0), proc.stderr + proc.stdout
    ran = sorted(Path(f"{fake_cluster['result']}.all").read_text().splitlines())
    # Each of the bundle's tasks gets its share of the GPU memory (0.9 / CLUV_TASKS_PER_JOB).
    assert ran == [
        f"main.py --exp classic_grid --task {t} mem=0.225" for t in (7, 8, 9)
    ]
    assert "[task 9] hello from 9" in proc.stdout, "each task's output is labelled"
    assert ("task 8 failed" in proc.stdout) == bool(fail_task)


def test_packed_bundle_is_read_from_cluv_env(monkeypatch):
    from slurm import prepare_task

    monkeypatch.delenv("CLUV_TASKS_PER_JOB", raising=False)
    assert prepare_task.bundle(7) == [7]
    monkeypatch.setenv("CLUV_ARRAY_TASKS", "0-2,7,9")
    monkeypatch.setenv("CLUV_TASKS_PER_JOB", "2")
    assert prepare_task.bundle(2) == [2, 7]


@pytest.mark.parametrize("var", ["SLURM_ARRAY_TASK_ID", "SLURM_TMPDIR", "GIT_COMMIT"])
def test_run_sbatch_requires_slurm_and_cluv_env(fake_cluster, var):
    env = {k: v for k, v in fake_cluster["env"].items() if k != var}
    _assert_refused(fake_cluster, _run_sbatch(env, "classic_grid"), var)


def test_run_sbatch_requires_experiment(fake_cluster):
    _assert_refused(fake_cluster, _run_sbatch(fake_cluster["env"]), "EXPERIMENT")


def test_run_sbatch_refuses_real_runs_directory(fake_cluster):
    runs = fake_cluster["project"] / "runs"
    runs.unlink()
    runs.mkdir()
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    _assert_refused(fake_cluster, proc, "runs symlink")


def test_run_sbatch_requires_venv(fake_cluster):
    shutil.rmtree(fake_cluster["project"] / ".venv")
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    _assert_refused(fake_cluster, proc, "cluv sync")


def test_seed_shards_split_each_config_over_consecutive_tasks():
    configs = grid.sweep(env=("Pendulum-v1", "CartPole-v1"), label="x")
    exp = grid.Experiment(name="sharded", configs=configs, num_seeds=10, seed_shards=3)
    assert exp.num_tasks == 6
    assert [exp.config(t).env for t in range(6)] == ["Pendulum-v1"] * 3 + [
        "CartPole-v1"
    ] * 3
    assert [exp.first_seed(t) for t in range(6)] == [0, 10, 20] * 2
    argv = grid._main_argv(exp, 4)
    assert argv[argv.index("--env") + 1] == "CartPole-v1"
    assert argv[argv.index("--seed") + 1] == "10"
    assert argv[argv.index("--num-seeds") + 1] == "10"
    assert exp.task_config(4)["base_seed"] == 10


def test_unpacked_experiment_spreads_instead_of_packing():
    exp = EXPERIMENTS["eigsuff_pendulum_long_ppo"]
    from slurm import __main__ as cli

    args = cli._submission_command(exp, exp.configs[0].label, [0, 1, 2])
    assert "--spread" in args and "--pack" not in args
