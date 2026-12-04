"""Verification tests for the cluv-based launcher (slurm/ package, run.sbatch, cluv config)."""

import os
import shutil
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest

from slurm import grid, queue
from slurm.experiments import EXPERIMENTS

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SBATCH = REPO_ROOT / "slurm" / "run.sbatch"

with open(REPO_ROOT / "pyproject.toml", "rb") as _f:
    CLUV = tomllib.load(_f)["tool"]["cluv"]


def pending(step: str):
    return pytest.mark.xfail(strict=True, reason=f"plan step not done yet: {step}")


# --------------------------------------------------------------------------- results layout


def test_log_dir_is_under_repo_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    exp = EXPERIMENTS["classic_grid"]
    assert exp.log_dir(3) == tmp_path / "runs" / "classic_grid" / "task_0003"


def test_completion_marker_read_from_log_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    exp = EXPERIMENTS["classic_grid"]
    assert not exp.is_complete(0)
    exp.log_dir(0).mkdir(parents=True)
    (exp.log_dir(0) / "COMPLETE").touch()
    assert exp.is_complete(0)


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_every_task_builds_main_argv(name):
    exp = EXPERIMENTS[name]
    for task_id in range(exp.num_tasks):
        argv = grid._main_argv(exp, task_id)
        assert argv[0] == "main.py"
        assert argv[argv.index("--log-dir") + 1] == str(exp.log_dir(task_id))


# --------------------------------------------------------------------------- submit command


def test_submit_command_uses_cluv():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["classic_grid"]
    label = exp.configs[0].label
    argv = _submission_command(exp, label, [0, 3, 7], cluster="first")

    assert argv[:3] == ["cluv", "submit", "first"]
    # run.sbatch reads the experiment name from its first argument.
    assert argv[-2:] == ["--", exp.name]
    flags = argv[3:-2]
    # No positional job script: cluv uses [tool.cluv] job_script_path.
    assert all(f.startswith("--") for f in flags), flags
    assert f"--job-name={grid.job_name(exp, label)}" in flags
    assert f"--time={exp.time_limit}" in flags
    # classic_grid uses each cluster's default memory, so no CLI memory request.
    assert not any(f.startswith("--mem") for f in flags)
    assert "--array=0,3,7" in flags
    assert "--parsable" in flags
    assert "--no-fetch-results" in flags
    # Accounts, GPUs and the environment come from [tool.cluv] config, not the CLI.
    for banned in ("--account", "--export", "--gres", "--gpus", "--vram"):
        assert not any(f.startswith(banned) for f in flags), banned


def test_submit_command_passes_explicit_memory():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["classic_plan_every_cheap_model_long"]
    assert exp.mem_per_cpu == "128G"
    argv = _submission_command(exp, exp.configs[0].label, [0], cluster="first")
    assert "--mem-per-cpu=128G" in argv


def test_submit_command_can_pin_a_cluster():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["classic_grid"]
    argv = _submission_command(exp, exp.configs[0].label, [1], cluster="vulcan")
    assert argv[:3] == ["cluv", "submit", "vulcan"]


# --------------------------------------------------------------------------- queue detection


def _fake_run(stdout: str, calls: list):
    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return run


def test_active_task_ids_empty_when_queue_unreachable(monkeypatch):
    def boom(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(queue.subprocess, "run", boom)
    assert queue.active_task_ids("classic_grid") == set()


def test_active_task_ids_across_clusters(monkeypatch):
    stdout = (
        "vulcan: classic_grid 123_4\n"
        "fir: classic_grid 999_4\n"  # same task racing on two clusters
        "vulcan: other_exp 555_7\n"  # a different job name
        "tamia: classic_grid 124_5\n"
        "vulcan: classic_grid 130_[8-9]\n"  # never expected with -r; must not crash
    )
    calls: list = []
    monkeypatch.setattr(queue.subprocess, "run", _fake_run(stdout, calls))

    assert queue.active_task_ids("classic_grid") == {4, 5}
    cmd = calls[0]
    assert cmd[:2] == ["cluv", "sh"]
    # -r expands pending arrays to one line per task; without it, pending tasks show as
    # 130_[8-9] and get resubmitted.
    assert "-r" in " ".join(cmd[2:]).split()


# --------------------------------------------------------------------------- cluv config


def test_gpu_request_is_generic():
    assert "gres" not in CLUV["sbatch_args"]
    for name, cluster in CLUV.get("clusters", {}).items():
        assert "gres" not in cluster.get("sbatch_args", {}) or name == "mila", name


def test_every_cluster_requests_one_gpu():
    # No default GPU request, so a cluster without its own would run jobs on CPU.
    assert "gpus" not in CLUV["sbatch_args"]
    assert "mem-per-cpu" not in CLUV["sbatch_args"]
    for name, cluster in CLUV["clusters"].items():
        args = cluster.get("sbatch_args", {})
        if name.startswith("trillium"):
            assert args.get("gpus-per-node") == "1", name
            assert not any(k.startswith("mem") or k == "gpus" for k in args), name
        else:
            assert args.get("gpus") == "1", name


def test_run_sbatch_has_no_sbatch_directives():
    assert "#SBATCH" not in RUN_SBATCH.read_text()


def test_results_symlink_is_runs():
    assert CLUV["results_symlink"] == "runs"
    assert CLUV["results_path"].endswith("model-uncertainty-exploration/runs")


def test_slurm_log_paths_are_cluster_neutral():
    for key in ("output", "error"):
        path = CLUV["sbatch_args"][key]
        assert not path.startswith("/"), path
        assert path.startswith("runs/slurm/"), path


def test_default_job_script_is_run_sbatch():
    assert CLUV["job_script_path"] == "slurm/run.sbatch"

def test_project_dirs_name_this_project():
    for name, cluster in CLUV.get("clusters", {}).items():
        project_dir = cluster.get("project_dir", "")
        assert "repos/cluv" not in project_dir, name


# --------------------------------------------------------------------------- run.sbatch

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def fake_cluster(tmp_path):
    """A cluv-style project checkout plus fake uv/python, enough to run run.sbatch."""
    project = tmp_path / "project"
    scratch_runs = tmp_path / "scratch" / "runs"
    tmpdir = tmp_path / "slurm_tmpdir"
    bin_dir = tmp_path / "bin"
    for d in (project, scratch_runs, tmpdir, bin_dir):
        d.mkdir(parents=True)

    def git(*args):
        subprocess.run(
            ["git", "-C", str(project), *args], check=True, capture_output=True
        )

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (project / "VERSION").write_text("old\n")
    git("add", "VERSION")
    git("commit", "-qm", "old")
    old_commit = subprocess.run(
        ["git", "-C", str(project), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (project / "VERSION").write_text("new\n")
    git("commit", "-qam", "new")

    (project / "runs").symlink_to(scratch_runs)
    (project / ".venv" / "bin").mkdir(parents=True)
    # Fake interpreter: answers prepare_task with MAIN_ARGS, then records where main ran.
    _executable(
        project / ".venv" / "bin" / "python",
        "#!/bin/bash\n"
        'if [[ "$1" == "-m" ]]; then\n'
        "  echo \"MAIN_ARGS='main.py --exp $3 --task $4'\"\n"
        "else\n"
        '  { echo "args=$*"; echo "pwd=$PWD"; echo "version=$(cat VERSION)";\n'
        '    echo "runs=$(readlink runs)"; } > "$RESULT_FILE"\n'
        "fi\n",
    )
    _executable(bin_dir / "uv", '#!/bin/bash\necho "uv $*" >> "$UV_LOG"\n')

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "SLURM_SUBMIT_DIR": str(project),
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


@needs_git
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


@needs_git
@pytest.mark.parametrize(
    "unset, message",
    [
        ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_ID"),
        ("SLURM_TMPDIR", "SLURM_TMPDIR"),
        ("GIT_COMMIT", "GIT_COMMIT"),
    ],
)
def test_run_sbatch_requires_slurm_and_cluv_env(fake_cluster, unset, message):
    env = dict(fake_cluster["env"])
    del env[unset]
    proc = _run_sbatch(env, "classic_grid")
    assert proc.returncode != 0
    assert message in proc.stderr + proc.stdout
    assert not fake_cluster["result"].exists()


@needs_git
def test_run_sbatch_requires_experiment(fake_cluster):
    proc = _run_sbatch(fake_cluster["env"])
    assert proc.returncode != 0
    assert "EXPERIMENT" in proc.stderr
    assert not fake_cluster["result"].exists()


@needs_git
def test_run_sbatch_refuses_real_runs_directory(fake_cluster):
    runs = fake_cluster["project"] / "runs"
    runs.unlink()
    runs.mkdir()
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    assert proc.returncode != 0
    assert "runs symlink" in proc.stdout
    assert not fake_cluster["result"].exists()


@needs_git
def test_run_sbatch_requires_venv(fake_cluster):
    shutil.rmtree(fake_cluster["project"] / ".venv")
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    assert proc.returncode != 0
    assert "cluv sync" in proc.stdout
    assert not fake_cluster["result"].exists()
