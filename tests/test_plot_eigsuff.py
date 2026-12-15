"""scripts/plot_eigsuff.py and plot_eigsuff_grid.py on a tiny fake runs/ dir."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from logger import ExperimentLogger

REPO_ROOT = Path(__file__).resolve().parent.parent
HC_LO, HC_HI = -280.178953, 12135.0  # D4RL HalfCheetah random / expert returns


def _task(runs, exp, config, scalars, seeds=2):
    task = runs / exp / "task_0000"
    task.mkdir(parents=True)
    (task / "config.json").write_text(json.dumps(config))
    for seed in range(seeds):
        logger = ExperimentLogger(str(task / f"seed_{seed}"))
        for tag, points in scalars.items():
            for step, value in points:
                logger.log_scalar(tag, value, step)
        logger.close()


def test_plots_and_summary_from_fake_runs(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "out"
    score30 = HC_LO + 0.3 * (HC_HI - HC_LO)  # normalized score 30
    hc = {"env": "D4RL-HalfCheetah", "model": "enn"}
    mbpo = {
        "eval/mean_return": [(0, HC_LO), (5000, score30), (10000, score30)],
        "model_return/eval": [(5000, score30), (10000, score30)],
        "model_eval/online/mse": [(5000, 0.5), (10000, 0.2)],
        "model_eval/coverage/mse": [(5000, 0.4), (10000, 0.3)],
        "probe/real_return/k0": [(25000, HC_LO)],
        "probe/real_return/k3": [(25000, score30)],
    }
    _task(runs, "eigsuff_d4rl_mbpo", {**hc, "label": "mbpo_R_scratch"}, mbpo)
    _task(runs, "eigsuff_d4rl_mbpo_nd", {**hc, "label": "mbpo_R_scratch"}, mbpo)
    ppo = {"eval/mean_return": [(0, HC_LO)], "ppo/eval_return": [(0, 1.0), (10, 2.0)]}
    _task(runs, "eigsuff_d4rl_ppo", {**hc, "label": "ppo_R_scratch"}, ppo)
    o2o = {"env": "D4RL-HalfCheetah", "algo": "sac", "dataset": None}
    _task(runs, "eigsuff_o2o", o2o, {"eval/mean_return": [(0, HC_LO)]})

    for script in ("plot_eigsuff.py", "plot_eigsuff_grid.py"):
        subprocess.run(
            [sys.executable, REPO_ROOT / "scripts" / script, "--runs", runs]
            + ["--out", out],
            check=True,
        )

    with open(out / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    arms = sorted((r["solver"], r["arm"], r["data"]) for r in rows)
    assert arms == [
        ("mbpo", "R", "scratch"),
        ("mbpo", "R", "scratch"),
        ("o2o", "sac", "scratch"),
        ("ppo", "R", "scratch"),
    ]
    mbpo_row = next(r for r in rows if r["solver"] == "mbpo")
    assert float(mbpo_row["final_real"]) == 30.0
    assert float(mbpo_row["probe_gain_real"]) == 30.0
    for name in ("eval", "model", "modelerr", "probe", "ppoinner"):
        assert (out / f"{name}_D4RL-HalfCheetah.png").is_file()
    assert (out / "grid.png").is_file() and (out / "grid.pdf").is_file()
