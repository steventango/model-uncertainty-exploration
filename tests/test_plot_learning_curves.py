import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_learning_curves.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("plot_learning_curves", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_help_exits_zero_and_matches_smooth_default():
    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--smooth" in result.stdout
    assert "default: none" in result.stdout
    assert "default: ema" not in result.stdout


@pytest.mark.parametrize("func", ["nanmean", np.nanmean])
def test_jax_bootstrap_nanmean_ignores_nans(func):
    mod = _load_script_module()
    data = np.array([1.0, 2.0, np.nan, 4.0], dtype=np.float32)
    samples = mod._jax_bootstrap(data, n_boot=200, func=func)
    assert samples.shape == (200,)
    assert np.any(np.isfinite(samples))
    # With 1 NaN out of 4 elements, P(all 4 draws are NaN) = (1/4)^4 = 1/256;
    # the finite resamples must lie strictly within [1.0, 4.0].
    finite = samples[np.isfinite(samples)]
    assert len(finite) > 180
    assert np.all((finite >= 1.0) & (finite <= 4.0))


def test_plot_time_tags_use_seconds_suffix():
    mod = _load_script_module()
    time_tags = [tag for tag in mod.PLOTS if tag.startswith("time/")]
    assert time_tags, "expected at least one time/* plot tag"
    bad_plot_tags = [tag for tag in time_tags if not tag.endswith("_s")]
    assert not bad_plot_tags, (
        f"time/* plot tags must end with '_s' to match logged tags: {bad_plot_tags}"
    )

    logged_time_tags: set[str] = set()
    for rel in ("main.py", "agents/model_based.py", "agents/model_free.py"):
        text = (REPO_ROOT / rel).read_text()
        logged_time_tags.update(re.findall(r'"(time/[a-z0-9_{}.]+)"', text))
    assert logged_time_tags
    bad_logged = [tag for tag in logged_time_tags if not tag.endswith("_s")]
    assert not bad_logged, f"logged time/* tags must end with '_s': {bad_logged}"
    assert "time/model_train_s" in mod.PLOTS


def test_missing_metrics_raises_runtime_error_not_type_error(
    monkeypatch, tmp_path, capsys
):
    mod = _load_script_module()
    merged = pd.DataFrame(
        [
            {
                "env": "Pendulum-v1",
                "variant": "exploit/mean/std",
                "seed": 0,
                "tag": "validation/dynamics_mae",
                "dataset_size": 100,
                "value": 0.5,
            }
        ]
    )
    monkeypatch.setattr(mod, "load_all_scalar_data", lambda *a, **kw: (merged, []))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--root",
            str(tmp_path),
            "--metrics",
            "eval/mean_return",
        ],
    )
    with pytest.raises(RuntimeError, match="none of the requested metrics"):
        mod.main()


def test_skipped_summary_printed_once_across_multiple_metrics(
    monkeypatch, tmp_path, capsys
):
    mod = _load_script_module()
    merged = pd.DataFrame(
        [
            {
                "env": "Pendulum-v1",
                "variant": "exploit/mean/std",
                "seed": 0,
                "tag": "eval/mean_return",
                "dataset_size": 100,
                "value": -100.0,
            },
            {
                "env": "Pendulum-v1",
                "variant": "exploit/mean/std",
                "seed": 0,
                "tag": "validation/dynamics_mae",
                "dataset_size": 100,
                "value": 0.5,
            },
        ]
    )
    monkeypatch.setattr(
        mod,
        "load_all_scalar_data",
        lambda *a, **kw: (merged, ["task_0/seed_1: missing events file"]),
    )
    monkeypatch.setattr(mod, "plot_learning_curves", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT_PATH),
            "--root",
            str(tmp_path),
            "--metrics",
            "eval/mean_return",
            "validation/dynamics_mae",
        ],
    )
    mod.main()
    stdout = capsys.readouterr().out
    assert stdout.count("Skipped 1 run(s):") == 1
