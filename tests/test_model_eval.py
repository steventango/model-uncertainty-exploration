"""--model-eval: cross-run world-model metrics on held-out, coverage, rollout and
online transitions."""

import math
import os

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, ModelEvalConfig, PPOConfig, SACConfig
from environments.d4rl_remote import _DEFAULT_PYTHON, PYTHON_ENV_VAR, make_d4rl_env
from model_eval import auroc, load_heldout, make_true_step, spearman
from offline_data import load_jumpstart_transitions


def _write_coverage(cov_dir, env="Pendulum-v1", n=300):
    """A D4RL-format file of one-step episodes with Pendulum-v1's shapes."""
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(n, 3)).astype(np.float32)
    os.makedirs(cov_dir, exist_ok=True)
    path = os.path.join(cov_dir, f"{env}.hdf5")
    with h5py.File(path, "w") as h:
        h["observations"] = obs
        h["next_observations"] = obs + 0.1 * np.tanh(obs)
        h["actions"] = rng.uniform(-2, 2, (n, 1)).astype(np.float32)
        h["rewards"] = -np.ones(n, np.float32)
        h["terminals"] = np.zeros(n, bool)
        h["timeouts"] = np.ones(n, bool)
    return path


def test_spearman_and_auroc():
    x = jnp.arange(10.0)
    assert float(spearman(x, x**3)) == pytest.approx(1.0)
    assert float(spearman(x, -x)) == pytest.approx(-1.0)
    top = x >= 7
    assert float(auroc(x, top)) == pytest.approx(1.0)
    assert float(auroc(-x, top)) == pytest.approx(0.0)


def test_jumpstart_drops_exactly_the_heldout_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_EVAL_COVERAGE_DIR", str(tmp_path))
    path = _write_coverage(tmp_path)
    ((obs, _, _),) = load_heldout("Pendulum-v1", 50).values()
    offline, _ = load_jumpstart_transitions(path, exclude_heldout=50)
    assert obs.shape == (50, 3) and offline.obs.shape == (250, 3)
    with h5py.File(path) as h:
        everything = h["observations"][:]
    rows = lambda a: sorted(map(tuple, np.asarray(a).tolist()))
    assert rows(np.concatenate([obs, offline.obs])) == rows(everything)


def _scalars(seed_dir):
    acc = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0})
    acc.Reload()
    return {t: {e.step: e.value for e in acc.Scalars(t)} for t in acc.Tags()["scalars"]}


@pytest.mark.parametrize("solver", ["mbpo", "ppo"])
def test_model_eval_logs_coverage_and_online_sets(monkeypatch, tmp_path, solver):
    monkeypatch.setenv("MODEL_EVAL_COVERAGE_DIR", str(tmp_path / "cov"))
    _write_coverage(tmp_path / "cov")
    main.main(
        Args(
            env="Pendulum-v1",
            solver=solver,
            max_steps=400,
            offline_dataset="coverage:",
            model_eval=ModelEvalConfig(enabled=True, every=400, heldout=64, samples=8),
            log_dir=str(tmp_path / "run"),
            sac=SACConfig(
                rollouts_per_step=4,
                updates_per_step=1,
                rollout_freq=200,
                offline_env_steps=200,
            ),
            ppo=PPOConfig(
                num_envs=4,
                num_steps=10,
                total_timesteps=80,
                num_minibatches=2,
                update_epochs=1,
                hidden_dim=16,
            ),
            model=ENNConfig(update_steps=10, hidden_dim=16),
        )
    )
    scalars = _scalars(tmp_path / "run" / "seed_0")
    # The jumpstart update (step 0) and the update that crosses step 400.
    assert sorted(scalars["model_eval/coverage/mse"]) == [0, 400]
    assert sorted(scalars["model_eval/online/mse"]) == [400]  # no rollout at step 0
    for k, v in scalars.items():
        if k.startswith("model_eval/"):
            assert all(math.isfinite(x) for x in v.values()), k
    assert -1 <= scalars["model_eval/coverage/spearman_eig_err"][400] <= 1
    assert 0 <= scalars["model_eval/online/auroc_eig_top10"][400] <= 1
    assert not any(k.startswith("model_eval/rollout") for k in scalars)  # no engine


@pytest.mark.skipif(
    not os.path.exists(os.environ.get(PYTHON_ENV_VAR, _DEFAULT_PYTHON)),
    reason="no mujoco-py 2.1.0 python (scripts/setup_d4rl_mujoco_py.sh)",
)
@pytest.mark.parametrize(
    "env_name, filename",
    [
        ("D4RL-HalfCheetah", "halfcheetah_medium-v2.hdf5"),
        ("D4RL-Walker2d", "walker2d_medium-v2.hdf5"),
        ("D4RL-Hopper", "hopper_medium_replay-v2.hdf5"),
    ],
)
def test_true_step_reproduces_recorded_rows(env_name, filename):
    data_dir = os.path.expanduser(os.environ.get("D4RL_DATA_DIR", "~/data/d4rl_raw"))
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    with h5py.File(path) as h:
        idx = np.sort(
            np.random.default_rng(0).choice(len(h["rewards"]), 256, replace=False)
        )
        obs, act, nxt, rew, term = (
            h[k][:][idx]
            for k in (
                "observations",
                "actions",
                "next_observations",
                "rewards",
                "terminals",
            )
        )
    env = make_d4rl_env(env_name)
    # Walker2d/Hopper obs clip qvel to +-10: those rows do not pin down the state.
    exact = (np.abs(obs[:, env.nq - 1 :]) < 10).all(1)
    p_nxt, p_rew, p_term = jax.jit(make_true_step(env))(obs[exact], act[exact])
    err = np.abs(np.asarray(p_nxt) - nxt[exact]).max(1)
    assert np.median(err) < 1e-5 and err.max() < 1e-3, (np.median(err), err.max())
    np.testing.assert_allclose(p_rew, rew[exact], atol=1e-4)
    np.testing.assert_array_equal(p_term, term[exact])
