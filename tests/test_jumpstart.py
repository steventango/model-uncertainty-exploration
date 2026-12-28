"""--offline-dataset: prefill the buffer and update before the first rollout."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, PPOConfig
from model_env import data_obs_bounds
from offline_data import load_jumpstart_transitions

TINY_PPO = PPOConfig(
    num_envs=4,
    num_steps=10,
    total_timesteps=80,
    num_minibatches=2,
    update_epochs=1,
    hidden_dim=16,
)
TINY_ENN = ENNConfig(update_steps=10, hidden_dim=16)


def _write_d4rl(path, n=300, obs_dim=3, act_dim=1, ep_len=100):
    """A raw D4RL-format hdf5 file with Pendulum-v1's shapes; every episode times
    out after ``ep_len`` steps with reward 1 per step."""
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(n, obs_dim)).astype(np.float32)
    with h5py.File(path, "w") as h:
        h["observations"] = obs
        h["next_observations"] = obs + 0.1
        h["actions"] = rng.uniform(-2, 2, (n, act_dim)).astype(np.float32)
        h["rewards"] = np.ones(n, np.float32)
        h["terminals"] = np.zeros(n, bool)
        h["timeouts"] = np.arange(n) % ep_len == ep_len - 1
    return str(path)


def test_load_d4rl_by_name(monkeypatch, tmp_path):
    _write_d4rl(tmp_path / "pendulum_medium_replay-v2.hdf5")
    monkeypatch.setenv("D4RL_DATA_DIR", str(tmp_path))
    offline, behaviour_return = load_jumpstart_transitions(
        "d4rl:pendulum-medium-replay-v2"
    )
    assert offline.obs.shape == (300, 3)
    assert offline.action.shape == (300, 1)
    np.testing.assert_allclose(offline.info["final_observation"], offline.obs + 0.1)
    assert int(offline.truncated.sum()) == 3
    assert behaviour_return == 100.0


def test_prefill_writes_rows_for_every_seed(tmp_path):
    offline, _ = load_jumpstart_transitions(
        _write_d4rl(tmp_path / "d.hdf5", n=5, ep_len=5)
    )
    B, M = 2, 8
    buffer = jax.tree.map(
        lambda x: jnp.zeros((B, M) + x.shape[1:], x.dtype),
        offline._replace(info={**offline.info, "returned_episode": offline.terminated}),
    )
    out = main.prefill(buffer, offline)
    for b in range(B):
        np.testing.assert_array_equal(out.obs[b, :5], offline.obs)
        np.testing.assert_array_equal(
            out.info["final_observation"][b, :5], offline.info["final_observation"]
        )
        np.testing.assert_array_equal(out.truncated[b, :5], offline.truncated)
        np.testing.assert_array_equal(out.action[b, :5], offline.action)
    assert not out.obs[:, 5:].any()
    assert "returned_episode" in out.info
    with pytest.raises(ValueError, match="exceeds buffer"):
        main.prefill(jax.tree.map(lambda x: x[:, :4], buffer), offline)


def test_data_obs_bounds_ignores_unfilled_rows():
    obs = jnp.array([[[0.0, 5.0], [2.0, -1.0], [100.0, 100.0]]])  # (B=1, N=3, 2)
    low, high = data_obs_bounds(obs, 2)
    np.testing.assert_array_equal(low, [[0.0, -1.0]])
    np.testing.assert_array_equal(high, [[2.0, 5.0]])


def _scalars(seed_dir):
    ea = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: [(e.step, e.value) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}


def test_jumpstart_pendulum(tmp_path):
    args = Args(
        env="Pendulum-v1",
        num_seeds=2,
        max_steps=400,
        offline_dataset=_write_d4rl(tmp_path / "pendulum.hdf5"),
        clip_obs_to_data=True,
        log_dir=str(tmp_path / "run"),
        ppo=TINY_PPO,
        model=TINY_ENN,
    )
    main.main(args)
    assert (tmp_path / "run" / "COMPLETE").exists()
    for seed in (0, 1):
        scalars = _scalars(tmp_path / "run" / f"seed_{seed}")
        # Update 0 is on the offline data alone, before any real step.
        assert [s for s, _ in scalars["time/model_train_s"]] == [0, 200, 400]
        # Steps count real-env steps, not buffer rows.
        assert [s for s, _ in scalars["eval/mean_return"]] == [0, 200, 400]
        assert all(np.isfinite(v) for _, v in scalars["eval/mean_return"])


def test_jumpstart_rejects_mismatched_shapes(tmp_path):
    args = Args(
        env="Pendulum-v1",
        max_steps=200,
        offline_dataset=_write_d4rl(tmp_path / "other.hdf5", obs_dim=4),
        log_dir=str(tmp_path / "run"),
        ppo=TINY_PPO,
        model=TINY_ENN,
    )
    with pytest.raises(ValueError, match="do not match"):
        main.main(args)


def test_jumpstart_rejects_on_policy_agent():
    class OnPolicy:
        on_policy = True

    with pytest.raises(ValueError, match="learns from the replay buffer"):
        main.run_online(OnPolicy(), *[None] * 9, offline=object())


def test_jumpstart_arg_validation():
    with pytest.raises(ValueError, match="jumpstarts an online run"):
        Args(offline_dataset="x", offline=True)
