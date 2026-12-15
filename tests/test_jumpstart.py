"""--offline-dataset: prefill the buffer and update before the first rollout."""

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, PPOConfig
from model_env import data_obs_bounds
from ppo import Transition

TINY_PPO = PPOConfig(
    num_envs=4,
    num_steps=10,
    total_timesteps=80,
    num_minibatches=2,
    update_epochs=1,
    hidden_dim=16,
)
TINY_ENN = ENNConfig(update_steps=10, hidden_dim=16)


def _fake_minari(n=300, obs_dim=3, act_dim=1, ep_len=100):
    """Stand-in for load_minari_transitions with Pendulum-v1's spaces."""
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(n, obs_dim)), jnp.float32)
    next_obs = obs + 0.1
    action = jnp.asarray(rng.uniform(-2, 2, (n, act_dim)), jnp.float32)
    reward = jnp.asarray(rng.normal(size=n), jnp.float32)
    truncated = jnp.asarray(np.arange(n) % ep_len == ep_len - 1)
    zeros = jnp.zeros(n)
    transitions = Transition(
        terminated=jnp.zeros(n, bool),
        truncated=truncated,
        action=action,
        value=zeros,
        next_value=zeros,
        reward=reward,
        log_prob=zeros,
        obs=obs,
        info={"final_observation": next_obs},
        raw_obs=obs,
        raw_action=action,
        raw_reward=reward,
    )
    obs_space = gymnasium.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
    act_space = gymnasium.spaces.Box(-2.0, 2.0, (act_dim,), np.float32)
    return transitions, obs_space, act_space, -123.0


def test_prefill_writes_rows_for_every_seed():
    offline, *_ = _fake_minari(n=5)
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


@pytest.mark.parametrize(
    "pessimism",
    [{}, {"eval_beta": -1.0, "eval_bc_coef": 0.5}],
    ids=["plain", "pessimistic"],
)
def test_jumpstart_pendulum(monkeypatch, tmp_path, pessimism):
    monkeypatch.setattr(main, "load_minari_transitions", lambda _: _fake_minari())
    args = Args(
        env="Pendulum-v1",
        num_seeds=2,
        max_steps=400,
        offline_dataset="fake/pendulum-v0",
        clip_obs_to_data=True,
        **pessimism,
        log_dir=str(tmp_path),
        ppo=TINY_PPO,
        model=TINY_ENN,
    )
    main.main(args)
    assert (tmp_path / "COMPLETE").exists()
    for seed in (0, 1):
        scalars = _scalars(tmp_path / f"seed_{seed}")
        # Update 0 is on the offline data alone, before any real step.
        assert [s for s, _ in scalars["time/model_train_s"]] == [0, 200, 400]
        # Steps count real-env steps, not buffer rows.
        assert [s for s, _ in scalars["eval/mean_return"]] == [0, 200, 400]
        assert all(np.isfinite(v) for _, v in scalars["eval/mean_return"])


def test_jumpstart_rejects_mismatched_spaces(monkeypatch, tmp_path):
    monkeypatch.setattr(
        main, "load_minari_transitions", lambda _: _fake_minari(obs_dim=4)
    )
    args = Args(
        env="Pendulum-v1",
        max_steps=200,
        offline_dataset="fake/other-v0",
        log_dir=str(tmp_path),
        ppo=TINY_PPO,
        model=TINY_ENN,
    )
    with pytest.raises(ValueError, match="do not match"):
        main.main(args)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"offline": True}, "jumpstarts an online run"),
        ({"model_free": True}, "model-based"),
    ],
)
def test_jumpstart_arg_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Args(offline_dataset="x", **kwargs)


def test_halt_reward_needs_threshold():
    with pytest.raises(ValueError, match="needs --uncertainty-threshold"):
        Args(halt_reward=-200.0)


@pytest.mark.parametrize("halt_reward", [None, -200.0])
def test_uncertainty_threshold_truncates_or_halts(halt_reward):
    import gymnax

    from model_env import ModelEnvironment, ModelEnvState

    env, env_params = gymnax.make("Pendulum-v1")
    env_params = jax.tree.map(lambda x: jnp.asarray(x)[None], env_params)  # (B=1,)
    me = ModelEnvironment(
        env, env_params, uncertainty_threshold=1.0, halt_reward=halt_reward
    )
    state = ModelEnvState(
        obs=jnp.zeros(3),
        terminated=jnp.array(False),
        time=0,
        z=jnp.zeros((1, 1)),
        last_action=jnp.zeros(1),
    )
    me.reset_env = lambda key, params: (state.obs, state)
    for u, unknown in ((0.5, False), (2.0, True)):
        me.step_env = lambda key, s, a, p, u=u: (
            s.obs,
            s,
            jnp.array(1.0),
            jnp.array(False),
            {"uncertainty": jnp.array(u)},
        )
        _, _, r, term, trunc, _ = me.step(
            jax.random.key(0), state, jnp.zeros(1), me.default_params
        )
        halted = unknown and halt_reward is not None
        assert bool(term) == halted
        assert bool(trunc) == (unknown and halt_reward is None)
        assert float(r) == (halt_reward if halted else 1.0)
