from types import SimpleNamespace
from typing import Any

import gymnax
import jax
import jax.numpy as jnp
import pytest

from evaluation import evaluate_policy
from model_env import ModelEnvironment, reset_weights


class _StubModel:
    def sample_index(self, key: jax.Array, n: int) -> jax.Array:
        return jax.random.normal(key, (n, 2))


@pytest.mark.parametrize("source", ["buffer", "init"])
def test_reset_weights_empty_buffer_is_finite_and_normalized(source):
    n = 6
    terminated = jnp.zeros((n,), dtype=jnp.bool_)
    truncated = jnp.zeros((n,), dtype=jnp.bool_)

    w = reset_weights(terminated, truncated, 0, source)
    assert w.shape == (n,)
    assert bool(jnp.all(jnp.isfinite(w)))
    assert bool(jnp.all(w >= 0.0))
    assert jnp.allclose(w.sum(axis=-1), 1.0)

    idx = jax.random.choice(jax.random.key(0), n, p=w)
    assert 0 <= int(idx) < n


@pytest.mark.parametrize("source", ["buffer", "init"])
def test_reset_weights_batched_mixed_empty_and_filled(source):
    n = 5
    terminated = jnp.array(
        [
            [False, False, False, False, False],
            [False, True, False, False, False],
        ]
    )
    truncated = jnp.zeros_like(terminated)
    counts = jnp.array([[0], [3]])

    w = reset_weights(terminated, truncated, counts, source)
    assert w.shape == (2, n)
    assert bool(jnp.all(jnp.isfinite(w)))
    assert jnp.allclose(w.sum(axis=-1), jnp.ones((2,)))


def test_reset_weights_distributions_and_invalid_source():
    terminated = jnp.array([False, True, False, False, False])
    truncated = jnp.array([False, False, False, True, False])

    w_buf = reset_weights(terminated, truncated, 3, "buffer")
    assert jnp.allclose(w_buf, jnp.array([1 / 3, 1 / 3, 1 / 3, 0.0, 0.0]))

    w_init = reset_weights(terminated, truncated, 5, "init")
    assert jnp.allclose(w_init, jnp.array([1 / 3, 0.0, 1 / 3, 0.0, 1 / 3]))

    invalid_source: Any = "env"
    with pytest.raises(ValueError, match="buffer.*init"):
        reset_weights(terminated, truncated, 3, invalid_source)


@pytest.mark.parametrize("reset_source", ["buffer", "init"])
def test_reset_env_missing_init_buffers_raises_value_error(reset_source):
    env, env_params = gymnax.make("CartPole-v1")
    obs_dim = env.observation_space(env_params).shape[0]
    batched_env_params = jax.tree_util.tree_map(lambda x: jnp.asarray([x]), env_params)
    model_env = ModelEnvironment(env, batched_env_params, reset_source=reset_source)
    params = model_env.default_params.unbatched().replace(model=_StubModel())

    with pytest.raises(ValueError, match="init_obs.*init_weights"):
        model_env.reset_env(jax.random.key(1), params)

    init_obs = jnp.zeros((4, obs_dim))
    weights = reset_weights(
        jnp.zeros((4,), dtype=jnp.bool_),
        jnp.zeros((4,), dtype=jnp.bool_),
        0,
        reset_source,
    )
    obs, state = model_env.reset_env(
        jax.random.key(1),
        params.replace(init_obs=init_obs, init_weights=weights),
    )
    assert obs.shape == (obs_dim,)
    assert state.obs.shape == (obs_dim,)


def test_evaluate_policy_no_completed_episodes_returns_finite_zero():
    class _DummyEnv:
        def reset(self, reset_rng, env_params):
            n = reset_rng.shape[0]
            return jnp.zeros((n, 2)), jnp.zeros((n,))

    def _rollout_fn(runner_state):
        traj = SimpleNamespace(
            info={
                "returned_episode": jnp.zeros((5, 3), dtype=jnp.bool_),
                "returned_episode_returns": jnp.ones((5, 3), dtype=jnp.float32),
            }
        )
        return runner_state, traj

    mean_ret = evaluate_policy(
        {"NUM_ENVS": 3},
        _DummyEnv(),
        None,
        _rollout_fn,
        None,
        jax.random.key(0),
    )
    assert bool(jnp.isfinite(mean_ret))
    assert float(mean_ret) == 0.0
