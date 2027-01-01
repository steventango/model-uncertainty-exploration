import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents import OpaxAgent
from config import OpaxConfig
from environments import make_state_reconstruction_wrapper

TINY = {"num_ensembles": 2, "hidden_dim": 8, "model_batch_size": 16}
SIZE, CAPACITY = 40, 60


def _updated_props(env_name, action, **config):
    """Model props after one update on SIZE filled rows of a CAPACITY-row buffer."""
    env, params = gymnax.make(env_name)
    env = make_state_reconstruction_wrapper(env, env_name)
    obs_dim = env.observation_space(params).shape[0]
    batched = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), params)
    agent = OpaxAgent(OpaxConfig(**TINY, **config), env, batched, obs_dim, [])
    obs, next_obs = np.random.default_rng(0).normal(size=(2, CAPACITY, obs_dim))
    state, _ = agent._update_one(
        agent.initialize_model(jax.random.key(0)),
        jnp.asarray(obs, jnp.float32),
        jnp.asarray(action),
        jnp.asarray(next_obs, jnp.float32),
        jnp.asarray(SIZE),
        jnp.asarray(2),
        jax.random.key(1),
    )
    return state.model_props


def _torques():
    action = np.random.default_rng(1).uniform(-0.5, 1.0, (CAPACITY, 1))
    action[SIZE:] = 2.0  # unfilled rows must not count
    return action.astype(np.float32)


def test_box_actions_use_buffer_mean_std():
    action = _torques()
    props = _updated_props("Pendulum-v1", action)
    unit = action[:SIZE] / 2.0  # model space: torque in [-2, 2] -> [-1, 1]
    np.testing.assert_allclose(props.bias_act, unit.mean(0), atol=1e-6)
    np.testing.assert_allclose(props.scale_act, unit.std(0), rtol=1e-5)


@pytest.mark.parametrize(
    ("env_name", "action", "config"),
    [
        ("CartPole-v1", np.ones((CAPACITY, 1), np.int32), {}),
        ("Pendulum-v1", _torques(), {"normalize": False}),
    ],
    ids=["discrete", "normalize-off"],
)
def test_actions_stay_identity(env_name, action, config):
    props = _updated_props(env_name, action, **config)
    np.testing.assert_array_equal(props.bias_act, 0.0)
    np.testing.assert_array_equal(props.scale_act, 1.0)
