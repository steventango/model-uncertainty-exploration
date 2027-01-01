import chex
import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents import OpaxAgent
from config import OpaxConfig
from environments import make_state_reconstruction_wrapper

TINY = {"num_ensembles": 2, "hidden_dim": 8, "model_batch_size": 16}
SIZE = 40


def _update(agent, state, train_steps, seed):
    rng = np.random.default_rng(0)
    obs, next_obs = rng.normal(size=(2, SIZE, agent.obs_dim)).astype(np.float32)
    action = rng.uniform(-2.0, 2.0, (SIZE, 1)).astype(np.float32)
    state, _ = agent._update_one(
        state,
        jnp.asarray(obs),
        jnp.asarray(action),
        jnp.asarray(next_obs),
        jnp.asarray(SIZE),
        jnp.asarray(train_steps),
        jax.random.key(seed),
    )
    return state


@pytest.mark.parametrize("reset_model", [True, False])
def test_update_starts_from_initial_or_last_params(reset_model):
    env, params = gymnax.make("Pendulum-v1")
    env = make_state_reconstruction_wrapper(env, "Pendulum-v1")
    batched = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), params)
    config = OpaxConfig(**TINY, reset_model=reset_model)
    agent = OpaxAgent(config, env, batched, 3, [])

    initial = agent.initialize_model(jax.random.key(0))
    trained = _update(agent, initial, train_steps=2, seed=1)
    with pytest.raises(AssertionError):
        chex.assert_trees_all_close(trained.model_params, initial.model_params)

    # Zero gradient steps exposes the parameters the second update starts from.
    start = _update(agent, trained, train_steps=0, seed=2)
    expected = initial if reset_model else trained
    chex.assert_trees_all_equal(start.model_params, expected.model_params)
    chex.assert_trees_all_equal(start.initial_model_params, initial.model_params)
