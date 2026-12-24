"""eval/mean_return: the headline metric, on an env whose true value is known."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx, struct
from gymnax.environments import spaces

from evaluation import make_batched_evaluate_policy
from ppo import make_train_state
from wrappers import LogWrapper, VecEnv

HORIZON = 50
SHORT = 5


@struct.dataclass
class State:
    t: jnp.ndarray
    length: jnp.ndarray


class RandomLengthEnv:
    """Reward 1 per step. Each episode lasts SHORT steps with probability p_short,
    else the full HORIZON, whatever the policy does."""

    def reset(self, key, params):
        short = jax.random.bernoulli(key, params["p_short"])
        length = jnp.where(short, SHORT, HORIZON)
        return jnp.zeros(1), State(jnp.zeros((), int), length)

    def step(self, key, state, action, params):
        t = state.t + 1
        terminated = (t >= state.length) & (state.length < HORIZON)
        truncated = t >= HORIZON
        obs, reset_state = self.reset(key, params)
        next_state = jax.tree.map(
            lambda r, s: jnp.where(terminated | truncated, r, s),
            reset_state,
            State(t, state.length),
        )
        info = {"final_observation": obs}
        return obs, next_state, jnp.ones(()), terminated, truncated, info

    def observation_space(self, params):
        return spaces.Box(-1.0, 1.0, (1,))

    def action_space(self, params):
        return spaces.Discrete(2)


def _evaluate(p_short, num_steps=HORIZON, num_envs=2000):
    """p_short: one probability per seed. Returns one mean return per seed."""
    config = {
        "NUM_ENVS": num_envs,
        "NUM_STEPS": num_steps,
        "NUM_UPDATES": 1,
        "NUM_MINIBATCHES": 1,
        "UPDATE_EPOCHS": 1,
        "LR": 0.0,
        "ANNEAL_LR": False,
        "MAX_GRAD_NORM": 0.5,
        "GAMMA": 0.99,
        "HIDDEN_DIM": 4,
        "NUM_LAYERS": 1,
        "ACTIVATION": "tanh",
        "USE_LAYER_NORM": False,
        "NORMALIZE_OBS": False,
        "NORMALIZE_REWARD": False,
        "CLIP_OBS": None,
        "CLIP_REWARD": None,
    }
    env = VecEnv(LogWrapper(RandomLengthEnv()))
    keys = jax.random.split(jax.random.key(0), len(p_short))
    policies = nnx.vmap(
        lambda key: make_train_state(config, env, None, nnx.Rngs(params=key))
    )(keys)
    params = {"p_short": jnp.asarray(p_short)}
    return np.asarray(make_batched_evaluate_policy(config, env)(policies, keys, params))


def test_fixed_length_episodes_are_scored_exactly_per_seed():
    np.testing.assert_allclose(_evaluate([0.0, 1.0]), [HORIZON, SHORT])


def test_no_completed_episode_scores_zero():
    np.testing.assert_array_equal(_evaluate([0.0], num_steps=HORIZON - 1), [0.0])


# Each eval env restarts after an episode ends and is cut off at HORIZON steps.
# Counting every completed episode would add extra short ones but not the long ones
# that follow them, so only each env's first episode may count.
# The sampling error of 2000 envs is about 1%.
@pytest.mark.parametrize("p_short", [0.2, 0.5, 0.8])
def test_mean_return_is_the_expected_episode_return(p_short):
    expected = p_short * SHORT + (1 - p_short) * HORIZON
    np.testing.assert_allclose(_evaluate([p_short])[0], expected, rtol=0.05)
