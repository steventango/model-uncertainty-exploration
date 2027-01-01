"""The reward OPAX plans with, against the env's own (which MUE uses unchanged)."""

import gymnax
import jax.numpy as jnp
import pytest
from gymnax.environments import spaces

import main
from agents.opax_agent import ActionCodec, OracleReward
from environments import BRAX_ENVS, make_state_reconstruction_wrapper
from wrappers import BraxGymnaxWrapper

# env -> (ordinary next obs, terminal next obs, env reward at each, OPAX reward at each)
CASES = {
    "inverted_pendulum": ([0, 0.1, 0, 0], [0, 0.3, 0, 0], (1, 1), (1, 0)),
    "MountainCar-v0": ([-0.5, 0], [0.55, 0.01], (-1, -1), (-1, 0)),
    "NoisyMountainCar-v0": ([-0.5, 0, 0], [0.55, 0.01, 0], (-1, -1), (-1, 0)),
    # Not constant: the payout at the goal must survive.
    "MountainCarContinuous-v0": ([-0.5, 0], [0.5, 0.01], (0, 100), (0, 100)),
}


@pytest.mark.parametrize("env_name", CASES)
def test_only_opax_sees_zero_reward_at_termination(env_name):
    ordinary, terminal, env_rewards, opax_rewards = CASES[env_name]
    if env_name in BRAX_ENVS:
        base = BraxGymnaxWrapper(env_name)
        params = base.default_params
    else:
        base, params = gymnax.make(env_name)
    env = make_state_reconstruction_wrapper(base, env_name)
    space = env.action_space(params)
    discrete = isinstance(space, spaces.Discrete)
    # Wrapped as in main, so the flag has to reach OPAX through the outer wrappers.
    oracle = OracleReward(main._wrap_env(env, discrete), params, ActionCodec(space))

    obs = jnp.array(ordinary, jnp.float32)
    action = jnp.zeros(1)  # no force in the Box envs
    env_action = oracle.codec.to_env(action)
    for i, next_obs in enumerate((ordinary, terminal)):
        next_obs = jnp.array(next_obs, jnp.float32)
        reward, terminated = env.obs_to_reward_terminated(
            obs, env_action, next_obs, params
        )
        assert bool(terminated) == (i == 1)
        assert reward == env_rewards[i]
        assert oracle.predict(obs, action, next_obs) == opax_rewards[i]
