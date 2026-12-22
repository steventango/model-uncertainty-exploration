"""Brax reward/termination oracles against the real Brax step."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import main
from config import Args, ENNConfig, PPOConfig
from environments import BRAX_BACKENDS, make_state_reconstruction_wrapper
from wrappers import BraxGymnaxWrapper

NUM_ENVS, NUM_STEPS = 8, 25

# These oracles read the instantaneous root velocity from the observation, while
# Brax pays the finite difference of the position. Compare the rest exactly.
X_VELOCITY_INDEX = {
    "halfcheetah": 8,
    "swimmer": 3,
    "hopper": 5,
    "walker2d": 8,
    "ant": 13,
}
EXACT = ["inverted_pendulum", "reacher", "pusher"]


def _transitions(env_name):
    env = BraxGymnaxWrapper(env_name, backend=BRAX_BACKENDS.get(env_name, "positional"))
    params = env.default_params
    oracle = make_state_reconstruction_wrapper(env, env_name)
    act_shape = env.action_space(params).shape

    def episode(key):
        reset_key, step_key = jax.random.split(key)

        def step(carry, key):
            obs, state = carry
            action = jax.random.uniform(key, act_shape, minval=-1.0, maxval=1.0)
            next_obs, state, reward, terminated, _ = env.step_env(
                key, state, action, params
            )
            predicted = oracle.obs_to_reward_terminated(obs, action, next_obs, params)
            x_velocity = state.metrics.get("x_velocity", jnp.zeros(()))
            out = (next_obs, reward, terminated, x_velocity, *predicted)
            return (next_obs, state), out

        keys = jax.random.split(step_key, NUM_STEPS)
        return jax.lax.scan(step, env.reset(reset_key, params), keys)[1]

    out = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.key(0), NUM_ENVS))
    return [np.asarray(x) for x in out]


@pytest.mark.parametrize("env_name", EXACT)
def test_oracle_matches_brax(env_name):
    _, reward, terminated, _, oracle_reward, oracle_terminated = _transitions(env_name)
    np.testing.assert_array_equal(oracle_terminated, terminated)
    np.testing.assert_allclose(oracle_reward, reward, atol=1e-4)


def test_inverted_double_pendulum_oracle_matches_brax():
    # The positional backend lets joints drift slightly, so the tip rebuilt from
    # the angles is off by a few millimetres.
    _, reward, terminated, _, oracle_reward, oracle_terminated = _transitions(
        "inverted_double_pendulum"
    )
    np.testing.assert_array_equal(oracle_terminated, terminated)
    np.testing.assert_allclose(oracle_reward, reward, atol=0.03)


@pytest.mark.parametrize("env_name", X_VELOCITY_INDEX)
def test_locomotion_oracle_matches_brax_up_to_the_velocity(env_name):
    next_obs, reward, terminated, x_velocity, oracle_reward, oracle_terminated = (
        _transitions(env_name)
    )
    np.testing.assert_array_equal(oracle_terminated, terminated)
    obs_velocity = next_obs[..., X_VELOCITY_INDEX[env_name]]
    np.testing.assert_allclose(
        oracle_reward - obs_velocity, reward - x_velocity, atol=1e-4
    )
    assert np.corrcoef(obs_velocity.ravel(), x_velocity.ravel())[0, 1] > 0.8


class _StopAfterSelectionError(Exception):
    pass


@pytest.mark.parametrize("predict_reward_terminated", [False, True])
def test_main_uses_the_brax_oracle_unless_asked_to_predict(
    monkeypatch, tmp_path, predict_reward_terminated
):
    selected = {}

    def capture(env, env_params, *, oracle_reward_terminated, **kwargs):
        selected["oracle"] = oracle_reward_terminated
        raise _StopAfterSelectionError

    monkeypatch.setattr(main, "ModelEnvironment", capture)
    monkeypatch.setattr(
        main.validation, "generate_brax_validation_data", lambda *_: None
    )
    args = Args(
        env="inverted_pendulum",
        max_steps=1000,
        ppo=PPOConfig(num_envs=4, num_steps=10, total_timesteps=80, num_minibatches=2),
        model=ENNConfig(update_steps=1),
        log_dir=str(tmp_path),
    )
    with pytest.raises(_StopAfterSelectionError):
        main.main(
            dataclasses.replace(
                args, predict_reward_terminated=predict_reward_terminated
            )
        )
    assert selected["oracle"] == (not predict_reward_terminated)
