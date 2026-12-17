import gymnax
import jax
import jax.numpy as jnp
import pytest

import env_config
from environments import (
    _WRAPPER_MAP,
    BRAX_ENVS,
    make_state_reconstruction_wrapper,
)


def _format_action(env, env_params, raw_action):
    if env_config.is_discrete(env, env_params):
        return raw_action.squeeze().astype(jnp.int32)
    return raw_action


def test_wrapper_map_covers_supported_and_brax_envs():
    assert set(env_config.SUPPORTED_ENVS) <= set(_WRAPPER_MAP)
    assert BRAX_ENVS <= set(_WRAPPER_MAP)


@pytest.mark.parametrize("env_name", env_config.SUPPORTED_ENVS)
def test_env_config_and_wrapper_consistency(env_name):
    cfg = env_config.get_env_config(env_name)
    assert cfg.name == env_name

    env, env_params = gymnax.make(env_name)
    wrapped = make_state_reconstruction_wrapper(env, env_name)
    obs_dim = env.observation_space(env_params).shape[0]
    assert len(cfg.delta_obs_labels) == obs_dim

    s1, s2 = env_config.grid_coords(env_name, env_params, num_grid=5)
    assert s1.shape == (5,)
    assert s2.shape == (5,)

    obs = env_config.obs_from_coords(env_name, s1, s2)
    assert obs.shape == (5, obs_dim)

    s1_rt, s2_rt = env_config.visited_coords_from_obs(env_name, obs)
    assert jnp.allclose(
        env_config.obs_from_coords(env_name, s1_rt, s2_rt), obs, atol=1e-5
    )

    state0 = env_config.make_state(env_name, s1[0], s2[0])
    reconstructed = wrapped.get_state(obs[0], jnp.zeros(()), 0)
    assert jnp.allclose(
        env.get_obs(state0, env_params),
        env.get_obs(reconstructed, env_params),
        atol=1e-5,
    )


@pytest.mark.parametrize("env_name", env_config.SUPPORTED_ENVS)
def test_oracle_matches_real_env_step(env_name):
    env, env_params = gymnax.make(env_name)
    wrapped = make_state_reconstruction_wrapper(env, env_name)

    rng = jax.random.key(0)
    rng, obs_batch, s1_batch, s2_batch, act_batch = env_config.sample_validation_batch(
        rng, env, env_params, env_name, num_samples=16
    )

    for i in range(obs_batch.shape[0]):
        rng, key_step = jax.random.split(rng)
        state = env_config.make_state(env_name, s1_batch[i], s2_batch[i])
        obs = env.get_obs(state, env_params)
        action = _format_action(env, env_params, act_batch[i])

        next_obs, _, true_reward, true_terminated, _ = env.step_env(
            key_step, state, action, env_params
        )
        oracle_reward, oracle_terminated = wrapped.obs_to_reward_terminated(
            obs, action, next_obs, env_params
        )
        assert jnp.allclose(oracle_reward, true_reward, atol=1e-5), (
            f"{env_name}[{i}]: oracle_reward={oracle_reward} != true_reward={true_reward}"
        )
        assert bool(oracle_terminated) == bool(true_terminated), (
            f"{env_name}[{i}]: oracle_terminated={oracle_terminated} != true_terminated={true_terminated}"
        )


_TERMINAL_CASES = [
    (
        "MountainCar-v0",
        jnp.array([-0.5, 0.0]),
        jnp.array(1, dtype=jnp.int32),
        jnp.array([0.6, 0.01]),
        -1.0,
    ),
    (
        "NoisyMountainCar-v0",
        jnp.array([-0.5, 0.0, 0.0]),
        jnp.array(1, dtype=jnp.int32),
        jnp.array([0.6, 0.01, 0.0]),
        -1.0,
    ),
    (
        "MountainCarContinuous-v0",
        jnp.array([-0.5, 0.0]),
        jnp.array([0.0]),
        jnp.array([0.6, 0.01]),
        100.0,
    ),
    (
        "CartPole-v1",
        jnp.array([0.0, 0.0, 0.0, 0.0]),
        jnp.array(0, dtype=jnp.int32),
        jnp.array([3.0, 0.0, 0.0, 0.0]),
        1.0,
    ),
    (
        "Acrobot-v1",
        jnp.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        jnp.array(1, dtype=jnp.int32),
        jnp.array([-1.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        0.0,
    ),
]


@pytest.mark.parametrize(
    ("env_name", "non_terminal_obs", "action", "terminal_next_obs", "expected_reward"),
    _TERMINAL_CASES,
)
def test_oracle_uses_predicted_next_obs(
    env_name, non_terminal_obs, action, terminal_next_obs, expected_reward
):
    env, env_params = gymnax.make(env_name)
    wrapped = make_state_reconstruction_wrapper(env, env_name)

    # Confirm the real 1-step transition from non_terminal_obs does NOT terminate.
    real_state = wrapped.get_state(non_terminal_obs, action, 0)
    _, _, _, real_terminated, _ = env.step_env(
        jax.random.key(0), real_state, action, env_params
    )
    assert not bool(real_terminated)

    # Evaluating the oracle on a predicted terminal next_obs must reflect next_obs,
    # not the real dynamics from non_terminal_obs (regression test for PR #83).
    reward, terminated = wrapped.obs_to_reward_terminated(
        non_terminal_obs, action, terminal_next_obs, env_params
    )
    assert bool(terminated) is True
    assert jnp.allclose(reward, expected_reward, atol=1e-5)
