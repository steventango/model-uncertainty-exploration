"""Brax envs with their known reward (--oracle-reward) and --episode-length."""

import jax
import numpy as np
import pytest

import main
from config import Args
from environments import BRAX_BACKENDS, make_state_reconstruction_wrapper
from wrappers import BraxGymnaxWrapper

EPISODE_LENGTH = 50
NUM_STEPS = 120


def _random_rollout(env_name, num_steps, episode_length=1000):
    """Random-action steps, with the oracle's predicted reward and termination."""
    env = make_state_reconstruction_wrapper(
        BraxGymnaxWrapper(
            env_name,
            backend=BRAX_BACKENDS.get(env_name, "positional"),
            episode_length=episode_length,
        ),
        env_name,
    )
    params = env.default_params
    action_shape = env.action_space(params).shape

    def step(carry, key):
        obs, state = carry
        action = jax.random.uniform(key, action_shape, minval=-1.0, maxval=1.0)
        next_obs, state, reward, terminated, truncated, info = env.step(
            key, state, action, params
        )
        oracle = env.obs_to_reward_terminated(
            obs, action, info["final_observation"], params
        )
        return (next_obs, state), {
            "obs": obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "oracle_reward": oracle[0],
            "oracle_terminated": oracle[1],
        }

    key = jax.random.key(0)
    _, out = jax.jit(lambda c, k: jax.lax.scan(step, c, k))(
        env.reset(key, params), jax.random.split(key, num_steps)
    )
    assert params.max_steps_in_episode == episode_length
    return jax.tree.map(np.asarray, out)


@pytest.fixture(scope="module")
def rollout():
    """Reacher, through two episode ends."""
    return _random_rollout("reacher", NUM_STEPS, EPISODE_LENGTH)


def test_oracle_matches_env(rollout):
    np.testing.assert_allclose(rollout["oracle_reward"], rollout["reward"], atol=1e-5)
    np.testing.assert_array_equal(rollout["oracle_terminated"], rollout["terminated"])
    assert np.std(rollout["reward"]) > 0.1


def test_inverted_pendulum_oracle_matches_env():
    out = _random_rollout("inverted_pendulum", 500)
    np.testing.assert_array_equal(out["oracle_reward"], out["reward"])
    np.testing.assert_array_equal(out["oracle_terminated"], out["terminated"])
    assert out["terminated"].any()


@pytest.mark.parametrize(
    "env_name, min_corr",
    [("halfcheetah", 0.8), ("swimmer", 0.93), ("inverted_double_pendulum", 0.93)],
)
def test_approximate_oracle_tracks_env(env_name, min_corr):
    """Brax averages speed over the step (and ends episodes) from state the
    observation only approximates, so these oracles are close but not exact."""
    out = _random_rollout(env_name, 3000)
    assert np.corrcoef(out["oracle_reward"], out["reward"])[0, 1] > min_corr
    assert abs(np.mean(out["oracle_reward"] - out["reward"])) < 0.05
    wrong_ending = out["oracle_terminated"] != out["terminated"]
    assert wrong_ending.mean() < 0.005
    assert out["terminated"].any() == (env_name == "inverted_double_pendulum")


def test_episode_length_truncates_and_draws_a_new_target(rollout):
    ends = np.flatnonzero(rollout["truncated"])
    np.testing.assert_array_equal(ends, [EPISODE_LENGTH - 1, 2 * EPISODE_LENGTH - 1])
    target = rollout["obs"][:, 4:6]
    changed = np.flatnonzero(np.abs(np.diff(target, axis=0)).max(axis=1) > 1e-4)
    np.testing.assert_array_equal(changed, ends)


def test_oracle_reward_rejects_learned_reward():
    with pytest.raises(ValueError, match="mutually exclusive"):
        Args(env="reacher", oracle_reward=True, predict_reward_terminated=True)


@pytest.mark.parametrize("option", [{"oracle_reward": True}, {"episode_length": 50}])
def test_brax_options_reject_other_envs(tmp_path, option):
    with pytest.raises(ValueError, match="Brax-only"):
        main.main(Args(env="Pendulum-v1", log_dir=str(tmp_path), **option))
