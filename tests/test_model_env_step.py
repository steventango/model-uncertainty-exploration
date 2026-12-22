"""Imagined transitions: what ModelEnvironment.step feeds the planner."""

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from gymnax.environments import spaces

from environments import make_state_reconstruction_wrapper
from model_env import ModelEnvironment

UNCERTAINTY = 0.25


@struct.dataclass
class StubModel:
    """next_obs = obs + delta (+ the epistemic index in sample mode)."""

    delta: jnp.ndarray
    reward_norm: float = 0.0
    terminated_logit: float = -5.0

    def single_input(self, obs, action):
        return obs

    def sample_index(self, key, num_samples):
        return jax.random.normal(key, (num_samples, 1))

    def predict_mean(self, x):
        return jnp.array([*jnp.zeros(4), self.reward_norm, self.terminated_logit])

    def predict_sample(self, x, index):
        return self.predict_mean(x).at[-2].add(index[0])

    def predict_next_obs(self, x, obs, index, key, mean):
        return obs + self.delta + (0.0 if mean else index[0])

    def denormalize_reward(self, r):
        return 10.0 * r + 3.0

    def uncertainty(self, x, z, kind):
        return jnp.asarray(UNCERTAINTY)


def _make(delta=(0.0, 0.0, 0.0, 0.0), model_kwargs=None, params_kwargs=None, **kwargs):
    env, env_params = gymnax.make("CartPole-v1")
    env = make_state_reconstruction_wrapper(env, "CartPole-v1")
    batched = jax.tree.map(lambda x: jnp.asarray([x]), env_params)
    model_env = ModelEnvironment(env, batched, prediction_mode="mean", **kwargs)
    model = StubModel(delta=jnp.array(delta), **(model_kwargs or {}))
    params = model_env.default_params.unbatched().replace(
        model=model, **(params_kwargs or {})
    )
    return model_env, params


def test_step_without_done_carries_the_episode_forward():
    env, params = _make(delta=(0.01, 0.0, 0.0, 0.0))
    obs0, state = env.reset(jax.random.key(0), params)
    obs, state1, _, terminated, truncated, info = env.step(
        jax.random.key(1), state, 1, params
    )
    assert not terminated and not truncated
    np.testing.assert_allclose(obs, obs0 + jnp.array([0.01, 0, 0, 0]), rtol=1e-5)
    np.testing.assert_array_equal(info["final_observation"], obs)
    np.testing.assert_array_equal(state1.obs, obs)
    assert state1.time == 1 and state1.last_action == 1
    np.testing.assert_array_equal(state1.z, state.z)


def test_termination_resets_but_keeps_the_final_observation():
    env, params = _make(delta=(3.0, 0.0, 0.0, 0.0))
    _, state = env.reset(jax.random.key(0), params)
    obs, state1, _, terminated, truncated, info = env.step(
        jax.random.key(1), state, 1, params
    )
    assert terminated and not truncated
    assert info["final_observation"][0] > 2.4
    assert abs(obs[0]) <= 0.05
    np.testing.assert_array_equal(state1.obs, obs)
    assert state1.time == 0 and not state1.terminated
    assert not np.array_equal(state1.z, state.z), "a new episode needs a new index"


def test_time_limit_truncates_without_terminating():
    env, params = _make(max_steps_in_episode=3)
    _, state = env.reset(jax.random.key(0), params)
    flags = []
    for i in range(4):
        _, state, _, terminated, truncated, _ = env.step(
            jax.random.key(i), state, 0, params
        )
        flags.append((bool(terminated), bool(truncated)))
    assert flags == [(False, False), (False, False), (False, True), (False, False)]


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(None, False), (UNCERTAINTY / 2, True), (UNCERTAINTY * 2, False)],
)
def test_uncertainty_threshold_truncates_only_above_it(threshold, expected):
    env, params = _make(uncertainty_threshold=threshold)
    _, state = env.reset(jax.random.key(0), params)
    _, state, _, terminated, truncated, _ = env.step(
        jax.random.key(1), state, 0, params
    )
    assert not terminated
    assert bool(truncated) == expected
    assert state.time == (0 if expected else 1)


@pytest.mark.parametrize(("logit", "expected"), [(-0.1, False), (0.1, True)])
def test_predicted_reward_and_termination(logit, expected):
    env, params = _make(
        model_kwargs={"reward_norm": 2.0, "terminated_logit": logit},
        params_kwargs={"alpha": 0.5, "beta": 4.0},
        oracle_reward_terminated=False,
    )
    _, state = env.reset(jax.random.key(0), params)
    _, _, reward, terminated, _, _ = env.step(jax.random.key(1), state, 0, params)
    assert bool(terminated) == expected
    # alpha * (10 * 2 + 3) + beta * uncertainty
    np.testing.assert_allclose(reward, 0.5 * 23.0 + 4.0 * UNCERTAINTY)


def test_explore_and_eval_configs_differ_only_in_the_bonus():
    env, params = _make()
    _, state = env.reset(jax.random.key(0), params)
    params = params.replace(alpha=jnp.array([0.0, 1.0]), beta=jnp.array([1.0, 0.0]))
    obs, _, reward, *_ = jax.vmap(
        env.step, in_axes=(None, None, None, params.config_vmap_axes())
    )(jax.random.key(1), state, 0, params)
    np.testing.assert_allclose(reward, [UNCERTAINTY, 1.0])
    np.testing.assert_array_equal(obs[0], obs[1])


def test_predictions_are_clipped_to_the_observation_space():
    env, params = _make(delta=(1e6, 0.0, 0.0, 0.0))
    _, state = env.reset(jax.random.key(0), params)
    *_, info = env.step(jax.random.key(1), state, 0, params)
    space = env.observation_space(params)
    assert isinstance(space, spaces.Box)
    np.testing.assert_allclose(info["final_observation"][0], space.high[0])


def test_sample_mode_uses_one_index_for_obs_and_reward():
    env, params = _make(oracle_reward_terminated=False)
    env.prediction_mode = "sample"
    _, state = env.reset(jax.random.key(0), params)
    z = state.z[0, 0]
    _, _, reward, _, _, info = env.step(jax.random.key(1), state, 0, params)
    # The velocities (1, 3) are unbounded, so clipping cannot touch them.
    shift = (info["final_observation"] - state.obs)[jnp.array([1, 3])]
    np.testing.assert_allclose(shift, [z, z], rtol=1e-4)
    np.testing.assert_allclose(reward, 10.0 * z + 3.0, rtol=1e-5)


@pytest.mark.parametrize("source", ["buffer", "init"])
def test_dataset_resets_only_draw_weighted_rows(source):
    env, params = _make(reset_source=source)
    buffer = jnp.arange(5.0)[:, None] * jnp.ones((5, 4))
    params = params.replace(
        init_obs=buffer, init_weights=jnp.array([0.0, 0.5, 0.0, 0.5, 0.0])
    )
    obs, state = jax.vmap(env.reset_env, in_axes=(0, None))(
        jax.random.split(jax.random.key(0), 200), params
    )
    assert set(np.unique(np.asarray(obs))) == {1.0, 3.0}
    np.testing.assert_array_equal(state.obs, obs)
