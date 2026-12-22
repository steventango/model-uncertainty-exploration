"""PPO data collection and advantage targets, against an independent reference."""

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx, struct
from gymnax.environments import spaces

from normalization import NormalizeVecObs, NormalizeVecReward
from ppo import Transition, make_rollout, make_train_state, make_update
from wrappers import ClipAction, LogWrapper, VecEnv

GAMMA, LAM = 0.9, 0.8


def _config(num_envs, num_steps, **overrides):
    return {
        "NUM_ENVS": num_envs,
        "NUM_STEPS": num_steps,
        "TOTAL_TIMESTEPS": num_envs * num_steps,
        "NUM_UPDATES": 1,
        "UPDATE_EPOCHS": 1,
        "NUM_MINIBATCHES": 1,
        "MINIBATCH_SIZE": num_envs * num_steps,
        "LR": 0.0,
        "ANNEAL_LR": False,
        "MAX_GRAD_NORM": 0.5,
        "GAMMA": GAMMA,
        "GAE_LAMBDA": LAM,
        "CLIP_EPS": 1e9,
        "VF_COEF": 0.5,
        "ENT_COEF": 0.0,
        "HIDDEN_DIM": 8,
        "NUM_LAYERS": 2,
        "ACTIVATION": "tanh",
        "USE_LAYER_NORM": False,
        "NORMALIZE_OBS": False,
        "NORMALIZE_REWARD": False,
        "CLIP_OBS": None,
        "CLIP_REWARD": None,
        **overrides,
    }


def _reference_gae(reward, value, next_value, terminated, truncated):
    """Per env: bootstrap unless terminated; never leak across an episode end."""
    adv = np.zeros_like(reward)
    for e in range(reward.shape[1]):
        running = 0.0
        for t in reversed(range(reward.shape[0])):
            bootstrap = 0.0 if terminated[t, e] else next_value[t, e]
            if terminated[t, e] or truncated[t, e]:
                running = 0.0
            running = (
                reward[t, e] + GAMMA * bootstrap - value[t, e] + GAMMA * LAM * running
            )
            adv[t, e] = running
    return adv


@pytest.mark.parametrize(
    ("terminated_at", "truncated_at"),
    [
        ((), ()),
        ((2,), ()),
        ((), (2,)),
        ((1,), (3,)),
        ((2,), (2,)),
        ((5,), ()),
        ((), (5,)),
    ],
)
def test_advantages_match_reference(terminated_at, truncated_at):
    # With value == network(obs), one epoch and one minibatch, the reported value
    # loss is 0.5 * mean(advantage ** 2).
    T = 6
    env, env_params = gymnax.make("CartPole-v1")
    config = _config(1, T)
    train_state = make_train_state(config, env, env_params, nnx.Rngs(0))
    rng = np.random.default_rng(0)
    obs = jnp.asarray(rng.normal(size=(T, 1, 4)), jnp.float32)
    pi, value = train_state[0](obs)
    action = jnp.zeros((T, 1), jnp.int32)
    reward = rng.normal(size=(T, 1)).astype(np.float32)
    next_value = rng.normal(size=(T, 1)).astype(np.float32)
    terminated, truncated = np.zeros((2, T, 1), bool)
    terminated[list(terminated_at)] = True
    truncated[list(truncated_at)] = True
    traj = Transition(
        terminated=jnp.asarray(terminated),
        truncated=jnp.asarray(truncated),
        action=action,
        value=value,
        next_value=jnp.asarray(next_value),
        reward=jnp.asarray(reward),
        log_prob=pi.log_prob(action),
        obs=obs,
        info={},
        raw_obs=obs,
        raw_action=action,
        raw_reward=jnp.asarray(reward),
    )
    _, (_, (value_loss, _, _)) = make_update(config)(
        train_state, traj, jax.random.key(0)
    )
    adv = _reference_gae(reward, np.asarray(value), next_value, terminated, truncated)
    np.testing.assert_allclose(value_loss.squeeze(), 0.5 * np.mean(adv**2), rtol=1e-4)


@struct.dataclass
class CounterState:
    t: jnp.ndarray


class CounterEnv:
    """obs = [t]; reward = t + 1. Terminates or truncates at t = 3; resets to 0."""

    def __init__(self, end):
        self.end = end

    def reset(self, key, params=None):
        return jnp.zeros(1), CounterState(jnp.zeros(()))

    def step(self, key, state, action, params=None):
        t = state.t + 1
        done = t >= 3
        new_t = jnp.where(done, 0.0, t)
        flag = {"terminated": jnp.bool_(False), "truncated": jnp.bool_(False)}
        flag[self.end] = done
        info = {"final_observation": t[None]}
        return (
            new_t[None],
            CounterState(new_t),
            t,
            flag["terminated"],
            flag["truncated"],
            info,
        )

    def observation_space(self, params):
        return spaces.Box(-jnp.inf, jnp.inf, (1,))

    def action_space(self, params):
        return spaces.Box(-0.01, 0.01, (1,))


def _rollout(config, end="truncated", training=True):
    env = VecEnv(ClipAction(LogWrapper(CounterEnv(end))))
    train_state = make_train_state(config, env, None, nnx.Rngs(0))
    obs, env_state = env.reset(jax.random.split(jax.random.key(0), 2), None)
    before = jax.tree.map(jnp.copy, nnx.state(train_state[2:]))
    (train_state, *_), traj = make_rollout(config, env, None, training=training)(
        (train_state, env_state, obs, jax.random.key(1))
    )
    return train_state, before, traj


@pytest.mark.parametrize("end", ["terminated", "truncated"])
def test_rollout_records_transitions_and_bootstraps_from_the_final_obs(end):
    train_state, _, traj = _rollout(_config(2, 5), end)
    np.testing.assert_array_equal(traj.obs[:, 0, 0], [0, 1, 2, 0, 1])
    np.testing.assert_array_equal(traj.raw_reward[:, 0], [1, 2, 3, 1, 2])
    done = [False, False, True, False, False]
    other = "truncated" if end == "terminated" else "terminated"
    np.testing.assert_array_equal(getattr(traj, end)[:, 0], done)
    assert not getattr(traj, other).any()
    final_obs = jnp.array([1.0, 2.0, 3.0, 1.0, 2.0])[:, None]
    np.testing.assert_allclose(
        traj.next_value[:, 0], train_state[0](final_obs)[1], rtol=1e-5
    )


def test_training_rollout_keeps_the_sampled_action_and_clips_the_env_action():
    train_state, _, traj = _rollout(_config(2, 5))
    assert (jnp.abs(traj.action) > 0.01).any()
    assert (jnp.abs(traj.raw_action) <= 0.01).all()
    pi, _ = train_state[0](traj.obs)
    np.testing.assert_allclose(traj.log_prob, pi.log_prob(traj.action), rtol=1e-4)


@pytest.mark.parametrize("training", [True, False])
def test_only_training_rollouts_update_the_normalizers(training):
    config = _config(2, 5, NORMALIZE_OBS=True, NORMALIZE_REWARD=True)
    train_state, before, traj = _rollout(config, training=training)
    after = nnx.state(train_state[2:])
    changed = [
        not np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
    ]
    assert any(changed) == training
    np.testing.assert_array_equal(traj.raw_reward[:, 0], [1, 2, 3, 1, 2])
    np.testing.assert_array_equal(traj.raw_obs[:, 0, 0], [0, 1, 2, 0, 1])
    if not training:
        np.testing.assert_array_equal(traj.reward, traj.raw_reward)


def test_obs_normalizer_matches_full_batch_statistics():
    data = np.random.default_rng(0).normal(3.0, 2.0, (20, 8, 3)).astype(np.float32)
    norm = NormalizeVecObs(jnp.zeros(3), clip=1.0)
    for batch in data:
        norm(jnp.asarray(batch))
    flat = data.reshape(-1, 3)
    np.testing.assert_allclose(norm.mean[...], flat.mean(0), rtol=1e-3)
    np.testing.assert_allclose(norm.var[...], flat.var(0), rtol=1e-3)
    out = norm.normalize(jnp.asarray(flat))
    assert jnp.abs(out).max() == 1.0


def test_reward_normalizer_scales_by_the_discounted_return_std():
    # No episode ends: every reset convention (issue #98) agrees here.
    rewards = np.random.default_rng(0).normal(1.0, 2.0, (30, 4)).astype(np.float32)
    no = jnp.zeros(4, bool)
    norm = NormalizeVecReward(jnp.zeros(4), GAMMA)
    returns, ret = [], np.zeros(4)
    for r in rewards:
        out = norm(jnp.asarray(r), no, no)
        ret = GAMMA * ret + r
        returns.append(ret)
    std = np.std(returns)
    np.testing.assert_allclose(norm.var[...], std**2, rtol=1e-3)
    np.testing.assert_allclose(out, rewards[-1] / std, rtol=1e-3)
