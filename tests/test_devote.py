import json
from contextlib import nullcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dm_control import suite
from dreamerv3 import ninjax as nj
from dreamerv3.jaxagent import JAXAgent
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import agents.devote
import main
from agents.devote import DevoteAgent, upstream_config
from config import Args, DevoteConfig
from coverage import Coverage
from environments.bsuite.deep_sea import DeepSea
from environments.cheetah_run import CheetahRun, EnvState
from environments.point_maze import PointMaze
from wrappers import EpisodeRecordWrapper

METHODS = ("devote", "sac", "sombrl", "ts", "rnd")


@pytest.fixture
def tiny_networks(monkeypatch):
    def tiny(*args):
        return upstream_config(*args).update(
            {
                r".*\.(units|deter|hidden|bins)": 32,
                r".*\.(stoch|classes|blocks)": 4,
                "batch_size": 4,
                "batch_length": 8,
                "run.reset_every": 256,
            }
        )

    monkeypatch.setattr(agents.devote, "upstream_config", tiny)


def make_agent(method="devote", num_envs=4):
    env = PointMaze()
    return DevoteAgent(
        DevoteConfig(method), "PointMaze-largespiral", num_envs, env,
        env.default_params, [], 1,
    )  # fmt: skip


def rollout(env, params, actions, key=0):
    keys = jax.random.split(jax.random.key(key), len(actions) + 1)
    obs, state = env.reset(keys[0], params)

    def step(carry, inputs):
        obs, state = carry
        next_obs, state, reward, terminated, truncated, _ = env.step(
            inputs[0], state, inputs[1], params
        )
        return (next_obs, state), (obs, reward, terminated, truncated)

    return jax.lax.scan(step, (obs, state), (keys[1:], actions))[1]


def test_upstream_config_uses_released_args():
    config = upstream_config(DevoteConfig("devote"), "cheetah-run")
    assert (config.ens_heads, config.exp_obj) == (8, "rnd")
    assert config.critic_prior.length_scale == 7.5
    config = upstream_config(DevoteConfig("devote", 1.0), "PointMaze-largespiral")
    assert config.critic_prior.length_scale == 1.0


def test_cheetah_matches_dm_control():
    ours, theirs = CheetahRun(), suite.load("cheetah", "run", {"random": 0})
    step = jax.jit(ours.step)
    theirs.reset()
    for action in np.random.default_rng(0).uniform(-1, 1, (20, 6)):
        qpos, qvel = theirs.physics.data.qpos, theirs.physics.data.qvel
        state = EnvState(0, jnp.asarray(qpos), jnp.asarray(qvel))
        timesteps = [theirs.step(action) for _ in range(2)]
        *_, reward, _, _, info = step(
            jax.random.key(0), state, action, ours.default_params
        )
        expected = np.concatenate(list(timesteps[-1].observation.values()))
        np.testing.assert_allclose(info["final_observation"], expected, atol=1e-4)
        np.testing.assert_allclose(reward, sum(t.reward for t in timesteps), atol=1e-4)


def test_cheetah_truncates_and_resets():
    env = CheetahRun()
    params = env.default_params.replace(max_steps_in_episode=3)
    obs, _, terminated, truncated = rollout(env, params, jnp.ones((6, 6)))
    assert not terminated.any()
    np.testing.assert_array_equal(truncated, [0, 0, 1, 0, 0, 1])
    assert not np.allclose(obs[3], obs[0]), "resets are random"
    assert np.abs(obs[3][8:]).max() < 5, "a reset episode starts near rest"


def test_point_maze_walls_and_time_limit():
    env = PointMaze()
    params = env.default_params.replace(max_steps_in_episode=50)
    left = jnp.tile(jnp.array([-1.0, 0.0]), (60, 1))
    obs, _, terminated, _ = rollout(env, params, left)
    # The start touches a wall on its left: 0.35 radius + 1.375 half wall = 1.725 of 2.5.
    np.testing.assert_allclose(env.start - obs[49][:2], [0.75, 0.0], atol=1e-6)
    np.testing.assert_array_equal(np.flatnonzero(terminated), [49])
    np.testing.assert_array_equal(obs[50][:2], env.start)


def test_episode_records():
    env = EpisodeRecordWrapper(DeepSea(3))
    params = env.default_params
    obs, _, terminated, _ = rollout(env, params, jnp.zeros(8, jnp.int32))
    np.testing.assert_array_equal(obs["is_first"], [1, 0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(obs["is_last"], [0, 0, 0, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(obs["is_terminal"], obs["is_last"])
    np.testing.assert_array_equal(terminated, [0, 0, 1, 0, 0, 0, 1, 0])
    index = obs["episode_index"]
    assert (index[:4] == index[0]).all() and (index[4:] == index[4]).all()
    assert index[0] != index[4]


def test_coverage_counts_valid_bins_once():
    env = DeepSea(3)
    coverage = Coverage(env, num_seeds=2)
    coverage.add(jnp.array([[0, 1, 1], [0, 0, 0]]))
    np.testing.assert_allclose(coverage.percent(), [100 * 2 / 6, 100 / 6])


def test_updates_due_matches_upstream_schedule(tiny_networks):
    import embodied

    for num_envs in (1, 4):
        agent = make_agent(num_envs=num_envs)
        ratio = embodied.when.Ratio(agent.updates_per_step)
        sequences = total = 0
        for size in range(1, 400):
            time = (size - 1) // num_envs + 1
            sequences += time >= agent.batch_length
            if sequences >= agent.batch_size:
                total += ratio(size)
            if size % num_envs == 0:
                assert abs(agent.updates_due(size) - total) <= 1


def test_sampled_sequences_are_contiguous(tiny_networks):
    agent = make_agent()
    capacity, num_envs = 40, 4
    for steps in (30, 95):  # before and after the ring buffer wraps
        time = np.zeros(capacity, int)
        for t in range(steps):
            time[t % capacity] = t
        time = np.repeat(time, num_envs)
        env = np.tile(np.arange(num_envs), capacity)
        flags = jnp.zeros(len(time), bool)
        buffer = SimpleNamespace(
            reward=flags,
            action=jnp.zeros((len(time), 2)),
            obs={
                "obs": jnp.stack([jnp.asarray(time), jnp.asarray(env)], 1),
                "is_first": flags,
                "is_last": flags,
                "is_terminal": flags,
            },
        )
        for seed in range(20):
            batch = agent._sample(buffer, steps * num_envs, jax.random.key(seed))
            t, e = np.moveaxis(np.asarray(batch["state"]), -1, 0)
            assert (np.diff(t, axis=1) == 1).all() and (e == e[:, :1]).all()
            assert t.min() >= steps - capacity and t.max() < steps
            assert batch["is_first"][:, 0].all() and not batch["is_first"][:, 1:].any()


def test_update_matches_upstream(tiny_networks):
    """Upstream jits over the batches, so its `ac is res` check is always false."""
    agent = make_agent("ts")
    params = jax.jit(agent._init_params)(jax.random.key(0))
    size = 64
    key = jax.random.key(1)
    record = {
        "obs": jax.random.normal(key, (size, 6)),
        "reward": jnp.zeros(size),
        "is_first": jnp.zeros(size, bool),
        "is_last": jnp.zeros(size, bool),
        "is_terminal": jnp.zeros(size, bool),
    }
    buffer = SimpleNamespace(
        obs=record, action=jax.random.uniform(key, (size, 2)), reward=jnp.zeros(size)
    )
    sample_key, train_key = jax.random.split(key)
    batch = agent._sample(buffer, size, sample_key)
    seed = jax.random.key_data(train_key)

    @jax.jit
    def upstream(params, ac, res):
        _, carry = nj.pure(agent.agent.init_train)(params, agent.batch_size, seed=seed)
        return nj.pure(agent.agent.train)(
            params, {"ac": ac, "res": res}, carry, seed=seed
        )

    _, (_, _, expected) = upstream(params, batch, batch)
    _, metrics = jax.jit(lambda p: agent._train_step(p, buffer, size, key))(params)
    name = "sac/uncertainty-td-loss"
    assert metrics[name] > 0
    np.testing.assert_allclose(metrics[name], expected[name], rtol=1e-5)


def test_soft_reset_matches_upstream(tiny_networks):
    agent = make_agent()
    params = agent._init_params(jax.random.key(0))
    params = jax.tree.map(lambda x: x + jnp.ones_like(x), params)
    fresh = agent._init_params(jax.random.key(1))
    run = agent.config.run
    upstream = SimpleNamespace(
        agent=agent.agent,
        params=jax.tree.map(jnp.copy, params),
        policy_params={},
        policy_keys=[],
        rng=np.random.default_rng(0),
        obs_space=None,
        act_space=None,
        train_lock=nullcontext(),
        policy_lock=nullcontext(),
        train_mirrored=None,
        policy_mirrored=None,
        _init_params=lambda *_, seed: fresh,
        _slow_updater_pairs=lambda: JAXAgent._slow_updater_pairs(upstream),
    )
    JAXAgent.reset_params(
        upstream, run.reset_keys, mode=run.reset_mode, alpha=run.reset_soft_alpha
    )
    actual = agent._soft_reset(params, jax.random.key(1))
    changed = [k for k in params if not _equal(actual[k], params[k])]
    assert any("residual_bootstrap" in k for k in changed)
    assert any("exp_actor" in k for k in changed)
    for k in params:
        assert _equal(actual[k], upstream.params[k]), k


def _equal(a, b):
    return all(
        np.allclose(x, y, rtol=1e-5)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


@pytest.mark.parametrize("method", METHODS)
def test_devote_trains_online(method, tiny_networks, tmp_path):
    main.main(
        Args(
            env="DeepSea-50" if method == "rnd" else "PointMaze-largespiral",
            num_seeds=2,
            solver="devote",
            model_free=True,
            devote=DevoteConfig(method),
            num_envs=4,
            steps_per_rollout=1,
            max_steps=320,
            eval_every=320,
            buffer_size=160,
            log_coverage=True,
            log_dir=str(tmp_path),
        )
    )
    assert (tmp_path / "COMPLETE").exists()
    assert json.loads((tmp_path / "config.json").read_text())["env"]
    for seed in range(2):
        events = EventAccumulator(str(tmp_path / f"seed_{seed}")).Reload()
        coverage = [e.value for e in events.Scalars("coverage/percent")]
        assert 0 < coverage[0] <= coverage[-1] <= 100
        assert events.Scalars("eval/mean_return")
