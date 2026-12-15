"""offline_to_online.py: SAC fine-tuning starts from the offline InAC, gymnax
envs act on [-1, 1] actions, every arm runs end to end, and a Slurm task's argv
parses into the script's Args."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tyro
from flax import nnx
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import inac
import offline_to_online as o2o
from config import SACConfig
from slurm import grid


def test_sac_fine_tunes_the_offline_inac_networks():
    obs_dim, act_dim = 3, 2
    learner = o2o.InACLearner(obs_dim, act_dim, o2o.Args(hidden_dim=32), nnx.Rngs(0))
    agent = learner.agent
    obs = jax.random.normal(jax.random.key(2), (5, obs_dim))
    action = jnp.tile(jnp.array([2.0, -0.5]), (5, 1))
    config = {
        "TAU": 0.1,
        "GAMMA": 0.99,
        "POLYAK": 0.995,
        "EPS": 1e-8,
        "EXP_THRESHOLD": 1e4,
    }
    batch = (obs, jnp.clip(action, -1.0, 1.0), jnp.ones(5), jnp.zeros(5), obs)
    inac.inac_update(agent, learner.opts, batch, jax.random.key(4), config)
    nnx.update(
        agent.q_target,
        jax.tree.map(lambda x: x + 0.1, nnx.state(agent.q_target, nnx.Param)),
    )
    sac = o2o.SACOnInAC(SACConfig(hidden_dim=32, init_alpha=0.1), obs_dim, act_dim)
    state = sac.from_inac(learner, jax.random.key(1))
    update, _, mean_action = o2o.sac_fns(sac)

    np.testing.assert_allclose(mean_action(state, obs), agent.pi(obs).mean())
    np.testing.assert_allclose(jnp.exp(state.log_alpha), 0.1, rtol=1e-6)
    for sac_opt, inac_opt in (
        (state.actor_opt, learner.opts.pi),
        (state.critic_opt, learner.opts.q),
    ):
        for a, b in zip(
            jax.tree.leaves(sac_opt), jax.tree.leaves(inac_opt.opt_state), strict=True
        ):
            np.testing.assert_array_equal(a, b)
    for sac_q, inac_q in ((state.critic, agent.q), (state.target, agent.q_target)):
        _, q1, q2 = inac_q(obs, jnp.clip(action, -1.0, 1.0))
        np.testing.assert_allclose(
            nnx.merge(sac.critic_def, sac_q)(obs, action), (q1, q2)
        )

    new, metrics = update(state, (obs, action, *batch[2:]), jax.random.key(3))
    assert all(np.isfinite(v) for v in metrics.values())
    assert not np.allclose(mean_action(new, obs), mean_action(state, obs))


def test_gymnax_env_rescales_actions_and_resets_at_the_time_limit():
    env = o2o.RescaledGymnaxEnv("Pendulum-v1")
    params = env.default_params
    _, state = env.reset(jax.random.key(0), params)
    step = jax.jit(lambda state, key: env.step(key, state, jnp.ones(1), params))
    _, state, _, _, _, _ = step(state, jax.random.key(1))
    assert state.last_u == params.max_torque
    for t in range(1, params.max_steps_in_episode):
        _, state, _, term, trunc, _ = step(state, jax.random.key(t))
    assert trunc and not term and state.time == 0


def _write_d4rl(path, n=200, obs_dim=3, act_dim=1, ep_len=50):
    """A raw D4RL-format hdf5 file with Pendulum-v1's shapes."""
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(n, obs_dim)).astype(np.float32)
    with h5py.File(path, "w") as h:
        h["observations"] = obs
        h["next_observations"] = obs + 0.1
        h["actions"] = rng.uniform(-1, 1, (n, act_dim)).astype(np.float32)
        h["rewards"] = -np.ones(n, np.float32)
        h["terminals"] = np.zeros(n, bool)
        h["timeouts"] = np.arange(n) % ep_len == ep_len - 1
    return str(path)


def _scalars(seed_dir):
    ea = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0})
    ea.Reload()
    return {t: [(e.step, e.value) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}


@pytest.mark.parametrize(
    ("algo", "prefill"),
    [("sac", False), ("sac", True), ("inac", True), ("sac_from_inac", True)],
)
def test_every_arm_runs_on_pendulum(tmp_path, algo, prefill):
    run = tmp_path / "run"
    o2o.main(
        o2o.Args(
            env="Pendulum-v1",
            dataset=_write_d4rl(tmp_path / "d.hdf5") if prefill else None,
            algo=algo,
            num_seeds=2,
            online_steps=20,
            offline_updates=20,
            offline_chunk=10,
            random_steps=5,
            stats_every=5,
            eval_every=10,
            eval_episodes=2,
            hidden_dim=16,
            batch_size=16,
            log_dir=str(run),
        )
    )
    assert (run / "COMPLETE").exists()
    for seed in (0, 1):
        scalars = _scalars(run / f"seed_{seed}")
        returns = scalars["eval/mean_return"]
        assert [step for step, _ in returns] == [0, 10, 20]
        assert np.isfinite([r for _, r in returns]).all()
        offline_steps = [step for step, _ in scalars.get("offline/critic", [])]
        assert offline_steps == ([] if algo == "sac" else [10, 20])
        online = "online/critic" if algo == "inac" else "online/critic_loss"
        assert [step for step, _ in scalars[online]] == [10, 20]


def test_slurm_task_argv_parses_into_args():
    overrides = (
        ("env", "D4RL-Walker2d"),
        ("algo", "sac_from_inac"),
        ("dataset", "d4rl:walker2d-medium-replay-v2"),
        ("tau", 0.5),
    )
    cfg = grid.RunConfig(
        env="D4RL-Walker2d",
        alpha=0.0,
        beta=0.0,
        mode="-",
        model="-",
        script="offline_to_online.py",
        overrides=overrides,
    )
    exp = grid.Experiment(name="o2o", configs=(cfg,), base_seed=3, num_seeds=5)
    argv = grid._main_argv(exp, 0)
    assert argv[0] == "offline_to_online.py"
    assert tyro.cli(o2o.Args, args=argv[1:]) == o2o.Args(
        env="D4RL-Walker2d",
        algo="sac_from_inac",
        dataset="d4rl:walker2d-medium-replay-v2",
        tau=0.5,
        seed=3,
        num_seeds=5,
        log_dir=str(exp.log_dir(0)),
    )
