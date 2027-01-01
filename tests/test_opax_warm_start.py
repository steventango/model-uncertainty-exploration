import gymnax
import jax
import jax.numpy as jnp
import numpy as np

import main
from agents import OpaxAgent
from config import OpaxConfig
from environments import make_state_reconstruction_wrapper

STEPS = 3  # episode length and rollout length, so every rollout ends an episode
TINY = {
    "num_ensembles": 2,
    "hidden_dim": 8,
    "model_batch_size": 4,
    "num_samples": 8,
    "num_elites": 4,
    "num_steps": 2,
    "n_particles": 2,
    "horizon": 4,
}


def _agent():
    env, params = gymnax.make("Pendulum-v1")
    params = params.replace(max_steps_in_episode=STEPS)
    env = make_state_reconstruction_wrapper(env, "Pendulum-v1")
    batched = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), params)
    agent = OpaxAgent(OpaxConfig(**TINY), env, batched, 3, [])
    return agent, main._wrap_env(env, discrete=False), params, batched


def test_plan_carries_over_rollouts_and_episodes():
    """Two rollouts chained through the hook act exactly like one twice as long."""
    agent, env, params, _ = _agent()
    state = agent.initialize_model(jax.random.key(0))
    obs, env_state = env.reset(jax.random.split(jax.random.key(1), 1), params)
    runner = (env_state, obs, jax.random.key(2))

    def rollout(state, runner, steps):
        run = agent.make_rollout({"NUM_STEPS": steps}, env, params)
        (policy, *runner), traj = run((agent.explore_policy(state), *runner))
        assert traj.truncated[STEPS - 1].all()  # crosses or ends at an episode end
        return agent.after_rollout(state, policy), runner, traj.action

    once, _, expected = rollout(state, runner, 2 * STEPS)
    state, runner, first = rollout(state, runner, STEPS)
    assert np.abs(state.warm_start).max() > 0  # not cleared by the episode end
    state, _, second = rollout(state, runner, STEPS)
    np.testing.assert_allclose(jnp.concatenate([first, second]), expected, atol=1e-5)
    np.testing.assert_allclose(state.warm_start, once.warm_start, atol=1e-5)


def test_run_online_hands_the_plan_to_the_next_rollout(monkeypatch):
    agent, env, _, batched = _agent()
    monkeypatch.setattr(main, "log_eval", lambda *args: None)
    before, after = [], []
    after_rollout = agent.after_rollout

    def record(state, policy):
        before.append(np.asarray(state.warm_start))
        after.append(np.asarray(policy.warm_start))
        return after_rollout(state, policy)

    agent.after_rollout = record
    config = {"NUM_ENVS": 1, "NUM_STEPS": STEPS, "DATASET_SIZE": 3 * STEPS}
    main.run_online(
        agent,
        env,
        batched,
        config,
        config,
        [],
        jax.random.split(jax.random.key(0), 1),
        num_rollouts=3,
        max_steps=3 * STEPS,
        eval_every=3 * STEPS,
    )
    assert not before[0].any()
    assert after[0].any()
    # Unchanged by the model update in between.
    np.testing.assert_array_equal(before[1:], after[:-1])


def test_evaluation_ignores_the_exploration_plan():
    agent, *_ = _agent()
    state = agent.initialize_model(jax.random.key(0))
    assert agent.explore_policy(state).warm_start is not None
    assert agent.eval_policy(state).warm_start is None
