from types import SimpleNamespace

import jax
import jax.numpy as jnp

from evaluation import evaluate_policy


def test_scores_only_the_first_episode_of_each_env():
    # One row per step, one column per env.
    done = jnp.array([[0, 0], [1, 0], [0, 0], [1, 1]], dtype=bool)
    last_episode_return = jnp.array([[0, 0], [5, 0], [5, 0], [7, 20]])

    info = {"returned_episode": done, "returned_episode_returns": last_episode_return}
    env = SimpleNamespace(reset=lambda rng, params: (None, None))
    rollout_fn = lambda runner_state: (None, SimpleNamespace(info=info))
    score = evaluate_policy(
        {"NUM_ENVS": 2}, env, None, rollout_fn, None, jax.random.key(0)
    )

    assert score == (5 + 20) / 2
