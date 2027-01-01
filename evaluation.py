import jax
import jax.numpy as jnp
from flax import nnx

from ppo import make_rollout


def evaluate_policy(eval_config, env, env_params, rollout_fn, eval_train_state, rng):
    """Roll out the policy and return the mean return of each env's first episode."""
    rng, _rng = jax.random.split(rng)
    reset_rng = jax.random.split(_rng, eval_config["NUM_ENVS"])
    obsv, env_state = env.reset(reset_rng, env_params)
    rng, _rng = jax.random.split(rng)
    runner_state = (eval_train_state, env_state, obsv, _rng)
    _, traj_batch = rollout_fn(runner_state)
    done = traj_batch.info["returned_episode"]
    returns = traj_batch.info["returned_episode_returns"]
    first_done = jnp.argmax(done, axis=0)
    first_returns = returns[first_done, jnp.arange(eval_config["NUM_ENVS"])]
    return jnp.mean(first_returns)


def make_batched_evaluate_policy(eval_config, env, rollout_factory=make_rollout):
    """Vmap policy evaluation over a leading seed axis; returns (B,) mean returns.

    rollout_factory: the agent's make_rollout when it has one (e.g. OPAX's planner),
    ppo.make_rollout otherwise.
    """

    def one(eval_train_state, rng, params):
        rollout_fn = rollout_factory(eval_config, env, params, training=False)
        return evaluate_policy(
            eval_config, env, params, rollout_fn, eval_train_state, rng
        )

    return nnx.jit(nnx.vmap(one, out_axes=0))
