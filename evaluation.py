import jax
import jax.numpy as jnp
from flax import nnx

from ppo import make_rollout


def evaluate_policy(eval_config, env, env_params, rollout_fn, eval_train_state, rng):
    """Roll out the policy and return the mean return of each env's first episode.

    Uses masked-mean (not boolean indexing) so it is vmap-safe.
    """
    rng, _rng = jax.random.split(rng)
    reset_rng = jax.random.split(_rng, eval_config["NUM_ENVS"])
    obsv, env_state = env.reset(reset_rng, env_params)
    rng, _rng = jax.random.split(rng)
    runner_state = (eval_train_state, env_state, obsv, _rng)
    _, traj_batch = rollout_fn(runner_state)
    done = traj_batch.info["returned_episode"]
    returns = traj_batch.info["returned_episode_returns"]
    episodes_done = jnp.cumsum(done, axis=0)
    first_done = done & (episodes_done == 1)
    # Guard against NaN when no episode completed (done all-False): the masked
    # mean is then 0/0 = NaN, so fall back to 0.0 in that case.
    mean_return = jnp.mean(returns, where=first_done)
    return jnp.where(jnp.any(done), mean_return, 0.0)


def make_batched_evaluate_policy(eval_config, env):
    """Vmap policy evaluation over a leading seed axis; returns (B,) mean returns."""

    def one(eval_train_state, rng, params):
        rollout_fn = make_rollout(eval_config, env, params, training=False)
        return evaluate_policy(
            eval_config, env, params, rollout_fn, eval_train_state, rng
        )

    return nnx.jit(nnx.vmap(one, out_axes=0))
