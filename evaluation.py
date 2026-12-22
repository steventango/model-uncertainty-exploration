import jax
import jax.numpy as jnp
from flax import nnx

from ppo import make_rollout


def evaluate_policy(
    eval_config, env, env_params, rollout_fn, eval_train_state, rng, first_episode=False
):
    """Roll out the policy and return the mean return over completed episodes.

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
    # Guard against NaN when no episode completed (done all-False): the masked
    # mean is then 0/0 = NaN, so fall back to 0.0 in that case.
    mean_return = jnp.mean(returns, where=done)
    mean_return = jnp.where(jnp.any(done), mean_return, 0.0)
    if not first_episode:
        return mean_return
    # Each env's first episode from reset only, cut at the window's end (official
    # MBPO/softlearning eval). The mean over completed episodes above over-weights
    # envs that fall early: they finish several short episodes in the window.
    before_first_end = (jnp.cumsum(done, axis=0) - done) == 0  # (T, N)
    first = jnp.sum(traj_batch.raw_reward * before_first_end, axis=0).mean()
    return mean_return, first


def make_batched_evaluate_policy(eval_config, env, first_episode: bool = False):
    """Vmap policy evaluation over a leading seed axis; returns (B,) mean returns
    (and (B,) first-episode returns with ``first_episode``)."""

    def one(eval_train_state, rng, params):
        rollout_fn = make_rollout(eval_config, env, params, training=False)
        return evaluate_policy(
            eval_config, env, params, rollout_fn, eval_train_state, rng, first_episode
        )

    return nnx.jit(nnx.vmap(one, out_axes=0))
