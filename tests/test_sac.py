"""SAC learner behaviour: it learns, and vmapped learners stay independent."""

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from pytest import approx

from config import SACConfig
from sac import SAC, SACPolicy

OBS_MEAN, OBS_SCALE = 10.0, 5.0


def bandit_batch(key, n):
    """One-step continuous bandit on unnormalized obs: best action 0.8 * u."""
    k_u, k_a = jax.random.split(key)
    u = jax.random.uniform(k_u, (n, 2), minval=-1.0, maxval=1.0)
    obs = OBS_MEAN + OBS_SCALE * u
    action = jax.random.uniform(k_a, (n, 2), minval=-1.0, maxval=1.0)
    reward = -((action - 0.8 * u) ** 2).sum(-1)
    return obs, action, reward, obs, jnp.ones(n)


def bandit_return(obs, action):
    u = (obs - OBS_MEAN) / OBS_SCALE
    return float(-((action - 0.8 * u) ** 2).sum(-1).mean())


def test_learns_bandit_on_unnormalized_obs():
    sac = SAC(SACConfig(hidden_dim=64), obs_dim=2, act_dim=2)
    s = sac.init(jax.random.key(0))
    std = OBS_SCALE / np.sqrt(3.0)
    s = sac.set_obs_stats(s, jnp.full(2, OBS_MEAN), jnp.full(2, std))

    def step(s, key):
        k_b, k_u = jax.random.split(key)
        return sac.update(s, bandit_batch(k_b, 256), k_u)

    train = jax.jit(lambda s, k: jax.lax.scan(step, s, jax.random.split(k, 3000)))
    s, metrics = train(s, jax.random.key(1))
    assert np.isfinite(metrics["critic_loss"]).all()

    obs, random_a, *_ = bandit_batch(jax.random.key(2), 4096)
    pi, _ = SACPolicy(sac.actor(s.actor), deterministic=True)(obs)
    learned = bandit_return(obs, pi.sample(seed=jax.random.key(3)))
    random = bandit_return(obs, random_a)
    print(f"bandit return: learned {learned:.4f}, random {random:.4f}")
    assert random < -0.9
    assert learned > -0.05


def test_learns_pendulum():
    """5000 online steps, one update each: swings up (random: about -1200)."""
    n_steps, warmup, batch_size = 5000, 1000, 256
    env, params = gymnax.make("Pendulum-v1")
    sac = SAC(SACConfig(), obs_dim=3, act_dim=1)

    def train(key):
        k_init, k_env, k_run = jax.random.split(key, 3)
        obs, env_state = env.reset(k_env, params)
        buf = (
            jnp.zeros((n_steps, 3)),
            jnp.zeros((n_steps, 1)),
            jnp.zeros(n_steps),
            jnp.zeros((n_steps, 3)),
            jnp.zeros(n_steps),
        )

        def step(carry, x):
            s, obs, env_state, buf = carry
            t, key = x
            k_a, k_env, k_b, k_u = jax.random.split(key, 4)
            a = jnp.where(
                t < warmup,
                jax.random.uniform(k_a, (1,), minval=-1.0, maxval=1.0),
                sac.act(s.actor, obs, k_a),
            )
            next_obs, env_state, r, term, _, info = env.step(
                k_env, env_state, 2.0 * a, params
            )
            row = (obs, a, r, info["final_observation"], term.astype(jnp.float32))
            buf = jax.tree.map(lambda b, v: b.at[t].set(v), buf, row)
            idx = jax.random.randint(k_b, (batch_size,), 0, jnp.maximum(t, 1))
            batch = jax.tree.map(lambda b: b[idx], buf)
            s = jax.lax.cond(
                t >= warmup, lambda s: sac.update(s, batch, k_u)[0], lambda s: s, s
            )
            return (s, next_obs, env_state, buf), None

        xs = (jnp.arange(n_steps), jax.random.split(k_run, n_steps))
        carry = (sac.init(k_init), obs, env_state, buf)
        return jax.lax.scan(step, carry, xs)[0][0]

    def episode_return(policy, key):
        obs, env_state = env.reset(key, params)

        def step(carry, k):
            obs, env_state = carry
            a = policy(obs, k)
            obs, env_state, r, *_ = env.step(k, env_state, 2.0 * a, params)
            return (obs, env_state), r

        return jax.lax.scan(step, (obs, env_state), jax.random.split(key, 200))[1].sum()

    def mean_return(policy):
        keys = jax.random.split(jax.random.key(5), 10)
        return float(
            jax.jit(jax.vmap(lambda k: episode_return(policy, k)))(keys).mean()
        )

    s = jax.jit(train)(jax.random.key(0))
    actor = SACPolicy(sac.actor(s.actor), deterministic=True)
    learned = mean_return(lambda obs, k: actor(obs)[0].sample(seed=k))
    random = mean_return(lambda obs, k: jax.random.uniform(k, (1,), minval=-1.0))
    print(f"pendulum return: learned {learned:.1f}, random {random:.1f}")
    assert random < -900
    assert learned > -500


def pick(tree, i):
    return jax.tree.map(lambda x: x[i], tree)


def test_vmapped_learners_match_individual_runs():
    sac = SAC(SACConfig(hidden_dim=32), obs_dim=2, act_dim=2)
    keys = jax.random.split(jax.random.key(0), 2)
    states = jax.vmap(sac.init)(keys)
    batches = jax.vmap(lambda k: bandit_batch(k, 64))(jax.random.split(keys[0], 2))
    upd_keys = jax.random.split(keys[1], 2)

    batched, _ = jax.vmap(sac.update)(states, batches, upd_keys)
    for i in range(2):
        alone, _ = sac.update(pick(states, i), pick(batches, i), upd_keys[i])
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6),
            alone,
            pick(batched, i),
        )
    obs = batches[0][0]
    mu = jax.vmap(lambda a: sac.actor(a).dist(obs)[1])(batched.actor)
    assert not np.allclose(mu[0], mu[1])


def params(state):
    leaves = jax.tree.leaves(nnx.state(state, nnx.Param))
    return jnp.concatenate([x.ravel() for x in leaves])


def test_soft_reset_moves_networks_frac_toward_a_fresh_init():
    sac = SAC(SACConfig(hidden_dim=32), obs_dim=2, act_dim=2)
    s = sac.init(jax.random.key(0))
    s = sac.set_obs_stats(s, jnp.full(2, OBS_MEAN), jnp.full(2, OBS_SCALE))
    for k in jax.random.split(jax.random.key(1), 20):
        s, _ = sac.update(s, bandit_batch(k, 64), k)
    key = jax.random.key(2)
    fresh = sac.init(key)

    reset = sac.soft_reset(s, 0.3, key)
    for net in ("actor", "critic", "target"):
        before, after, init = (params(getattr(x, net)) for x in (s, reset, fresh))
        dist = float(jnp.linalg.norm(init - before))
        assert dist > 1.0
        assert float(jnp.linalg.norm(after - before)) == approx(0.3 * dist)
        assert float(jnp.linalg.norm(after - init)) == approx(0.7 * dist)
        stats = nnx.state(getattr(reset, net), nnx.Not(nnx.Param))
        jax.tree.map(
            np.testing.assert_array_equal,
            stats,
            nnx.state(getattr(s, net), nnx.Not(nnx.Param)),
        )
    kept = ("log_alpha", "actor_opt", "critic_opt", "alpha_opt")
    jax.tree.map(
        np.testing.assert_array_equal,
        [getattr(reset, f) for f in kept],
        [getattr(s, f) for f in kept],
    )

    jax.tree.map(np.testing.assert_array_equal, sac.soft_reset(s, 0.0, key), s)
