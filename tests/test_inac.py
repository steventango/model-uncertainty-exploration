"""Offline InAC (inac.py) on toy datasets: beats the behaviour policy and keeps
its policy on actions the dataset contains."""

import jax
import jax.numpy as jnp
from flax import nnx

import inac

GAMMA = 0.99


def _config(**overrides):
    return {
        "TAU": 0.05,
        "GAMMA": GAMMA,
        "POLYAK": 0.995,
        "EPS": 1e-8,
        "EXP_THRESHOLD": 1e4,
        "BATCH_SIZE": 256,
        "OFFLINE_UPDATES": 3000,
        **overrides,
    }


def _train(dataset, action_dim, discrete, config, seed=0):
    agent = inac.InACAgent(2, action_dim, 64, discrete, rngs=nnx.Rngs(seed))
    optimizers = inac.InACOptimizers(agent, 1e-3)
    train = nnx.jit(inac.make_offline_train(config))
    n = dataset["obs"].shape[0]
    losses = train(agent, optimizers, dataset, jnp.int32(n), jax.random.key(seed + 1))
    return agent, losses


def _two_step_dataset(n, key):
    """Two-step episodes, 1-D action, behaviour actions uniform on [-1, 0.5].

    Step 0 (obs [1, 0]): reward -0.5 * a0, next obs [0, a0].
    Step 1 (obs [0, x]): reward x whatever the action, episode ends.
    The return 0.5 * a0 grows with a0 only through the bootstrapped step-1
    value, so the best action in the data is the support's edge a0 = 0.5.
    """
    k0, k1 = jax.random.split(key)
    a0 = jax.random.uniform(k0, (n, 1), minval=-1.0, maxval=0.5)
    a1 = jax.random.uniform(k1, (n, 1), minval=-1.0, maxval=0.5)
    s0 = jnp.broadcast_to(jnp.array([1.0, 0.0]), (n, 2))
    s1 = jnp.concatenate([jnp.zeros((n, 1)), a0], axis=-1)
    return {
        "obs": jnp.concatenate([s0, s1]),
        "action": jnp.concatenate([a0, a1]),
        "reward": jnp.concatenate([-0.5 * a0[:, 0], a0[:, 0]]),
        "terminated": jnp.concatenate([jnp.zeros(n), jnp.ones(n)]),
        "next_obs": jnp.concatenate([s1, s1]),
    }


def test_continuous_beats_behaviour_within_support():
    agent, losses = _train(
        _two_step_dataset(4000, jax.random.key(0)), 1, False, _config()
    )
    assert all(jnp.isfinite(v).all() for v in losses.values())

    a0 = float(agent.pi(jnp.array([[1.0, 0.0]])).mode()[0, 0])
    # Mean action -0.25 earns the behaviour policy a return of 0.5 * -0.25.
    assert 0.5 * a0 > 0.5 * -0.25 + 0.1
    # Bootstrapped values favour larger a0; the policy must still stop near
    # the largest action in the data (0.5) instead of the action bound (1).
    assert 0.2 < a0 < 0.6


def test_discrete_ignores_actions_missing_from_data():
    """One-step bandit with 3 actions; the data holds only actions 0 and 1."""
    n = 2000
    k_obs, k_act = jax.random.split(jax.random.key(0))
    obs = jax.random.normal(k_obs, (n, 2))
    action = jax.random.randint(k_act, (n,), 0, 2)
    dataset = {
        "obs": obs,
        "action": action,
        "reward": action.astype(jnp.float32),
        "terminated": jnp.ones(n),
        "next_obs": obs,
    }
    agent, _ = _train(dataset, 3, True, _config(OFFLINE_UPDATES=1500))
    probs = agent.pi(obs[:200]).probs.mean(axis=0)
    assert float(probs[1]) > 0.9
    assert float(probs[2]) < 0.05
