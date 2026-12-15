"""Soft Actor-Critic (Haarnoja et al. 2018, auto-tuned temperature).

Training is functional over ``nnx.split`` states so the seed and learner axes
can be ``jax.vmap``-ed; :class:`SACPolicy` wraps the actor for the shared
rollout/evaluation code, which calls ``network(obs) -> (pi, value)``.
"""

from itertools import pairwise
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
import optax
from flax import nnx

from config import SACConfig

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def _mlp(in_dim, hidden, out_dim, num_layers, rngs):
    dims = [in_dim] + [hidden] * num_layers
    layers = [nnx.Linear(a, b, rngs=rngs) for a, b in pairwise(dims)]
    out = nnx.Linear(
        dims[-1],
        out_dim,
        kernel_init=nnx.initializers.variance_scaling(1.0, "fan_avg", "uniform"),
        rngs=rngs,
    )
    return nnx.List(layers), out


class SACActor(nnx.Module):
    """Tanh-squashed diagonal Gaussian; normalizes obs with stored data stats."""

    def __init__(self, obs_dim, act_dim, hidden_dim, num_layers, *, rngs):
        self.layers, self.out = _mlp(obs_dim, hidden_dim, 2 * act_dim, num_layers, rngs)
        self.obs_mean = nnx.Variable(jnp.zeros(obs_dim))
        self.obs_std = nnx.Variable(jnp.ones(obs_dim))

    def dist(self, obs):
        """(tanh-Gaussian policy, pre-tanh mean)."""
        x = (obs - self.obs_mean[...]) / self.obs_std[...]
        for layer in self.layers:
            x = nnx.relu(layer(x))
        mu, log_std = jnp.split(self.out(x), 2, axis=-1)
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        base = distrax.MultivariateNormalDiag(mu, jnp.exp(log_std))
        return distrax.Transformed(base, distrax.Block(distrax.Tanh(), 1)), mu


class SACCritic(nnx.Module):
    """Twin Q networks on normalized (obs, action)."""

    def __init__(self, obs_dim, act_dim, hidden_dim, num_layers, *, rngs):
        in_dim = obs_dim + act_dim
        self.q1_layers, self.q1_out = _mlp(in_dim, hidden_dim, 1, num_layers, rngs)
        self.q2_layers, self.q2_out = _mlp(in_dim, hidden_dim, 1, num_layers, rngs)
        self.obs_mean = nnx.Variable(jnp.zeros(obs_dim))
        self.obs_std = nnx.Variable(jnp.ones(obs_dim))

    def __call__(self, obs, action):
        x0 = jnp.concatenate(
            [(obs - self.obs_mean[...]) / self.obs_std[...], action], axis=-1
        )
        qs = []
        for layers, out in (
            (self.q1_layers, self.q1_out),
            (self.q2_layers, self.q2_out),
        ):
            x = x0
            for layer in layers:
                x = nnx.relu(layer(x))
            qs.append(out(x)[..., 0])
        return qs[0], qs[1]


class SACPolicy(nnx.Module):
    """Rollout/eval adapter: ``(pi, value)`` like ``ActorCritic``.

    ``deterministic`` acts with tanh(mean), as SAC is usually evaluated.
    """

    def __init__(self, actor: SACActor, deterministic: bool):
        self.actor = actor
        self.deterministic = deterministic

    def __call__(self, obs):
        pi, mu = self.actor.dist(obs)
        if self.deterministic:
            pi = distrax.Independent(distrax.Deterministic(jnp.tanh(mu)), 1)
        return pi, jnp.zeros(obs.shape[:-1])


class SACState(NamedTuple):
    actor: nnx.State
    critic: nnx.State
    target: nnx.State
    log_alpha: jax.Array
    actor_opt: optax.OptState
    critic_opt: optax.OptState
    alpha_opt: optax.OptState
    target_entropy: jax.Array  # alpha is tuned toward this policy entropy


class SAC:
    """Graph definitions, optimizer and pure functions over :class:`SACState`."""

    def __init__(self, cfg: SACConfig, obs_dim: int, act_dim: int):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.actor_def, _ = nnx.split(self._actor(nnx.Rngs(0)))
        self.critic_def, _ = nnx.split(self._critic(nnx.Rngs(0)))
        self.tx = optax.adam(cfg.lr)
        self.target_entropy = (
            -float(act_dim) if cfg.target_entropy is None else cfg.target_entropy
        )

    def _actor(self, rngs):
        cfg = self.cfg
        return SACActor(
            self.obs_dim, self.act_dim, cfg.hidden_dim, cfg.num_layers, rngs=rngs
        )

    def _critic(self, rngs):
        cfg = self.cfg
        return SACCritic(
            self.obs_dim, self.act_dim, cfg.hidden_dim, cfg.num_layers, rngs=rngs
        )

    def init(self, key) -> SACState:
        k_actor, k_critic = jax.random.split(key)
        _, actor = nnx.split(self._actor(nnx.Rngs(k_actor)))
        _, critic = nnx.split(self._critic(nnx.Rngs(k_critic)))
        log_alpha = jnp.log(jnp.asarray(self.cfg.init_alpha, jnp.float32))
        return SACState(
            actor=actor,
            critic=critic,
            target=critic,
            log_alpha=log_alpha,
            actor_opt=self.tx.init(nnx.state(actor, nnx.Param)),
            critic_opt=self.tx.init(nnx.state(critic, nnx.Param)),
            alpha_opt=self.tx.init(log_alpha),
            target_entropy=jnp.asarray(self.target_entropy, jnp.float32),
        )

    def set_obs_stats(self, s: SACState, mean, std) -> SACState:
        """Normalize every network's obs input with these data statistics."""

        def put(state):
            state = jax.tree.map(lambda x: x, state)  # copy, then set in place
            state["obs_mean"] = state["obs_mean"].replace(mean)
            state["obs_std"] = state["obs_std"].replace(std)
            return state

        return s._replace(
            actor=put(s.actor), critic=put(s.critic), target=put(s.target)
        )

    def soft_reset(self, s: SACState, frac, key) -> SACState:
        """Moves the actor, critics and target critics ``frac`` of the way to a
        fresh init; temperature, optimizer states and obs stats are kept."""
        fresh = self.init(key)

        def mix(old, new):
            params, rest = nnx.split_state(old, nnx.Param, ...)
            new_params, _ = nnx.split_state(new, nnx.Param, ...)
            params = jax.tree.map(
                lambda a, b: (1 - frac) * a + frac * b, params, new_params
            )
            return nnx.merge_state(params, rest)

        return s._replace(
            actor=mix(s.actor, fresh.actor),
            critic=mix(s.critic, fresh.critic),
            target=mix(s.target, fresh.target),
        )

    def actor(self, actor_state) -> SACActor:
        return nnx.merge(self.actor_def, actor_state)

    def act(self, actor_state, obs, key):
        pi, _ = self.actor(actor_state).dist(obs)
        return pi.sample(seed=key)

    def update(self, s: SACState, batch, key) -> tuple[SACState, dict]:
        """One gradient step on a batch (obs, action, reward, next_obs, done)."""
        cfg = self.cfg
        obs, action, reward, next_obs, done = batch
        k_next, k_pi = jax.random.split(key)
        alpha = jnp.exp(s.log_alpha)

        next_a, next_logp = (
            self.actor(s.actor).dist(next_obs)[0].sample_and_log_prob(seed=k_next)
        )
        tq1, tq2 = nnx.merge(self.critic_def, s.target)(next_obs, next_a)
        target_q = reward + cfg.gamma * (1.0 - done) * (
            jnp.minimum(tq1, tq2) - alpha * next_logp
        )
        target_q = jax.lax.stop_gradient(target_q)

        c_params, c_rest = nnx.split_state(s.critic, nnx.Param, ...)

        def critic_loss(c_params):
            q1, q2 = nnx.merge(self.critic_def, c_params, c_rest)(obs, action)
            return ((q1 - target_q) ** 2).mean() + ((q2 - target_q) ** 2).mean(), q1

        (c_loss, q1), g = jax.value_and_grad(critic_loss, has_aux=True)(c_params)
        upd, critic_opt = self.tx.update(g, s.critic_opt, c_params)
        critic = nnx.merge_state(optax.apply_updates(c_params, upd), c_rest)
        critic_mod = nnx.merge(self.critic_def, critic)

        a_params, a_rest = nnx.split_state(s.actor, nnx.Param, ...)

        def actor_loss(a_params):
            pi, _ = nnx.merge(self.actor_def, a_params, a_rest).dist(obs)
            a, logp = pi.sample_and_log_prob(seed=k_pi)
            q = jnp.minimum(*critic_mod(obs, a))
            return (alpha * logp - q).mean(), logp

        (a_loss, logp), g = jax.value_and_grad(actor_loss, has_aux=True)(a_params)
        upd, actor_opt = self.tx.update(g, s.actor_opt, a_params)
        actor = nnx.merge_state(optax.apply_updates(a_params, upd), a_rest)

        def alpha_loss(log_alpha):
            return -(log_alpha * jax.lax.stop_gradient(logp + s.target_entropy)).mean()

        g = jax.grad(alpha_loss)(s.log_alpha)
        upd, alpha_opt = self.tx.update(g, s.alpha_opt, s.log_alpha)
        log_alpha = optax.apply_updates(s.log_alpha, upd)

        target = jax.tree.map(
            lambda t, c: (1 - cfg.tau) * t + cfg.tau * c, s.target, critic
        )
        new = SACState(
            actor=actor,
            critic=critic,
            target=target,
            log_alpha=log_alpha,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            alpha_opt=alpha_opt,
            target_entropy=s.target_entropy,
        )
        metrics = {
            "critic_loss": c_loss,
            "actor_loss": a_loss,
            "alpha": alpha,
            "q": q1.mean(),
            "entropy": -logp.mean(),
        }
        return new, metrics
