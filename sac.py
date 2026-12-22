"""Soft Actor-Critic (Haarnoja et al. 2018, auto-tuned temperature) for MBPO.

Training is functional over ``nnx.split`` states so the seed and config axes
can be ``jax.vmap``-ed; :class:`SACPolicy` wraps the actor for the shared
rollout/evaluation code, which calls ``network(obs) -> (pi, value)``.
"""

from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


def _mlp(in_dim, hidden, out_dim, num_layers, rngs, out_scale=1.0):
    dims = [in_dim] + [hidden] * num_layers
    layers = [nnx.Linear(a, b, rngs=rngs) for a, b in zip(dims[:-1], dims[1:])]
    out = nnx.Linear(
        dims[-1],
        out_dim,
        kernel_init=nnx.initializers.variance_scaling(
            out_scale, "fan_avg", "uniform"
        ),
        rngs=rngs,
    )
    return nnx.List(layers), out


class SACActor(nnx.Module):
    """Tanh-squashed diagonal Gaussian; normalizes obs with stored data stats.

    ``action_low``/``action_high``: the tanh output is mapped affinely onto these
    bounds, so actions are in the env's units (None: [-1, 1], for callers that
    rescale at the env themselves)."""

    def __init__(
        self, obs_dim, act_dim, hidden_dim, num_layers, *, rngs,
        action_low=None, action_high=None,
    ):
        self.layers, self.out = _mlp(obs_dim, hidden_dim, 2 * act_dim, num_layers, rngs)
        self.obs_mean = nnx.Variable(jnp.zeros(obs_dim))
        self.obs_std = nnx.Variable(jnp.ones(obs_dim))
        def bound(x, default):  # scalar or per-dim bounds -> act_dim floats
            x = default if x is None else x
            return tuple(map(float, np.broadcast_to(np.asarray(x), (act_dim,))))

        low, high = bound(action_low, -1.0), bound(action_high, 1.0)
        # Static (graphdef) tuples: not state, never trained.
        self.scale = tuple((h - lo) / 2 for lo, h in zip(low, high))
        self.shift = tuple((h + lo) / 2 for lo, h in zip(low, high))

    def _squash(self):
        tanh = distrax.Tanh()
        if all(s == 1.0 for s in self.scale) and all(c == 0.0 for c in self.shift):
            return tanh
        affine = distrax.ScalarAffine(jnp.asarray(self.shift), jnp.asarray(self.scale))
        return distrax.Chain([affine, tanh])

    def dist(self, obs):
        x = (obs - self.obs_mean[...]) / self.obs_std[...]
        for layer in self.layers:
            x = nnx.relu(layer(x))
        mu, log_std = jnp.split(self.out(x), 2, axis=-1)
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        base = distrax.MultivariateNormalDiag(mu, jnp.exp(log_std))
        return distrax.Transformed(base, distrax.Block(self._squash(), 1)), mu

    def mean_action(self, obs):
        """The deterministic action, squash(mean), in the actor's action units."""
        return self._squash().forward(self.dist(obs)[1])


class SACCritic(nnx.Module):
    """Twin Q networks on normalized (obs, action)."""

    def __init__(self, obs_dim, act_dim, hidden_dim, num_layers, *, rngs):
        self.q1_layers, self.q1_out = _mlp(
            obs_dim + act_dim, hidden_dim, 1, num_layers, rngs
        )
        self.q2_layers, self.q2_out = _mlp(
            obs_dim + act_dim, hidden_dim, 1, num_layers, rngs
        )
        self.obs_mean = nnx.Variable(jnp.zeros(obs_dim))
        self.obs_std = nnx.Variable(jnp.ones(obs_dim))

    def __call__(self, obs, action):
        x0 = jnp.concatenate(
            [(obs - self.obs_mean[...]) / self.obs_std[...], action], axis=-1
        )
        qs = []
        for layers, out in ((self.q1_layers, self.q1_out), (self.q2_layers, self.q2_out)):
            x = x0
            for layer in layers:
                x = nnx.relu(layer(x))
            qs.append(out(x)[..., 0])
        return qs[0], qs[1]


class SACValue(nnx.Module):
    """V(s) on normalized obs: InAC's value baseline (offline pretraining only)."""

    def __init__(self, obs_dim, hidden_dim, num_layers, *, rngs):
        self.layers, self.out = _mlp(obs_dim, hidden_dim, 1, num_layers, rngs)
        self.obs_mean = nnx.Variable(jnp.zeros(obs_dim))
        self.obs_std = nnx.Variable(jnp.ones(obs_dim))

    def __call__(self, obs):
        x = (obs - self.obs_mean[...]) / self.obs_std[...]
        for layer in self.layers:
            x = nnx.relu(layer(x))
        return self.out(x)[..., 0]


class InACAux(NamedTuple):
    """InAC-only networks: behaviour policy (a SACActor) and V(s)."""

    beh: nnx.State
    value: nnx.State
    beh_opt: optax.OptState
    value_opt: optax.OptState


class SACPolicy(nnx.Module):
    """Rollout/eval adapter: ``(pi, value)`` like ``ActorCritic``.

    ``deterministic`` acts with squash(mean), as SAC is usually evaluated.
    """

    def __init__(self, actor: SACActor, deterministic: bool, uniform: bool = False):
        self.actor = actor
        self.deterministic = deterministic
        self.uniform = uniform  # uniform-random actions over the actor's bounds

    def __call__(self, obs):
        pi, mu = self.actor.dist(obs)
        if self.uniform:
            # the action space [shift - scale, shift + scale] (squash(+-1) would be
            # tanh(+-1) = +-0.76 of it)
            shift, scale = jnp.asarray(self.actor.shift), jnp.asarray(self.actor.scale)
            lo, hi = jnp.broadcast_to(shift - scale, mu.shape), jnp.broadcast_to(shift + scale, mu.shape)
            pi = distrax.Independent(distrax.Uniform(lo, hi), 1)
        if self.deterministic:
            pi = distrax.Independent(
                distrax.Deterministic(self.actor._squash().forward(mu)), 1
            )
        return pi, jnp.zeros(obs.shape[:-1])


class SACState(NamedTuple):
    actor: nnx.State
    critic: nnx.State
    target: nnx.State
    log_alpha: jax.Array
    actor_opt: optax.OptState
    critic_opt: optax.OptState
    alpha_opt: optax.OptState


class SAC:
    """Graph definitions, optimizers and pure update functions."""

    def __init__(self, cfg, obs_dim, act_dim, action_low=None, action_high=None):
        self.cfg = cfg
        self.act_dim = act_dim
        rngs = nnx.Rngs(0)
        self.actor_def, _ = nnx.split(
            SACActor(
                obs_dim, act_dim, cfg.hidden_dim, cfg.num_layers, rngs=rngs,
                action_low=action_low, action_high=action_high,
            )
        )
        self.critic_def, _ = nnx.split(
            SACCritic(obs_dim, act_dim, cfg.hidden_dim, cfg.num_layers, rngs=rngs)
        )
        self.value_def, _ = nnx.split(
            SACValue(obs_dim, cfg.hidden_dim, cfg.num_layers, rngs=rngs)
        )
        self.obs_dim = obs_dim
        self.tx = optax.adam(cfg.lr)
        self.target_entropy = (
            -float(act_dim) if cfg.target_entropy is None else cfg.target_entropy
        )

    def init(self, key) -> SACState:
        k1, k2 = jax.random.split(key)
        cfg = self.cfg
        _, actor = nnx.split(
            SACActor(
                self.obs_dim,
                self.act_dim,
                cfg.hidden_dim,
                cfg.num_layers,
                rngs=nnx.Rngs(k1),
            )
        )
        _, critic = nnx.split(
            SACCritic(
                self.obs_dim,
                self.act_dim,
                cfg.hidden_dim,
                cfg.num_layers,
                rngs=nnx.Rngs(k2),
            )
        )
        log_alpha = jnp.log(jnp.asarray(cfg.init_alpha, jnp.float32))
        return SACState(
            actor=actor,
            critic=critic,
            target=critic,
            log_alpha=log_alpha,
            actor_opt=self.tx.init(nnx.state(actor, nnx.Param)),
            critic_opt=self.tx.init(nnx.state(critic, nnx.Param)),
            alpha_opt=self.tx.init(log_alpha),
        )

    def set_obs_stats(self, s: SACState, mean, std) -> SACState:
        put = lambda state: _put_stats(state, mean, std)
        return s._replace(
            actor=put(s.actor), critic=put(s.critic), target=put(s.target)
        )

    # --- InAC offline pretraining (Xiao et al. 2023) on the SAC networks ----

    def init_inac(self, key, mean, std) -> InACAux:
        k1, k2 = jax.random.split(key)
        cfg = self.cfg
        _, beh = nnx.split(
            SACActor(
                self.obs_dim, self.act_dim, cfg.hidden_dim, cfg.num_layers,
                rngs=nnx.Rngs(k1),
            )
        )
        _, value = nnx.split(
            SACValue(self.obs_dim, cfg.hidden_dim, cfg.num_layers, rngs=nnx.Rngs(k2))
        )
        beh, value = _put_stats(beh, mean, std), _put_stats(value, mean, std)
        return InACAux(
            beh=beh,
            value=value,
            beh_opt=self.tx.init(nnx.state(beh, nnx.Param)),
            value_opt=self.tx.init(nnx.state(value, nnx.Param)),
        )

    def inac_update(self, s: SACState, aux: InACAux, batch, key, tau,
                    eps=1e-8, exp_threshold=1e4):
        """One InAC step (inac.inac_update): behaviour policy, V, Q, pi, target.

        Same losses as the official code, on SAC's tanh-squashed actor: Q and V
        bootstrap with E_pi[min Q_targ - tau log pi]; pi maximises the in-sample
        softmax-weighted log-likelihood of dataset actions. Dataset actions are
        clipped to +-(1 - 1e-3) so their tanh-Gaussian log-probabilities stay
        finite. The temperature is the fixed ``tau``.
        """
        cfg = self.cfg
        obs, action, reward, next_obs, done = batch
        a_data = jnp.clip(action, -0.999, 0.999)
        k_v, k_q = jax.random.split(key)
        actor = self.actor(s.actor)
        target = nnx.merge(self.critic_def, s.target)

        def step(state, opt, loss_fn):
            p, rest = _split_params(state)
            (loss, aux_out), g = jax.value_and_grad(loss_fn, has_aux=True)(p, rest)
            upd, opt = self.tx.update(g, opt, p)
            return _merge_params(optax.apply_updates(p, upd), rest), opt, loss, aux_out

        # Behaviour policy: maximum likelihood on dataset actions.
        def beh_loss(p, rest):
            dist = nnx.merge(self.actor_def, p, rest).dist(obs)[0]
            return -dist.log_prob(a_data).mean(), None

        beh, beh_opt, l_beh, _ = step(aux.beh, aux.beh_opt, beh_loss)

        a_pi, logp_pi = actor.dist(obs)[0].sample_and_log_prob(seed=k_v)
        v_target = jax.lax.stop_gradient(jnp.minimum(*target(obs, a_pi)) - tau * logp_pi)

        def value_loss(p, rest):
            v = nnx.merge(self.value_def, p, rest)(obs)
            return (0.5 * (v - v_target) ** 2).mean(), None

        value, value_opt, l_v, _ = step(aux.value, aux.value_opt, value_loss)

        next_a, next_logp = actor.dist(next_obs)[0].sample_and_log_prob(seed=k_q)
        q_target = jax.lax.stop_gradient(
            reward
            + cfg.gamma * (1.0 - done) * (jnp.minimum(*target(next_obs, next_a)) - tau * next_logp)
        )

        def critic_loss(p, rest):
            q1, q2 = nnx.merge(self.critic_def, p, rest)(obs, action)
            return ((q1 - q_target) ** 2).mean() + ((q2 - q_target) ** 2).mean(), q1

        critic, critic_opt, l_q, q1 = step(s.critic, s.critic_opt, critic_loss)

        # In-sample softmax weights from the updated Q, V and behaviour policy.
        q_new = jnp.minimum(*nnx.merge(self.critic_def, critic)(obs, action))
        v_new = nnx.merge(self.value_def, value)(obs)
        beh_logp = nnx.merge(self.actor_def, beh).dist(obs)[0].log_prob(a_data)
        weight = jax.lax.stop_gradient(
            jnp.clip(jnp.exp((q_new - v_new) / tau - beh_logp), eps, exp_threshold)
        )

        def actor_loss(p, rest):
            dist = nnx.merge(self.actor_def, p, rest).dist(obs)[0]
            return -(weight * dist.log_prob(a_data)).mean(), None

        actor_s, actor_opt, l_pi, _ = step(s.actor, s.actor_opt, actor_loss)

        new_target = jax.tree.map(
            lambda t, c: (1 - cfg.tau) * t + cfg.tau * c, s.target, critic
        )
        s = s._replace(
            actor=actor_s, critic=critic, target=new_target,
            actor_opt=actor_opt, critic_opt=critic_opt,
        )
        aux = InACAux(beh=beh, value=value, beh_opt=beh_opt, value_opt=value_opt)
        metrics = {
            "inac_beh_loss": l_beh, "inac_value_loss": l_v, "inac_critic_loss": l_q,
            "inac_actor_loss": l_pi, "inac_q": q1.mean(), "inac_weight": weight.mean(),
        }
        return s, aux, metrics

    def actor(self, actor_state) -> SACActor:
        return nnx.merge(self.actor_def, actor_state)

    def act(self, actor_state, obs, key):
        pi, _ = self.actor(actor_state).dist(obs)
        return pi.sample(seed=key)

    def update(self, s: SACState, batch, key, train_actor: bool = True, bc=None, target_entropy=None) -> tuple[SACState, dict]:
        """One gradient step on a batch (obs, action, reward, next_obs, done)."""
        cfg = self.cfg
        obs, action, reward, next_obs, done = batch
        k_next, k_pi = jax.random.split(key)
        alpha = jnp.exp(s.log_alpha)

        next_a, next_logp = self.actor(s.actor).dist(next_obs)[0].sample_and_log_prob(
            seed=k_next
        )
        tq1, tq2 = nnx.merge(self.critic_def, s.target)(next_obs, next_a)
        target_q = reward + cfg.gamma * (1.0 - done) * (
            jnp.minimum(tq1, tq2) - alpha * next_logp
        )
        target_q = jax.lax.stop_gradient(target_q)

        params, rest = _split_params(s.critic)

        def critic_loss(params):
            q1, q2 = nnx.merge(self.critic_def, params, rest)(obs, action)
            return ((q1 - target_q) ** 2).mean() + ((q2 - target_q) ** 2).mean(), q1

        (c_loss, q1), g = jax.value_and_grad(critic_loss, has_aux=True)(params)
        upd, critic_opt = self.tx.update(g, s.critic_opt, params)
        params = optax.apply_updates(params, upd)
        critic = _merge_params(params, rest)

        a_params, a_rest = _split_params(s.actor)
        critic_mod = nnx.merge(self.critic_def, critic)

        def actor_loss(a_params):
            actor = nnx.merge(self.actor_def, a_params, a_rest)
            pi, _ = actor.dist(obs)
            a, logp = pi.sample_and_log_prob(seed=k_pi)
            q = jnp.minimum(*critic_mod(obs, a))
            loss = (alpha * logp - q).mean()
            if bc is not None:  # TD3+BC: mean|Q| / bc_alpha * ||squash(mu(s)) - a_data||^2
                bc_obs, bc_act, *bc_w = bc  # optional third entry: weight in place of 1/bc_alpha
                mu = actor.mean_action(bc_obs)
                w = jax.lax.stop_gradient(jnp.abs(q).mean()) * (bc_w[0] if bc_w else 1 / cfg.bc_alpha)
                loss = loss + w * ((mu - bc_act) ** 2).sum(-1).mean()
            return loss, logp

        if train_actor:
            (a_loss, logp), g = jax.value_and_grad(actor_loss, has_aux=True)(a_params)
            upd, actor_opt = self.tx.update(g, s.actor_opt, a_params)
            if cfg.actor_lr_scale != 1.0:  # Adam state is lr-free: scale the step
                upd = jax.tree.map(lambda u: u * cfg.actor_lr_scale, upd)
            a_params = optax.apply_updates(a_params, upd)

            def alpha_loss(log_alpha):
                te = self.target_entropy if target_entropy is None else target_entropy
                ent = jax.lax.stop_gradient(logp + te)
                return -(log_alpha * ent).mean()

            _, g = jax.value_and_grad(alpha_loss)(s.log_alpha)
            upd, alpha_opt = self.tx.update(g, s.alpha_opt, s.log_alpha)
            log_alpha = optax.apply_updates(s.log_alpha, upd)
        else:  # critic warm-up: actor and temperature frozen
            a_loss, logp = actor_loss(a_params)
            actor_opt, alpha_opt, log_alpha = s.actor_opt, s.alpha_opt, s.log_alpha

        target = jax.tree.map(
            lambda t, c: (1 - cfg.tau) * t + cfg.tau * c, s.target, critic
        )
        new = SACState(
            actor=_merge_params(a_params, a_rest),
            critic=critic,
            target=target,
            log_alpha=log_alpha,
            actor_opt=actor_opt,
            critic_opt=critic_opt,
            alpha_opt=alpha_opt,
        )
        metrics = {
            "critic_loss": c_loss,
            "actor_loss": a_loss,
            "alpha": alpha,
            "q": q1.mean(),
            "entropy": -logp.mean(),
        }
        return new, metrics


def _put_stats(state, mean, std):
    state = jax.tree.map(lambda x: x, state)  # shallow copy
    state["obs_mean"] = state["obs_mean"].replace(mean)
    state["obs_std"] = state["obs_std"].replace(std)
    return state


def _split_params(state: nnx.State):
    return state.split(nnx.Param, ...)


def _merge_params(params, rest):
    return nnx.merge_state(params, rest)
