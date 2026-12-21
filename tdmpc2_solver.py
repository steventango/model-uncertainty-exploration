"""TD-MPC2 (Hansen et al. 2024, arXiv 2310.16828) learners and MPPI planners.

Follows the paper and the official code (github.com/nicklashansen/tdmpc2):

* Q: an ensemble of ``num_q`` MLPs (LayerNorm + Mish, 1% dropout after the
  first layer, zero-initialised output), discrete regression over ``num_bins``
  two-hot bins in symlog space, TD target ``r + gamma (1 - term) min(two random
  target Qs)(x', pi(x'))`` with EMA targets.
* Policy prior: tanh-squashed Gaussian maximising
  ``Q_avg / scale + entropy_coef * scaled_entropy``, ``scale`` a running
  (5%, 95%) percentile range of Q.
* MPPI over ``horizon`` steps: ``num_samples`` action sequences, ``num_pi_trajs``
  of them from the policy prior, ``iterations`` refits of a diagonal Gaussian to
  the ``num_elites`` best by ``sum_t gamma^t r_t + gamma^H Q_avg(x_H, pi(x_H))``,
  warm-started from the previous step's mean shifted by one.

Two variants of the model the planner rolls out:

* ``ExplicitTDMPC2`` / ``ExplicitPlanner``: our learned world model in
  observation space (``ModelEnvironment.step_env``: next obs from the model, the
  oracle reward/termination, plus ``beta`` times the model's uncertainty bonus).
  Q and the prior take observations. With no latent model the paper's H-step
  latent unroll has nothing to unroll, so their losses are one-step TD over
  uniformly sampled real transitions.
* ``LatentTDMPC2`` / ``LatentPlanner``: the paper's implicit model, an encoder to
  a SimNorm latent, latent dynamics, reward and termination heads (the official
  ``episodic`` variant), trained jointly with Q on H-step real sequences (joint
  embedding + reward + termination + value losses, ``rho``-weighted). Its reward
  head regresses the same ``alpha * r + beta * u(s, a)`` labels Q learns, ``u``
  from our world model on the real data.

Networks act in [-1, 1]; the planners map actions to the env's bounds.
"""

import itertools
from typing import Any, NamedTuple

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from config import TDMPC2Config
from model_env import ModelEnvState

_LOG_2PI_HALF = 0.9189385175704956
_INIT = nnx.initializers.truncated_normal(stddev=0.02)  # official weight_init


# --- networks ----------------------------------------------------------------


def simnorm(x, dim):
    """Softmax over groups of ``dim`` features (TD-MPC2's SimNorm)."""
    g = x.reshape(x.shape[:-1] + (-1, dim))
    return jax.nn.softmax(g, -1).reshape(x.shape)


class NormedLinear(nnx.Module):
    """Linear -> (dropout) -> LayerNorm -> Mish (or SimNorm), TD-MPC2's layer."""

    def __init__(self, in_dim, out_dim, *, rngs, dropout=0.0, simnorm_dim=0):
        self.linear = nnx.Linear(
            in_dim, out_dim, kernel_init=_INIT, bias_init=nnx.initializers.zeros, rngs=rngs
        )
        self.ln = nnx.LayerNorm(out_dim, rngs=rngs)
        self.dropout = dropout
        self.simnorm_dim = simnorm_dim

    def __call__(self, x, key=None):
        x = self.linear(x)
        if self.dropout and key is not None:
            keep = jax.random.bernoulli(key, 1.0 - self.dropout, x.shape)
            x = jnp.where(keep, x / (1.0 - self.dropout), 0.0)
        x = self.ln(x)
        return simnorm(x, self.simnorm_dim) if self.simnorm_dim else jax.nn.mish(x)


class MLP(nnx.Module):
    """NormedLinear hidden layers and a head (the official ``layers.mlp``): a
    linear head, zero-initialised if ``zero_out``, or a SimNorm NormedLinear."""

    def __init__(
        self, in_dim, hidden, out_dim, *, rngs, dropout=0.0, simnorm_dim=0, zero_out=False
    ):
        dims = [in_dim] + list(hidden)
        self.hidden = nnx.List(
            [
                NormedLinear(a, b, rngs=rngs, dropout=dropout * (i == 0))
                for i, (a, b) in enumerate(itertools.pairwise(dims))
            ]
        )
        if simnorm_dim:
            self.out = NormedLinear(dims[-1], out_dim, rngs=rngs, simnorm_dim=simnorm_dim)
        else:
            self.out = nnx.Linear(
                dims[-1],
                out_dim,
                kernel_init=nnx.initializers.zeros if zero_out else _INIT,
                bias_init=nnx.initializers.zeros,
                rngs=rngs,
            )

    def __call__(self, x, key=None):
        for i, layer in enumerate(self.hidden):
            x = layer(x, key if i == 0 else None)
        return self.out(x)


# --- discrete regression -------------------------------------------------------


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    return jnp.sign(x) * jnp.expm1(jnp.abs(x))


class _Common:
    """Two-hot regression, the policy prior and the Q ensemble on features ``x``
    (normalised obs for the explicit learner, latents for the latent one)."""

    def __init__(self, cfg: TDMPC2Config, feat_dim: int, act_dim: int, gamma: float):
        self.cfg = cfg
        self.feat_dim, self.act_dim = feat_dim, act_dim
        self.gamma = gamma
        self.pi_def, _ = nnx.split(self._pi_net(nnx.Rngs(0)))
        self.q_def, _ = nnx.split(self._q_net(nnx.Rngs(0)))
        clip = optax.clip_by_global_norm(cfg.grad_clip_norm)
        self.pi_tx = optax.chain(clip, optax.adam(cfg.lr, eps=1e-5))
        self.bins = jnp.linspace(cfg.vmin, cfg.vmax, cfg.num_bins)
        self.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)

    def _pi_net(self, rngs):
        c = self.cfg
        return MLP(self.feat_dim, [c.mlp_dim] * 2, 2 * self.act_dim, rngs=rngs)

    def _q_net(self, rngs):
        c = self.cfg
        return MLP(
            self.feat_dim + self.act_dim, [c.mlp_dim] * 2, c.num_bins,
            rngs=rngs, dropout=c.dropout, zero_out=True,
        )

    def _init_pi_q(self, key):
        k_pi, k_q = jax.random.split(key)
        _, pi = nnx.split(self._pi_net(nnx.Rngs(k_pi)))
        qs = jax.vmap(lambda k: nnx.split(self._q_net(nnx.Rngs(k)))[1])(
            jax.random.split(k_q, self.cfg.num_q)
        )
        return pi, qs

    # -- two-hot ------------------------------------------------------------

    def two_hot(self, x):
        cfg = self.cfg
        x = jnp.clip(symlog(x), cfg.vmin, cfg.vmax)
        pos = (x - cfg.vmin) / self.bin_size
        idx = jnp.floor(pos)
        off = pos - idx
        idx = idx.astype(jnp.int32)
        lo = jax.nn.one_hot(idx, cfg.num_bins) * (1.0 - off)[..., None]
        # The official code wraps idx + 1 modulo num_bins; at vmax off is 0.
        hi = jax.nn.one_hot((idx + 1) % cfg.num_bins, cfg.num_bins) * off[..., None]
        return lo + hi

    def symexp_mean(self, probs):
        return symexp(jnp.sum(probs * self.bins, -1))

    def two_hot_inv(self, logits):
        return self.symexp_mean(jax.nn.softmax(logits, -1))

    def soft_ce(self, logits, target):
        return -jnp.sum(self.two_hot(target) * jax.nn.log_softmax(logits, -1), -1)

    # -- policy prior and Q -----------------------------------------------------

    def pi(self, pi_state, x, key):
        """(action, mean action, scaled entropy) at features ``x``."""
        cfg = self.cfg
        mean, log_std = jnp.split(nnx.merge(self.pi_def, pi_state)(x), 2, -1)
        dif = cfg.log_std_max - cfg.log_std_min
        log_std = cfg.log_std_min + 0.5 * dif * (jnp.tanh(log_std) + 1.0)
        eps = jax.random.normal(key, mean.shape)
        log_prob = jnp.sum(-0.5 * eps**2 - log_std - _LOG_2PI_HALF, -1)
        scaled_log_prob = log_prob * self.act_dim
        action = jnp.tanh(mean + eps * jnp.exp(log_std))
        log_prob = log_prob - jnp.sum(jnp.log(jax.nn.relu(1.0 - action**2) + 1e-6), -1)
        entropy_scale = scaled_log_prob / (log_prob + 1e-8)
        return action, jnp.tanh(mean), -log_prob * entropy_scale

    def q_logits(self, qs_state, x, action, key=None):
        """(num_q, ..., num_bins); ``key`` turns dropout on (training)."""
        xa = jnp.concatenate([x, action], -1)
        if key is None:
            return jax.vmap(lambda st: nnx.merge(self.q_def, st)(xa))(qs_state)
        keys = jax.random.split(key, self.cfg.num_q)
        return jax.vmap(lambda st, k: nnx.merge(self.q_def, st)(xa, k))(qs_state, keys)

    def q_pair(self, qs_state, x, action, key, reduce, dropout_key=None):
        """min or mean of two randomly sub-sampled Qs (the official ``Q``)."""
        q = self.two_hot_inv(self.q_logits(qs_state, x, action, dropout_key))
        q = q[jax.random.permutation(key, self.cfg.num_q)[:2]]
        return q.min(0) if reduce == "min" else q.mean(0)

    def td_target(self, pi_state, target, next_x, reward, term, key):
        k_a, k_q = jax.random.split(key)
        a, _, _ = self.pi(pi_state, next_x, k_a)
        q = self.q_pair(target, next_x, a, k_q, "min")
        return jax.lax.stop_gradient(reward + self.gamma * (1.0 - term) * q)

    def pi_update(self, pi_state, pi_opt, qs, scale, xs, weights, key):
        """Policy step on features ``xs`` (T, N, d) with per-step ``weights`` (T,);
        the scale tracks Q at xs[0] (the official ``scale.update(qs[0])``)."""
        cfg = self.cfg
        qs = jax.lax.stop_gradient(qs)
        xs = jax.lax.stop_gradient(xs)
        k_a, k_q, k_d = jax.random.split(key, 3)

        def q_ent(p):
            a, _, ent = self.pi(p, xs, k_a)
            return self.q_pair(qs, xs, a, k_q, "avg", dropout_key=k_d), ent

        q_now, _ = q_ent(pi_state)
        lo, hi = jnp.percentile(jax.lax.stop_gradient(q_now[0]), jnp.array([5.0, 95.0]))
        scale = scale + cfg.tau * (jnp.maximum(hi - lo, 1.0) - scale)

        def loss(p):
            q, ent = q_ent(p)
            per_t = -(cfg.entropy_coef * ent + q / scale).mean(-1)
            return (per_t * weights).mean(), ent

        (l_pi, ent), g = jax.value_and_grad(loss, has_aux=True)(pi_state)
        upd, pi_opt = self.pi_tx.update(g, pi_opt, pi_state)
        pi_state = optax.apply_updates(pi_state, upd)
        return pi_state, pi_opt, scale, {"pi_loss": l_pi, "pi_scaled_entropy": ent.mean(), "pi_scale": scale}

    def ema(self, target, qs):
        return jax.tree.map(lambda t, q: t + self.cfg.tau * (q - t), target, qs)


# --- explicit: our world model -------------------------------------------------


class ExplicitState(NamedTuple):
    pi: nnx.State
    qs: nnx.State  # leading num_q axis
    target: nnx.State
    pi_opt: optax.OptState
    q_opt: optax.OptState
    scale: jax.Array


class ExplicitTDMPC2(_Common):
    """Q and the prior on observations; one-step TD on real transitions."""

    def __init__(self, cfg, obs_dim, act_dim, gamma):
        super().__init__(cfg, obs_dim, act_dim, gamma)
        self.q_tx = optax.chain(
            optax.clip_by_global_norm(cfg.grad_clip_norm), optax.adam(cfg.lr)
        )

    def init(self, key) -> ExplicitState:
        pi, qs = self._init_pi_q(key)
        return ExplicitState(
            pi, qs, qs, self.pi_tx.init(pi), self.q_tx.init(qs), jnp.ones(())
        )

    def update(self, s: ExplicitState, batch, key):
        """``batch``: (obs, action in [-1, 1], reward, next_obs, terminated)."""
        cfg = self.cfg
        obs, action, reward, next_obs, term = batch
        k_t, k_d, k_pi = jax.random.split(key, 3)
        td = self.td_target(s.pi, s.target, next_obs, reward, term, k_t)

        def q_loss(qs):
            logits = self.q_logits(qs, obs, action, k_d)
            ce = jax.vmap(lambda lg: self.soft_ce(lg, td))(logits)
            return cfg.value_coef * ce.mean(), logits

        (l_q, logits), g = jax.value_and_grad(q_loss, has_aux=True)(s.qs)
        upd, q_opt = self.q_tx.update(g, s.q_opt, s.qs)
        qs = optax.apply_updates(s.qs, upd)
        pi, pi_opt, scale, m_pi = self.pi_update(
            s.pi, s.pi_opt, qs, s.scale, obs[None], jnp.ones(1), k_pi
        )
        s = ExplicitState(pi, qs, self.ema(s.target, qs), pi_opt, q_opt, scale)
        return s, {
            "value_loss": l_q / cfg.value_coef,
            "q": self.two_hot_inv(logits).mean(),
            "td_target": td.mean(),
            "reward": reward.mean(),
            **m_pi,
        }


# --- latent: TD-MPC2's implicit model -------------------------------------------


class LatentState(NamedTuple):
    model: dict[str, Any]  # enc, dyn, rew, term, qs (qs: leading num_q axis)
    pi: nnx.State
    target: nnx.State
    model_opt: optax.OptState
    pi_opt: optax.OptState
    scale: jax.Array


def _param_groups(model):
    """optax.multi_transform labels: the encoder vs everything else."""
    return {
        name: jax.tree.map(lambda _, g="enc" if name == "enc" else "rest": g, part)
        for name, part in model.items()
    }


class LatentTDMPC2(_Common):
    """The paper's model: encoder, latent dynamics, reward, termination, Q."""

    def __init__(self, cfg, obs_dim, act_dim, gamma):
        super().__init__(cfg, cfg.latent_dim, act_dim, gamma)
        self.obs_dim = obs_dim
        r = nnx.Rngs(0)
        self.defs = {k: nnx.split(f(r))[0] for k, f in self._builders().items()}
        clip = optax.clip_by_global_norm(cfg.grad_clip_norm)
        self.model_tx = optax.chain(
            clip,
            optax.multi_transform(
                {"enc": optax.adam(cfg.lr * cfg.enc_lr_scale), "rest": optax.adam(cfg.lr)},
                _param_groups,
            ),
        )

    def _builders(self):
        c, L, A = self.cfg, self.cfg.latent_dim, self.act_dim
        return {
            "enc": lambda r: MLP(
                self.obs_dim, [c.enc_dim] * max(c.num_enc_layers - 1, 1), L,
                rngs=r, simnorm_dim=c.simnorm_dim,
            ),
            "dyn": lambda r: MLP(L + A, [c.mlp_dim] * 2, L, rngs=r, simnorm_dim=c.simnorm_dim),
            "rew": lambda r: MLP(L + A, [c.mlp_dim] * 2, c.num_bins, rngs=r, zero_out=True),
            "term": lambda r: MLP(L, [c.mlp_dim] * 2, 1, rngs=r),
        }

    def init(self, key) -> LatentState:
        keys = jax.random.split(key, 5)
        model = {
            k: nnx.split(f(nnx.Rngs(kk)))[1]
            for (k, f), kk in zip(self._builders().items(), keys[:4])
        }
        pi, qs = self._init_pi_q(keys[4])
        model["qs"] = qs
        return LatentState(
            model, pi, qs, self.model_tx.init(model), self.pi_tx.init(pi), jnp.ones(())
        )

    def net(self, m, name, *x):
        return nnx.merge(self.defs[name], m[name])(jnp.concatenate(x, -1) if len(x) > 1 else x[0])

    def encode(self, m, obs):
        return self.net(m, "enc", obs)

    def next(self, m, z, a):
        return self.net(m, "dyn", z, a)

    def reward(self, m, z, a):
        return self.two_hot_inv(self.net(m, "rew", z, a))

    def terminated(self, m, z):
        return jax.nn.sigmoid(self.net(m, "term", z)[..., 0]) > 0.5

    def update(self, s: LatentState, batch, key):
        """``batch``: obs (H, N, d), action (H, N, A) in [-1, 1], reward (H, N),
        next_obs (H, N, d), terminated (H, N): H consecutive real transitions."""
        cfg = self.cfg
        obs, action, reward, next_obs, term = batch
        H = action.shape[0]
        rho = cfg.rho ** jnp.arange(H)
        k_t, k_d, k_pi = jax.random.split(key, 3)
        next_z = jax.lax.stop_gradient(self.encode(s.model, next_obs))
        td = jax.vmap(
            lambda nz, r, t, k: self.td_target(s.pi, s.target, nz, r, t, k)
        )(next_z, reward, term, jax.random.split(k_t, H))

        def loss(m):
            def unroll(z, xs):
                a, nz = xs
                z = self.next(m, z, a)
                return z, (z, ((z - nz) ** 2).mean())

            z0 = self.encode(m, obs[0])
            _, (zs_next, cons) = jax.lax.scan(unroll, z0, (action, next_z))
            zs = jnp.concatenate([z0[None], zs_next])  # (H + 1, N, L)
            q_logits = self.q_logits(m["qs"], zs[:-1], action, k_d)  # (Q, H, N, bins)
            rew_logits = self.net(m, "rew", zs[:-1], action)
            term_logits = self.net(m, "term", zs[1:])[..., 0]
            consistency = (rho * cons).sum() / H
            reward_loss = (rho * self.soft_ce(rew_logits, reward).mean(-1)).sum() / H
            value_ce = jax.vmap(lambda lg: self.soft_ce(lg, td).mean(-1))(q_logits)  # (Q, H)
            value_loss = (rho * value_ce).sum() / (H * cfg.num_q)
            term_loss = optax.sigmoid_binary_cross_entropy(term_logits, term).mean()
            total = (
                cfg.consistency_coef * consistency
                + cfg.reward_coef * reward_loss
                + cfg.termination_coef * term_loss
                + cfg.value_coef * value_loss
            )
            aux = {
                "consistency_loss": consistency,
                "reward_loss": reward_loss,
                "termination_loss": term_loss,
                "value_loss": value_loss,
                "q": self.two_hot_inv(q_logits).mean(),
            }
            return total, (zs, aux)

        (total, (zs, aux)), g = jax.value_and_grad(loss, has_aux=True)(s.model)
        upd, model_opt = self.model_tx.update(g, s.model_opt, s.model)
        model = optax.apply_updates(s.model, upd)
        pi, pi_opt, scale, m_pi = self.pi_update(
            s.pi, s.pi_opt, model["qs"], s.scale, zs, cfg.rho ** jnp.arange(H + 1), k_pi
        )
        s = LatentState(model, pi, self.ema(s.target, model["qs"]), model_opt, pi_opt, scale)
        return s, {
            **aux,
            "total_loss": total,
            "td_target": td.mean(),
            "reward": reward.mean(),
            "termination_rate": term.mean(),
            **m_pi,
        }


# --- planning ----------------------------------------------------------------


def mppi(cfg, act_dim, prev_mean, key, pi_trajs, value):
    """MPPI as in the official ``_plan``: returns (action in [-1, 1] before the
    exploration noise, final mean (H, A), final std (H, A), best value).

    ``pi_trajs(key) -> (P, H, A)``: the prior's own sequences; ``value(acts (K, H,
    A), key) -> (K,)``: estimated returns.
    """
    H, K, P, A = cfg.horizon, cfg.num_samples, cfg.num_pi_trajs, act_dim
    k_pi, k_it, k_sel = jax.random.split(key, 3)
    pi_acts = pi_trajs(k_pi) if P else jnp.zeros((0, H, A))
    mean = jnp.concatenate([prev_mean[1:], jnp.zeros((1, A))])
    std = jnp.full((H, A), cfg.max_std)

    def iteration(carry, k):
        mean, std, _, _ = carry
        k_s, k_v = jax.random.split(k)
        r = jax.random.normal(k_s, (K - P, H, A))
        acts = jnp.concatenate([pi_acts, jnp.clip(mean + std * r, -1.0, 1.0)])
        v = jnp.nan_to_num(value(acts, k_v))
        elite_v, idx = jax.lax.top_k(v, cfg.num_elites)
        elites = acts[idx]  # (E, H, A)
        score = jnp.exp(cfg.temperature * (elite_v - elite_v.max()))
        score = score / score.sum()
        w = score[:, None, None]
        mean = (w * elites).sum(0) / (score.sum() + 1e-9)
        std = jnp.sqrt((w * (elites - mean) ** 2).sum(0) / (score.sum() + 1e-9))
        std = jnp.clip(std, cfg.min_std, cfg.max_std)
        return (mean, std, score, elites), elite_v.max()

    init = (mean, std, jnp.zeros(cfg.num_elites), jnp.zeros((cfg.num_elites, H, A)))
    (mean, std, score, elites), best = jax.lax.scan(
        iteration, init, jax.random.split(k_it, cfg.iterations)
    )
    a = elites[jax.random.categorical(k_sel, jnp.log(score)), 0]
    return a, mean, std, best[-1]


def cem(cfg, act_dim, prev_mean, key, value):
    """PETS's CEM (official handful-of-trials ``CEMOptimizer``): truncated-normal
    samples inside [-1, 1], top-``num_elites`` refit smoothed by ``cem_alpha``.
    Returns (first action of the final mean, final mean (H, A), final std, best
    elite value)."""
    H, K, A = cfg.horizon, cfg.num_samples, act_dim
    mean = jnp.concatenate([prev_mean[1:], jnp.zeros((1, A))])
    var = jnp.full((H, A), cfg.cem_init_std**2)

    def iteration(carry, k):
        mean, var = carry
        k_s, k_v = jax.random.split(k)
        # As the official code: shrink var so +-2 std stays inside the bounds.
        var_c = jnp.minimum(jnp.minimum(((mean + 1.0) / 2) ** 2, ((1.0 - mean) / 2) ** 2), var)
        r = jax.random.truncated_normal(k_s, -2.0, 2.0, (K, H, A))
        acts = mean + jnp.sqrt(var_c) * r
        v = jnp.nan_to_num(value(acts, k_v), nan=-jnp.inf)
        elite_v, idx = jax.lax.top_k(v, cfg.num_elites)
        elites = acts[idx]
        new_mean, new_var = elites.mean(0), elites.var(0)
        mean = cfg.cem_alpha * mean + (1 - cfg.cem_alpha) * new_mean
        var = cfg.cem_alpha * var + (1 - cfg.cem_alpha) * new_var
        return (mean, var), elite_v[0]

    (mean, var), best = jax.lax.scan(
        iteration, (mean, var), jax.random.split(key, cfg.iterations)
    )
    return mean[0], mean, jnp.sqrt(var), best[-1]


class _PlannerBase:
    def __init__(self, cfg, learner, low, high):
        self.cfg, self.td = cfg, learner
        self.shift = jnp.asarray((np.asarray(high) + np.asarray(low)) / 2, jnp.float32)
        self.half = jnp.asarray((np.asarray(high) - np.asarray(low)) / 2, jnp.float32)

    def to_env(self, a):
        return self.shift + self.half * a

    def from_env(self, a):
        return (a - self.shift) / self.half

    def plan(self, s, model, bounds, obs, prev_mean, key, alpha, beta, explore):
        """One decision: (action in env units, new prev_mean (H, A), best value).

        ``alpha``, ``beta``, ``explore`` are static."""
        k_plan, k_noise = jax.random.split(key)
        pi_trajs, value = self._rollouts(s, model, bounds, obs, k_plan, alpha, beta)
        if self.cfg.planner == "cem":
            a, mean, std, best = cem(self.cfg, self.td.act_dim, prev_mean, k_plan, value)
        else:
            a, mean, std, best = mppi(
                self.cfg, self.td.act_dim, prev_mean, k_plan, pi_trajs, value
            )
        if explore and self.cfg.planner == "mppi":  # PETS acts on the plan itself
            a = a + std[0] * jax.random.normal(k_noise, a.shape)
        return self.to_env(jnp.clip(a, -1.0, 1.0)), mean, best


class ExplicitPlanner(_PlannerBase):
    """Rolls out ``ModelEnvironment.step_env``: imagined reward ``alpha * r + beta
    * u``, obs clipped to ``bounds`` (obs_low, obs_high) when given. Every
    candidate keeps its own epistemic index and dynamics noise across MPPI
    iterations (common random numbers)."""

    def __init__(self, cfg, learner, model_env, env_params, low, high):
        super().__init__(cfg, learner, low, high)
        self.me = model_env
        # Built outside jit: default_params reads env_params with int().
        self.base_params = model_env.default_params.replace(env_params=env_params)

    def _rollouts(self, s, model, bounds, obs, key, alpha, beta):
        cfg, td, me = self.cfg, self.td, self.me
        H, K, P = cfg.horizon, cfg.num_samples, cfg.num_pi_trajs
        mparams = self.base_params.replace(model=model, alpha=alpha, beta=beta)
        if bounds is not None:
            mparams = mparams.replace(obs_low=bounds[0], obs_high=bounds[1])
        bonus = beta != 0.0  # skip computing u when its weight is 0
        k_z, k_dyn = jax.random.split(jax.random.fold_in(key, 1))
        n = cfg.num_particles
        zs = jax.vmap(lambda k: model.sample_index(k, me.samples))(
            jax.random.split(k_z, K * n)
        )
        zs = jax.tree.map(lambda x: x.reshape(K, n, *x.shape[1:]), zs)
        dyn_keys = jax.random.split(k_dyn, (K, n, H))
        disc_rate = td.gamma if cfg.terminal_value else 1.0

        def start(z):
            return ModelEnvState(
                obs=obs, terminated=jnp.bool_(False), time=0, z=z,
                last_action=me._zero_action, sim=None,
            )

        def step(state, a, k):
            _, state, r, term, _ = me.step_env(k, state, self.to_env(a), mparams, bonus=bonus)
            return state, r, term

        def act(o, k):
            return td.pi(s.pi, o, k)[0]

        def one_pi(z, keys, k):
            def body(state, xs):
                kd, kp = xs
                a = act(state.obs, kp)
                return step(state, a, kd)[0], a

            return jax.lax.scan(body, start(z), (keys, jax.random.split(k, H)))[1]

        def one_value(z, acts, keys, k):
            def body(carry, xs):
                state, g, disc, done = carry
                a, kd = xs
                state, r, term = step(state, a, kd)
                g = g + disc * (1.0 - done) * r
                return (state, g, disc * disc_rate, jnp.maximum(done, term.astype(jnp.float32))), None

            (state, g, disc, done), _ = jax.lax.scan(body, (start(z), 0.0, 1.0, 0.0), (acts, keys))
            if not cfg.terminal_value:
                return g
            k_a, k_q = jax.random.split(k)
            q = td.q_pair(s.qs, state.obs, act(state.obs, k_a), k_q, "avg")
            return g + disc * (1.0 - done) * q

        def particles_value(z, acts, keys, k):  # mean over the candidate's particles
            v = jax.vmap(one_value, in_axes=(0, None, 0, 0))(z, acts, keys, jax.random.split(k, n))
            return v.mean()

        def pi_trajs(k):
            sub = jax.tree.map(lambda x: x[:P, 0], zs)
            return jax.vmap(one_pi)(sub, dyn_keys[:P, 0], jax.random.split(k, P))

        def value(acts, k):
            return jax.vmap(particles_value)(zs, acts, dyn_keys, jax.random.split(k, K))

        return pi_trajs, value


class LatentPlanner(_PlannerBase):
    """Rolls out the learned latent model (the official ``_estimate_value``)."""

    def _rollouts(self, s, model, bounds, obs, key, alpha, beta):
        cfg, td = self.cfg, self.td
        H, K, P = cfg.horizon, cfg.num_samples, cfg.num_pi_trajs
        m = s.model
        z0 = td.encode(m, obs)

        def pi_trajs(k):
            def body(z, kk):
                a = td.pi(s.pi, z, kk)[0]
                return td.next(m, z, a), a

            z = jnp.broadcast_to(z0, (P,) + z0.shape)
            return jnp.swapaxes(jax.lax.scan(body, z, jax.random.split(k, H))[1], 0, 1)

        def value(acts, k):
            def body(carry, a):
                z, g, disc, done = carry
                r = td.reward(m, z, a)
                z = td.next(m, z, a)
                g = g + disc * (1.0 - done) * r
                done = jnp.maximum(done, td.terminated(m, z).astype(jnp.float32))
                return (z, g, disc * (td.gamma if cfg.terminal_value else 1.0), done), None

            z = jnp.broadcast_to(z0, (K,) + z0.shape)
            zeros = jnp.zeros(K)
            (z, g, disc, done), _ = jax.lax.scan(
                body, (z, zeros, 1.0, zeros), jnp.swapaxes(acts, 0, 1)
            )
            if not cfg.terminal_value:
                return g
            k_a, k_q = jax.random.split(k)
            q = td.q_pair(m["qs"], z, td.pi(s.pi, z, k_a)[0], k_q, "avg")
            return g + disc * (1.0 - done) * q

        return pi_trajs, value


class MPCPolicy(nnx.Module):
    """Rollout/eval adapter, ``(pi, value)`` like ``ActorCritic``: plans every call.

    Every array attribute has the seed axis leading (the rollout ``nnx.vmap``s
    over it). ``prev_mean`` (num_envs, H, A) carries the MPPI warm start between
    real steps and ``key`` the planner's randomness (raw key data); both update in
    place inside the rollout's ``nnx.scan``. The warm start is not reset at
    episode boundaries (the official code resets it at t0); MPPI's first
    iteration still samples around it with the full ``max_std``.
    """

    def __init__(
        self, planner, s, model, bounds, prev_mean, key_data,
        alpha: float, beta: float, explore: bool, uniform: bool = False,
    ):
        self.planner = planner  # static
        self.model = model
        self.s = nnx.data(s)
        self.bounds = nnx.data(bounds)  # (obs_low, obs_high) or None
        self.prev_mean = nnx.Variable(prev_mean)
        self.key = nnx.Variable(key_data)
        self.alpha, self.beta = float(alpha), float(beta)
        self.explore, self.uniform = explore, uniform

    def __call__(self, obs):
        p = self.planner
        value = jnp.zeros(obs.shape[:-1])
        if self.uniform:  # seed steps: uniform random actions
            ones = jnp.ones(obs.shape[:-1] + (p.td.act_dim,))
            return distrax.Independent(distrax.Uniform(p.to_env(-ones), p.to_env(ones)), 1), value
        key, sub = jax.random.split(jax.random.wrap_key_data(self.key[...]))
        self.key[...] = jax.random.key_data(key)
        keys = jax.random.split(sub, obs.shape[0])
        action, mean, _ = jax.vmap(
            lambda o, pm, k: p.plan(
                self.s, self.model, self.bounds, o, pm, k,
                self.alpha, self.beta, self.explore,
            )
        )(obs, self.prev_mean[...], keys)
        self.prev_mean[...] = mean
        return distrax.Independent(distrax.Deterministic(action), 1), value
