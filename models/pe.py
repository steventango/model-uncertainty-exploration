"""MBPO's probabilistic ensemble (Janner et al. 2019; jannerm/mbpo bnn.py/constructor.py).

``num_nets`` members, each ``num_layers`` x ``hidden_dim`` swish MLPs with a diagonal
Gaussian head over the normalized delta-obs; log-variance soft-clamped to learned
[min_logvar, max_logvar] (+0.01 (sum max - sum min) in the loss); per-layer L2
``weight_decays`` (wd * sum(W^2) / 2); Adam. Each retrain holds out
min(20%, 5000) random rows, trains members on independent random minibatches until no
member improves its holdout MSE by >1% for ``max_epochs_since_update`` epochs (or
``max_epochs``), restores each member's best-holdout weights and keeps the
``num_elites`` lowest-MSE members. A rollout's epistemic index is one elite (one-hot),
aleatoric noise is sampled from that member's Gaussian.

Differences from the official code: targets are normalized delta-obs (it regresses raw
[reward, delta-obs]); reward/termination come from the env's obs oracle. Adam's state
is kept across retrains as there. Each retrain draws every member's bootstrap (N_train
rows with replacement) once and reshuffles it each epoch, as bnn.py does.
"""

import itertools
from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from batching import make_compacting_while
from models.base import WorldModel, register_model


class PEModel(WorldModel):
    def __init__(
        self,
        in_features: int,
        obs_dim: int,
        act_dim: int | None,
        *,
        num_nets: int,
        num_elites: int,
        hidden_dim: int,
        num_layers: int,
        rngs: nnx.Rngs,
        raw_targets: bool = False,
    ):
        super().__init__(in_features, obs_dim, act_dim, predict_reward_terminated=False)
        self.raw_targets = raw_targets  # official: regress raw delta-obs (no output scaler)
        self.num_nets, self.num_elites, self.num_layers = num_nets, num_elites, num_layers
        dims = [in_features] + [hidden_dim] * num_layers + [2 * obs_dim]
        for i, (a, b) in enumerate(itertools.pairwise(dims)):
            # official init: truncated normal, std 1 / (2 sqrt(fan_in)); zero bias
            w = jax.random.truncated_normal(rngs.params(), -2.0, 2.0, (num_nets, a, b))
            setattr(self, f"w{i}", nnx.Param(w / (2.0 * jnp.sqrt(a))))
            setattr(self, f"b{i}", nnx.Param(jnp.zeros((num_nets, b))))
        self.max_logvar = nnx.Param(jnp.full((obs_dim,), 0.5, jnp.float32))
        self.min_logvar = nnx.Param(jnp.full((obs_dim,), -10.0, jnp.float32))
        self.elites = nnx.Variable(jnp.arange(num_elites))

    def update_stats(self, dataset, pointer):
        super().update_stats(dataset, pointer)
        if self.raw_targets:
            self.delta_obs_mean[...] = jnp.zeros_like(self.delta_obs_mean[...])
            self.delta_obs_std[...] = jnp.ones_like(self.delta_obs_std[...])

    # --- forward ---

    def forward_members(self, h):
        """h (num_nets, B, in_features): member e on its own rows -> (num_nets, B, out)."""
        for i in range(self.num_layers + 1):
            h = jnp.einsum("ebi,eio->ebo", h, getattr(self, f"w{i}")[...])
            h = h + getattr(self, f"b{i}")[...][:, None]
            if i < self.num_layers:
                h = jax.nn.swish(h)
        return h

    def predict_all(self, x):
        """x (in_features,) -> raw outputs (num_nets, 2 obs_dim), every member."""
        return self.forward_members(jnp.broadcast_to(x, (self.num_nets, 1) + x.shape))[:, 0]

    def _loc_scale(self, y):
        loc, raw = y[..., : self.obs_dim], y[..., self.obs_dim :]
        mx, mn = self.max_logvar[...], self.min_logvar[...]
        logvar = mx - jax.nn.softplus(mx - raw)
        logvar = mn + jax.nn.softplus(logvar - mn)
        return loc, logvar

    # --- WorldModel interface; an index is a one-hot over members ---

    @property
    def index_dim(self):
        return self.num_nets

    def sample_index(self, key, num_samples: int):
        e = self.elites[...][jax.random.randint(key, (num_samples,), 0, self.num_elites)]
        return jax.nn.one_hot(e, self.num_nets)

    def predict_sample(self, x, index):
        return index @ self.predict_all(x)

    def predict_mean(self, x):
        loc, _ = self._loc_scale(self.predict_all(x)[self.elites[...]])
        return loc.mean(0)

    def sample_delta(self, x, index, key):
        loc, logvar = self._loc_scale(self.predict_sample(x, index))
        return loc + jnp.exp(0.5 * logvar) * jax.random.normal(key, loc.shape)

    def nll(self, x, obs, next_obs):
        """Gaussian NLL of the normalized delta under the elites' moment-matched mixture."""
        loc, logvar = self._loc_scale(self.predict_all(x)[self.elites[...]])
        m = loc.mean(0)
        v = (jnp.exp(logvar) + loc**2).mean(0) - m**2
        t = self.normalize_delta_obs(next_obs - obs)
        return 0.5 * jnp.sum((t - m) ** 2 / v + jnp.log(2 * jnp.pi * v))

    def uncertainty(self, x, z, kind="std", reduce_output=True):
        """Disagreement across the elites (z unused): eig = ½ log(1 + Var_e[μ] / E_e[σ²])."""
        del z
        loc, logvar = self._loc_scale(self.predict_all(x)[self.elites[...]])
        if kind == "eig":
            u = 0.5 * jnp.log1p(loc.var(0) / jnp.exp(logvar).mean(0))
        else:
            u = loc.std(0)
        return u.sum(-1) if reduce_output else u


class PEOptState(nnx.Module):
    """Adam's state, kept across retrains (bnn.py builds its optimizer once)."""

    def __init__(self, opt_state):
        self.opt_state = nnx.Variable(opt_state)


def _is_member(x):  # per-member weights/biases lead with num_nets; logvar bounds do not
    return x.ndim >= 2


def _start(model: PEModel, opt: PEOptState, dataset, pointer, rngs: nnx.Rngs, cfg: dict):
    """One seed's fit up to the first epoch: ``(per_row, carry)`` for :func:`_epoch`."""
    model.update_stats(dataset, pointer)
    _, params, rest = nnx.split(model, nnx.Param, ...)
    E, N = model.num_nets, dataset.obs.shape[0]
    n, H, n_train, _ = _split_sizes(N, pointer, cfg)
    perm = jnp.argsort(jnp.where(jnp.arange(N) < n, jax.random.uniform(rngs(), (N,)), 2.0))
    # per-member bootstrap of the training rows, drawn once (rows >= n_train unused)
    boot = jax.random.randint(rngs(), (E, N), 0, n_train)
    if not cfg.get("BOOTSTRAP", True):  # every member on the same rows (own shuffles)
        boot = jnp.broadcast_to(jnp.arange(N) % n_train, (E, N))
    since = jnp.zeros(E, jnp.int32) if cfg.get("INDEPENDENT_STOP", False) else jnp.int32(0)
    data = (dataset.obs, dataset.action, dataset.info["final_observation"])
    carry = (params, opt.opt_state.get_value(), params, jnp.full(E, 1e10, jnp.float32), since,
             jnp.int32(0), rngs(), boot, jnp.zeros(()))
    return (rest, perm, data), carry


def _split_sizes(N: int, pointer, cfg: dict):
    """Rows, holdout rows, training rows and minibatches per epoch at ``pointer`` rows."""
    n = jnp.asarray(pointer)
    H = jnp.minimum((n * cfg["HOLDOUT_RATIO"]).astype(jnp.int32), min(cfg["MAX_HOLDOUT"], N))
    n_train = jnp.maximum(n - H, 1)
    return n, H, n_train, (n_train + cfg["BATCH_SIZE"] - 1) // cfg["BATCH_SIZE"]


def _running(carry, cfg: dict):
    since, ep = carry[4], carry[5]
    return (since <= cfg["MAX_EPOCHS_SINCE_UPDATE"]).any() & (ep < cfg["MAX_EPOCHS"])


def _epoch(graphdef, pointer, per_row, carry, cfg: dict):
    """One seed's epoch: a shuffled pass over the training rows, then the holdout."""
    rest, perm, (obs_rows, act_rows, next_rows) = per_row
    p, o, best_p, best, since, ep, key, boot, _ = carry
    model = nnx.merge(graphdef, p, rest)
    E, B, N = model.num_nets, cfg["BATCH_SIZE"], perm.shape[0]
    HM = min(cfg["MAX_HOLDOUT"], N)  # static holdout slots
    _, H, n_train, steps_per_epoch = _split_sizes(N, pointer, cfg)
    hold_w = (jnp.arange(HM) < H).astype(jnp.float32)
    valid = jnp.arange(N) < n_train
    indep = cfg.get("INDEPENDENT_STOP", False)
    wds = cfg["WEIGHT_DECAYS"]
    tx = optax.adam(cfg["LR"])

    def xy(idx):
        obs, act = obs_rows[idx], act_rows[idx]
        x = model.normalize_input(model.build_input(obs, act))
        y = model.normalize_delta_obs(next_rows[idx] - obs)
        return x, y

    def loss_fn(p, xb, yb):  # xb (E, B, in): member e on its own bootstrap rows
        m = nnx.merge(graphdef, p, rest)
        loc, logvar = m._loc_scale(m.forward_members(xb))
        nll = ((loc - yb) ** 2 * jnp.exp(-logvar) + logvar).mean((1, 2)).sum()
        reg = 0.01 * (p["max_logvar"][...].sum() - p["min_logvar"][...].sum())
        l2 = sum(wds[i] * 0.5 * jnp.sum(p[f"w{i}"][...] ** 2) for i in range(model.num_layers + 1))
        return nll + reg + l2, nll / E

    def holdout_mse(p):
        m = nnx.merge(graphdef, p, rest)
        xh, yh = xy(perm[:HM])
        y = m.forward_members(jnp.broadcast_to(xh, (E,) + xh.shape))
        se = ((y[..., : model.obs_dim] - yh[None]) ** 2).mean(-1)
        return (se * hold_w).sum(-1) / jnp.maximum(hold_w.sum(), 1.0)

    key, k = jax.random.split(key)
    active = since <= cfg["MAX_EPOCHS_SINCE_UPDATE"]  # (E,) if indep, else scalar
    # shuffle each member's bootstrap rows (bnn.py shuffle_rows)
    order = jnp.argsort(jnp.where(valid, jax.random.uniform(k, (E, N)), 2.0), axis=1)
    boot = jnp.take_along_axis(boot, order, axis=1)

    def step(i, c):
        p, o, _ = c
        r = jax.lax.dynamic_slice_in_dim(boot, i * B, B, axis=1)  # (E, B)
        xb, yb = xy(perm[H + r])
        (_, nll), g = jax.value_and_grad(loss_fn, has_aux=True)(p, xb, yb)
        upd, o = tx.update(g, o, p)
        if indep:  # a member that has stopped keeps its weights
            upd = jax.tree.map(lambda u, q: u * active.reshape((E,) + (1,) * (q.ndim - 1)).astype(u.dtype) if _is_member(q) else u, upd, p)
        return optax.apply_updates(p, upd), o, nll

    p, o, tl = jax.lax.fori_loop(0, steps_per_epoch, step, (p, o, jnp.zeros(())))
    mse = holdout_mse(p)
    improved = (best - mse) / best > 0.01
    keep = lambda q: improved.reshape((E,) + (1,) * (q.ndim - 1))
    best_p = jax.tree.map(lambda b, q: jnp.where(keep(q), q, b) if _is_member(q) else q, best_p, p)
    best = jnp.where(improved, mse, best)
    since = jnp.where(improved, 0, since + 1) if indep else jnp.where(improved.any(), 0, since + 1)
    return p, o, best_p, best, since, ep + 1, key, boot, tl


def _finish(model: PEModel, opt: PEOptState, carry):
    p, o, best_p, best, _, ep, _, _, tl = carry
    # each member's best-holdout weights (bnn.py _set_state); bounds keep their last value
    p = jax.tree.map(lambda b, q: b if _is_member(q) else q, best_p, p)
    nnx.update(model, p)
    opt.opt_state.set_value(o)
    model.elites[...] = jnp.argsort(best)[: model.num_elites]
    return {
        "loss": tl[None],
        "holdout_mse": jnp.sort(best)[: model.num_elites].mean()[None],
        "epochs": ep.astype(jnp.float32)[None],
    }


def _make_batched_model(model_config, in_features, obs_dim, out_features, act_dim, keys,
                        predict_reward_terminated: bool = True, head: str = "gaussian"):
    del out_features, head  # fixed: Gaussian over the obs_dim delta
    if predict_reward_terminated:
        raise NotImplementedError("pe models next-obs only: reward/termination from the obs oracle")

    @nnx.vmap
    def build(key):
        m = PEModel(
            in_features, obs_dim, act_dim,
            num_nets=model_config["NUM_NETS"], num_elites=model_config["NUM_ELITES"],
            hidden_dim=model_config["HIDDEN_DIM"], num_layers=model_config["NUM_LAYERS"],
            rngs=nnx.Rngs(key), raw_targets=model_config.get("RAW_TARGETS", False),
        )
        params = nnx.state(m, nnx.Param)
        return m, PEOptState(optax.adam(model_config["LR"]).init(params))

    return build(keys)


def _make_batched_train_model(update_steps, minibatch_size, config):
    del update_steps, minibatch_size  # early stopping and config["BATCH_SIZE"] instead
    start = nnx.jit(nnx.vmap(
        lambda m, o, d, ptr, r: _start(m, o, d, ptr, r, config), in_axes=(0, 0, 0, None, 0)
    ))
    finish = nnx.jit(nnx.vmap(_finish))
    fits = {}  # the compacting loop per model graph definition (one, in practice)

    def train_fn(model, train_state, dataset, pointer, rngs):
        per_row, carry = start(model, train_state, dataset, pointer, rngs)
        graphdef = nnx.split(model, nnx.Param, ...)[0]
        if graphdef not in fits:
            fits[graphdef] = make_compacting_while(
                partial(_running, cfg=config), partial(_epoch, graphdef, cfg=config)
            )
        return finish(model, train_state, fits[graphdef](pointer, per_row, carry))

    return train_fn


register_model("pe")({"make_batched_model": _make_batched_model,
                      "make_batched_train_model": _make_batched_train_model})
