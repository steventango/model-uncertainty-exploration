"""Faithful MBPO (Janner et al. 2019) on Gymnasium-v5 MJX tasks, with an optional
Minari jumpstart.

Follows the official HalfCheetah config (jannerm/mbpo examples/config/halfcheetah/0.py
and mbpo/algorithms/mbpo.py):
  * model: bootstrap ensemble of 7 probabilistic Gaussian MLPs (4x200 swish),
    predicting [reward, delta obs]; learned log-variance bounds; per-layer
    weight decay; 20% holdout (<= 5000) with early stopping after 5 epochs
    without >1% improvement; the 5 best on holdout MSE are the elites.
  * every 250 env steps: retrain the model on the real pool, then branch
    100k rollouts of length k=1 from real-pool states with the current policy,
    a random elite per sample and sampled (mean + std * noise) predictions,
    into a FIFO model pool of 400k.
  * every env step: act with the stochastic policy, then 40 SAC updates on
    batches of 256 (5% real, 95% model); target entropy -3; deterministic eval.
  * 5000 initial uniform-random steps (skipped when jumpstarting).

Jumpstart (--offline-dataset): the dataset prefills the real pool; before the
first env step the model trains on it and SAC trains for --jumpstart-steps
virtual env steps (model rollouts every 250, 40 updates each).

Deviation knobs (default = faithful): --model-max-epochs caps epochs per retrain.
"""

import dataclasses
import time
from dataclasses import dataclass
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro

from environments.gymnasium_mjx import make_gymnasium_mjx_env
from logger import ExperimentLogger
from offline_data import load_minari_transitions
from sac import SAC


@dataclass(frozen=True)
class Config:
    env: str = "HalfCheetah-v5"
    seed: int = 0
    offline_dataset: str | None = None
    max_steps: int = 100_000
    jumpstart_steps: int = 10_000
    # "full": offline data feeds model, rollout starts and SAC real batches;
    # "model": offline data only trains the model; SAC starts from scratch on
    # an online-only real buffer (with the usual random warm-up steps).
    jumpstart_mode: Literal["full", "model"] = "full"
    init_random_steps: int = 5000
    # model
    num_networks: int = 7
    num_elites: int = 5
    hidden_dim: int = 200
    model_lr: float = 1e-3
    model_batch: int = 256
    holdout_ratio: float = 0.2
    max_holdout: int = 5000
    model_max_epochs: int | None = None
    # Ablation: rollouts use the elite mean, no aleatoric noise.
    model_mean: bool = False
    # MBPO
    model_train_freq: int = 250
    rollout_batch_size: int = 100_000
    rollout_length: int = 1
    model_retain_epochs: int = 1
    real_ratio: float = 0.05
    n_train_repeat: int = 40
    epoch_length: int = 1000
    # Ablation: batch the SAC updates (n_train_repeat per step) every N env steps,
    # acting with a fixed policy in between (main.py --solver mbpo uses 1000).
    policy_update_every: int = 1
    # SAC
    lr: float = 3e-4
    sac_hidden_dim: int = 256
    sac_num_layers: int = 2
    gamma: float = 0.99
    tau: float = 5e-3
    batch_size: int = 256
    init_alpha: float = 1.0
    target_entropy: float = -3.0
    eval_episodes: int = 10
    log_dir: str = "runs/mbpo_faithful"


# --- probabilistic ensemble ------------------------------------------------

DECAYS = (2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4)


def init_ensemble(key, n, in_dim, out_dim, hidden):
    dims = [in_dim] + [hidden] * 4 + [2 * out_dim]
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        key, k = jax.random.split(key)
        w = jax.random.truncated_normal(k, -2, 2, (n, a, b)) / (2 * np.sqrt(a))
        layers.append({"w": w, "b": jnp.zeros((n, b))})
    return {
        "layers": layers,
        "max_logvar": jnp.full((out_dim,), 0.5),
        "min_logvar": jnp.full((out_dim,), -10.0),
    }


def ensemble_forward(params, x):
    """x (n, B, in) normalized → mean, logvar (n, B, out)."""
    h = x
    for i, layer in enumerate(params["layers"]):
        h = jnp.einsum("nbi,nio->nbo", h, layer["w"]) + layer["b"][:, None]
        if i < len(params["layers"]) - 1:
            h = jax.nn.swish(h)
    mean, logvar = jnp.split(h, 2, axis=-1)
    mx, mn = params["max_logvar"], params["min_logvar"]
    logvar = mx - jax.nn.softplus(mx - logvar)
    logvar = mn + jax.nn.softplus(logvar - mn)
    return mean, logvar


def model_loss(params, x, y):
    mean, logvar = ensemble_forward(params, x)
    nll = (((mean - y) ** 2) * jnp.exp(-logvar)).mean((-1, -2)) + logvar.mean((-1, -2))
    loss = nll.sum()
    loss += 0.01 * params["max_logvar"].sum() - 0.01 * params["min_logvar"].sum()
    for d, layer in zip(DECAYS, params["layers"]):
        loss += d * 0.5 * (layer["w"] ** 2).sum()
    return loss


def make_model_fns(cfg):
    tx = optax.adam(cfg.model_lr)

    @jax.jit
    def train_epoch(params, opt, x, y, idx, key):
        """One pass over the bootstrap indices idx (n, N) in shuffled minibatches."""
        n, N = idx.shape
        perm = jax.vmap(lambda k: jax.random.permutation(k, N))(
            jax.random.split(key, n)
        )
        idx = jnp.take_along_axis(idx, perm, 1)
        nb = N // cfg.model_batch
        idx = idx[:, : nb * cfg.model_batch].reshape(n, nb, cfg.model_batch)

        def step(carry, bi):
            params, opt = carry
            loss, g = jax.value_and_grad(model_loss)(params, x[bi], y[bi])
            upd, opt = tx.update(g, opt, params)
            return (optax.apply_updates(params, upd), opt), loss

        (params, opt), losses = jax.lax.scan(step, (params, opt), idx.transpose(1, 0, 2))
        return params, opt, losses.mean()

    @jax.jit
    def holdout_mse(params, x, y):
        mean, _ = ensemble_forward(params, jnp.broadcast_to(x, (cfg.num_networks,) + x.shape))
        return ((mean - y) ** 2).mean((-1, -2))

    return tx, train_epoch, holdout_mse


class Ensemble:
    def __init__(self, cfg, obs_dim, act_dim, key):
        self.cfg = cfg
        self.params = init_ensemble(
            key, cfg.num_networks, obs_dim + act_dim, obs_dim + 1, cfg.hidden_dim
        )
        self.tx, self._train_epoch, self._holdout_mse = make_model_fns(cfg)
        self.opt = self.tx.init(self.params)
        self.mu = jnp.zeros(obs_dim + act_dim)
        self.sigma = jnp.ones(obs_dim + act_dim)
        self.elites = jnp.arange(cfg.num_elites)

    def train(self, obs, act, rew, next_obs, key):
        """MBPO/PETS training: holdout early stopping, then pick elites."""
        cfg = self.cfg
        x = jnp.concatenate([obs, act], -1)
        y = jnp.concatenate([rew[:, None], next_obs - obs], -1)
        k_perm, k_boot, key = jax.random.split(key, 3)
        perm = jax.random.permutation(k_perm, x.shape[0])
        n_hold = min(int(x.shape[0] * cfg.holdout_ratio), cfg.max_holdout)
        hold, train = perm[:n_hold], perm[n_hold:]
        self.mu = x[train].mean(0)
        self.sigma = jnp.where(x[train].std(0) < 1e-12, 1.0, x[train].std(0))
        xn = (x - self.mu) / self.sigma
        boot = train[jax.random.randint(k_boot, (cfg.num_networks, train.shape[0]), 0, train.shape[0])]
        best = np.asarray(self._holdout_mse(self.params, xn[hold], y[hold]))
        snapshot, since, epoch = self.params, 0, 0
        while True:
            key, k = jax.random.split(key)
            self.params, self.opt, _ = self._train_epoch(self.params, self.opt, xn, y, boot, k)
            epoch += 1
            cur = np.asarray(self._holdout_mse(self.params, xn[hold], y[hold]))
            improved = (best - cur) / best > 0.01
            if improved.any():
                # PETS keeps per-network best snapshots.
                snapshot = jax.tree.map(
                    lambda s, p: _select_nets(improved, p, s), snapshot, self.params
                )
                best = np.where(improved, cur, best)
                since = 0
            else:
                since += 1
            if since > 5 or (cfg.model_max_epochs and epoch >= cfg.model_max_epochs):
                break
        self.params = snapshot
        final = np.asarray(self._holdout_mse(self.params, xn[hold], y[hold]))
        self.elites = jnp.asarray(np.argsort(final)[: cfg.num_elites])
        return epoch, float(final[np.asarray(self.elites)].mean())


def _select_nets(mask, new, old):
    if new.ndim and new.shape[0] == mask.shape[0]:
        m = jnp.asarray(mask).reshape((-1,) + (1,) * (new.ndim - 1))
        return jnp.where(m, new, old)
    return new  # shared logvar bounds


def model_step(params, mu, sigma, elites, obs, act, key, mean_only=False):
    """FakeEnv.step: sampled prediction from a random elite per sample."""
    n = params["layers"][0]["w"].shape[0]
    x = (jnp.concatenate([obs, act], -1) - mu) / sigma
    mean, logvar = ensemble_forward(params, jnp.broadcast_to(x, (n,) + x.shape))
    k1, k2 = jax.random.split(key)
    noise = 0.0 if mean_only else jax.random.normal(k1, mean.shape) * jnp.exp(0.5 * logvar)
    sample = mean + noise
    pick = elites[jax.random.randint(k2, (obs.shape[0],), 0, elites.shape[0])]
    s = sample[pick, jnp.arange(obs.shape[0])]
    return s[:, 1:] + obs, s[:, 0]


# --- main loop ---------------------------------------------------------------


def main(cfg: Config):
    key = jax.random.key(cfg.seed)
    env = make_gymnasium_mjx_env(cfg.env)
    obs_dim = env.observation_space(None).shape[0]
    act_dim = env.action_space(None).shape[0]
    logger = ExperimentLogger(f"{cfg.log_dir}/seed_{cfg.seed}")
    logger.log_hparams(args=dataclasses.asdict(cfg))

    # Real pool: offline prefix + online steps.
    if cfg.offline_dataset:
        off, *_ = load_minari_transitions(cfg.offline_dataset)
        n_off = off.obs.shape[0]
        pool = {
            "obs": off.obs, "act": off.action, "rew": off.raw_reward,
            "next_obs": off.info["final_observation"],
            "done": off.terminated.astype(jnp.float32),
        }
        pool = {k: jnp.concatenate([v, jnp.zeros((cfg.max_steps,) + v.shape[1:], v.dtype)]) for k, v in pool.items()}
    else:
        n_off = 0
        z = lambda *s: jnp.zeros((cfg.max_steps,) + s)
        pool = {"obs": z(obs_dim), "act": z(act_dim), "rew": z(), "next_obs": z(obs_dim), "done": z()}
    size = n_off
    model_only = bool(n_off) and cfg.jumpstart_mode == "model"
    lo = n_off if model_only else 0  # first pool index SAC and rollouts sample

    key, k = jax.random.split(key)
    model = Ensemble(cfg, obs_dim, act_dim, k)
    sac_cfg = _SACNS(
        lr=cfg.lr, hidden_dim=cfg.sac_hidden_dim,
        num_layers=cfg.sac_num_layers, gamma=cfg.gamma, tau=cfg.tau,
        target_entropy=cfg.target_entropy, init_alpha=cfg.init_alpha,
    )
    sac = SAC(sac_cfg, obs_dim, act_dim)
    key, k = jax.random.split(key)
    sac_state = sac.init(k)

    rollouts_per_epoch = cfg.rollout_batch_size * cfg.epoch_length / cfg.model_train_freq
    cap = int(cfg.model_retain_epochs * cfg.rollout_length * rollouts_per_epoch)
    mpool = {"obs": jnp.zeros((cap, obs_dim)), "act": jnp.zeros((cap, act_dim)),
             "rew": jnp.zeros(cap), "next_obs": jnp.zeros((cap, obs_dim)), "done": jnp.zeros(cap)}
    mptr, mcount = 0, 0
    n_real = int(cfg.batch_size * cfg.real_ratio)
    n_model = cfg.batch_size - n_real

    @jax.jit
    def rollout(sac_state, mparams, mu, sigma, elites, pool_obs, size, key):
        k0, k1 = jax.random.split(key)
        obs = pool_obs[jax.random.randint(k0, (cfg.rollout_batch_size,), lo, size)]
        outs = []
        for t in range(cfg.rollout_length):
            k1, ka, km = jax.random.split(k1, 3)
            a = sac.act(sac_state.actor, obs, ka)
            nobs, r = model_step(mparams, mu, sigma, elites, obs, a, km, cfg.model_mean)
            outs.append((obs, a, r, nobs, jnp.zeros_like(r)))  # HalfCheetah never terminates
            obs = nobs
        return jax.tree.map(lambda *x: jnp.concatenate(x), *outs)

    @partial(jax.jit, static_argnums=(4,))
    def train_sac(sac_state, pool, mpool, sizes, n_updates, key):
        size, mcount = sizes

        def step(s, k):
            kr, km, ku = jax.random.split(k, 3)
            ri = jax.random.randint(kr, (n_real,), lo, size)
            mi = jax.random.randint(km, (n_model,), 0, mcount)
            batch = tuple(
                jnp.concatenate([pool[f][ri], mpool[f][mi]])
                for f in ("obs", "act", "rew", "next_obs", "done")
            )
            return sac.update(s, batch, ku)

        s, m = jax.lax.scan(step, sac_state, jax.random.split(key, n_updates))
        return s, jax.tree.map(lambda x: x.mean(), m)

    @jax.jit
    def env_step(env_state, obs, sac_state, key, random):
        ka, ks = jax.random.split(key)
        a = jnp.where(
            random,
            jax.random.uniform(ka, (act_dim,), minval=-1, maxval=1),
            sac.act(sac_state.actor, obs, ka),
        )
        nobs, nstate, r, term, trunc, info = env.step(ks, env_state, a)
        return nstate, nobs, (obs, a, r, info["final_observation"], term.astype(jnp.float32)), trunc | term

    @jax.jit
    def evaluate(sac_state, key):
        def ep(k):
            obs, st = env.reset(k)
            actor = sac.actor(sac_state.actor)

            def body(c, _):
                obs, st = c
                _, mu = actor.dist(obs)
                obs, st, r, *_ = env.step_env(k, st, jnp.tanh(mu))
                return (obs, st), r

            return jax.lax.scan(body, (obs, st), None, length=1000)[1].sum()

        return jax.vmap(ep)(jax.random.split(key, cfg.eval_episodes))

    @partial(jax.jit, donate_argnums=0)
    def push(pool, tr, i):
        return {
            f: pool[f].at[i].set(v)
            for f, v in zip(("obs", "act", "rew", "next_obs", "done"), tr)
        }

    def set_obs_stats(sac_state):
        o = pool["obs"][lo:size]
        return sac.set_obs_stats(sac_state, o.mean(0), o.std(0) + 1e-6)

    def model_phase(sac_state, key, step):
        nonlocal mpool, mptr, mcount
        t0 = time.perf_counter()
        k1, k2 = jax.random.split(key)
        epochs, hold = model.train(pool["obs"][:size], pool["act"][:size], pool["rew"][:size], pool["next_obs"][:size], k1)
        t_model = time.perf_counter() - t0
        tr = rollout(sac_state, model.params, model.mu, model.sigma, model.elites, pool["obs"], size, k2)
        n = tr[0].shape[0]
        pos = (mptr + jnp.arange(n)) % cap
        for f, v in zip(("obs", "act", "rew", "next_obs", "done"), tr):
            mpool[f] = mpool[f].at[pos].set(v)
        mptr, mcount = (mptr + n) % cap, min(mcount + n, cap)
        logger.log_scalar("model/epochs", epochs, step)
        logger.log_scalar("model/holdout_mse", hold, step)
        logger.log_scalar("model/rollout_reward", float(tr[2].mean()), step)
        logger.log_scalar("time/model_train_s", t_model, step)

    def log_eval(sac_state, step, key):
        rets = np.asarray(evaluate(sac_state, key))
        logger.log_scalar("eval/mean_return", float(rets.mean()), step)
        print(f"step {step}: eval {rets.mean():.0f} ± {rets.std():.0f}", flush=True)

    # Jumpstart: train on the offline data before the first env step.
    if n_off and not model_only:
        t0 = time.perf_counter()
        sac_state = set_obs_stats(sac_state)
        for v in range(0, cfg.jumpstart_steps, cfg.model_train_freq):
            key, k1, k2 = jax.random.split(key, 3)
            if v == 0:
                model_phase(sac_state, k1, 0)
            else:  # rollouts with the improving policy, no retrain (no new data)
                tr = rollout(sac_state, model.params, model.mu, model.sigma, model.elites, pool["obs"], size, k1)
                pos = (mptr + jnp.arange(tr[0].shape[0])) % cap
                for f, val in zip(("obs", "act", "rew", "next_obs", "done"), tr):
                    mpool[f] = mpool[f].at[pos].set(val)
                mptr, mcount = (mptr + tr[0].shape[0]) % cap, min(mcount + tr[0].shape[0], cap)
            sac_state, m = train_sac(sac_state, pool, mpool, (size, mcount), cfg.model_train_freq * cfg.n_train_repeat, k2)
        for name, val in m.items():
            logger.log_scalar(f"sac/{name}", float(val), 0)
        logger.log_scalar("time/jumpstart_s", time.perf_counter() - t0, 0)
    key, k = jax.random.split(key)
    log_eval(sac_state, 0, k)

    key, k = jax.random.split(key)
    obs, env_state = env.reset(k)
    t_epoch = time.perf_counter()
    for t in range(cfg.max_steps):
        random = (not n_off or model_only) and t < cfg.init_random_steps
        if t % cfg.model_train_freq == 0 and size > lo and not random:
            sac_state = set_obs_stats(sac_state)
            key, k = jax.random.split(key)
            model_phase(sac_state, k, t)
        key, k = jax.random.split(key)
        env_state, obs, tr, done = env_step(env_state, obs, sac_state, k, random)
        pool = push(pool, tr, size)
        size += 1
        if bool(done):
            key, k = jax.random.split(key)
            obs, env_state = env.reset(k)
        if not random and mcount > 0 and (t + 1) % cfg.policy_update_every == 0:
            key, k = jax.random.split(key)
            sac_state, m = train_sac(
                sac_state, pool, mpool, (size, mcount),
                cfg.n_train_repeat * cfg.policy_update_every, k,
            )
        if (t + 1) % cfg.epoch_length == 0:
            step = t + 1
            if not random:
                for name, val in m.items():
                    logger.log_scalar(f"sac/{name}", float(val), step)
            logger.log_scalar("time/epoch_s", time.perf_counter() - t_epoch, step)
            key, k = jax.random.split(key)
            log_eval(sac_state, step, k)
            t_epoch = time.perf_counter()
    logger.close()


@dataclass(frozen=True)
class _SACNS:
    lr: float = 3e-4
    hidden_dim: int = 256
    num_layers: int = 2
    gamma: float = 0.99
    tau: float = 5e-3
    target_entropy: float | None = -3.0
    init_alpha: float = 1.0


if __name__ == "__main__":
    main(tyro.cli(Config))
