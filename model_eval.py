"""World-model evaluation that compares across runs: accuracy, joint likelihood and
uncertainty ranking (``--model-eval.*``, :class:`config.ModelEvalConfig`).

Every model is scored on transition sets that are fixed across runs (or re-simulated
in the true engine), with one fixed per-dimension scale, so numbers compare between
runs, exploration methods and seeds. Three metric groups per set:

* **Accuracy**: squared error of the posterior-mean prediction of Δs, each dim divided
  by the fixed scale (below), averaged over dims; mean and 95th percentile over
  transitions.
* **Likelihood** (Osband et al. 2107.08924, 2110.04629, 2202.13509): marginal NLL
  (τ = 1) and dyadic joint NLL (τ = 10, κ = 2 anchors; reported per transition, i.e.
  divided by τ) of the true Δs under the index-mixture predictive
  p(y) = (1/M) Σ_m N(y | μ_m(x), σ² I), with the fixed observation noise σ (a fraction
  of the fixed scale) shared by every run. For an exact posterior the joint KL equals
  the information gain, the quantity the EIG bonus estimates.
* **Ranking** (Lu et al. 2110.04135; DEVOTE 2609.35525): Spearman ρ between the
  per-transition EIG and the squared error, and the AUROC of EIG for flagging the
  transitions whose error is above the set's 90th percentile.

Sets, logged as ``model_eval/<set>/<metric>``:

* ``d4rl_<dataset>``: held-out rows of each D4RL v2 file of the env's body on disk
  (``$D4RL_DATA_DIR/<body>_<dataset>-v2.hdf5``), and ``d4rl_mean``, their mean.
* ``coverage``: held-out rows of the env's uniform-coverage file
  (``$MODEL_EVAL_COVERAGE_DIR/<env>.hdf5``, default ``~/data/coverage``, written by
  ``scripts/make_coverage_dataset.py``); any env, classic control included.
* ``rollout_explore`` / ``rollout_eval`` (MBPO, D4RL envs): MBPO's rollout start
  states with each learner's policy action, the true next state re-simulated in the
  engine (Lu et al.'s "True Model-Based" replay).
* ``online``: the newest real transitions, before the model trains on them.

Held-out rows are ``offline_data.heldout_indices(n_rows, n)`` of each file; the
jumpstart loader drops the same rows when model eval is on.

Fixed scale: the std of Δs over the coverage held-out rows when the env's coverage
file exists, else over the pooled D4RL held-out rows. Runs of one env compare only
when they use the same source (the same files on disk).
"""

import os
import time

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from config import ModelEvalConfig
from environments.d4rl_remote import _PARTS, D4RLRemoteEnv, D4RLState
from logger import log_time
from offline_data import d4rl_dataset_path, heldout_indices

D4RL_DATASETS = (
    "random",
    "medium-replay",
    "full-replay",
    "medium",
    "medium-expert",
    "expert",
)
D4RL_BODIES = {
    "D4RL-HalfCheetah": "halfcheetah",
    "D4RL-Walker2d": "walker2d",
    "D4RL-Hopper": "hopper",
}
COVERAGE_DIR_ENV = "MODEL_EVAL_COVERAGE_DIR"


def d4rl_files(env_name: str) -> dict:
    """{dataset: path} of the env body's D4RL v2 files on disk."""
    body = D4RL_BODIES.get(env_name)
    out = {}
    for ds in D4RL_DATASETS if body else ():
        try:
            out[ds] = d4rl_dataset_path(f"d4rl:{body}-{ds}-v2")
        except FileNotFoundError:
            pass
    return out


def coverage_path(env_name: str) -> str:
    d = os.environ.get(COVERAGE_DIR_ENV, "~/data/coverage")
    return os.path.join(os.path.expanduser(d), f"{env_name}.hdf5")


def _heldout_rows(path: str, n: int) -> tuple:
    with h5py.File(path, "r") as h:
        idx = heldout_indices(h["observations"].shape[0], n)
        return tuple(
            h[k][idx].astype(np.float32)
            for k in ("observations", "actions", "next_observations")
        )


def load_heldout(env_name: str, n: int) -> dict:
    """{set: (obs, action, next_obs)}, n held-out rows each: ``d4rl_<dataset>`` per
    D4RL v2 file of the env's body on disk, and ``coverage`` when the env's coverage
    file exists."""
    out = {f"d4rl_{ds}": _heldout_rows(p, n) for ds, p in d4rl_files(env_name).items()}
    if os.path.exists(coverage_path(env_name)):
        out["coverage"] = _heldout_rows(coverage_path(env_name), n)
    return out


def heldout_scale(heldout: dict) -> np.ndarray:
    """The fixed per-dim scale of Δs (module docstring): coverage rows if present,
    else the pooled D4RL rows."""
    sets = [heldout["coverage"]] if "coverage" in heldout else heldout.values()
    pooled = np.concatenate([o2 - o for o, _, o2 in sets])
    return np.maximum(pooled.std(0), 1e-6)


def make_true_step(env):
    """obs (N, d), action (N, a) → true (next_obs, reward, terminated), re-simulated in
    the engine of a :class:`D4RLRemoteEnv` (``env`` or an env it wraps); None for any
    other env. The obs is [qpos[1:], qvel], the full physics state except root x,
    which the dynamics do not depend on; the solver warm start is seeded as after a
    reset. Walker2d/Hopper obs clip qvel to ±10, so a clipped row's state is not
    recovered."""
    while not isinstance(env, D4RLRemoteEnv):
        env = getattr(env, "_env", None)
        if env is None:
            return None
    nq, nv = env.nq, env.nv

    def one(obs, act):
        qpos = jnp.concatenate([jnp.zeros(1), obs[: nq - 1]])
        hi = jnp.concatenate([qpos, obs[nq - 1 :], jnp.zeros(nv)])
        phys = jnp.stack([hi] + [jnp.zeros_like(hi)] * (_PARTS - 1))
        state = D4RLState(phys=phys, time=jnp.zeros((), jnp.int32))
        nxt, _, reward, terminated, _ = env.step_env(None, state, act)
        return nxt, reward, terminated

    return jax.vmap(one)


def _rank(v):
    return jnp.argsort(jnp.argsort(v)).astype(jnp.float32)


def spearman(a, b):
    a, b = _rank(a), _rank(b)
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / jnp.sqrt((a * a).sum() * (b * b).sum())


def auroc(score, positive):
    """P(score of a positive > score of a negative), by the rank-sum statistic."""
    r = _rank(score) + 1.0
    n_pos = positive.sum()
    n_neg = positive.shape[0] - n_pos
    u = (r * positive).sum() - n_pos * (n_pos + 1) / 2
    return u / jnp.maximum(n_pos * n_neg, 1.0)


def make_metric_fn(scale, sigma, n_samples, tau=10, n_batches=2000):
    """(model, obs, act, next_obs, key) → dict of scalars, for one model.

    ``scale`` (obs_dim,): the fixed per-dim scale of Δs; ``sigma``: observation-noise
    std in scaled units (shared by all runs); ``n_samples``: epistemic indices M."""
    scale = jnp.asarray(scale)

    def fn(model, obs, act, nxt, key):
        k_z, k_a, k_c = jax.random.split(key, 3)
        z = model.sample_index(k_z, n_samples)  # (M, index_dim)
        x = jax.vmap(model.single_input)(obs, act)  # (N, in)
        y = jax.vmap(lambda xi: model.predict_samples(xi, z))(x)  # (N, M, out)
        mu = model.denormalize_delta_obs(y[..., : model.obs_dim]) / scale  # (N, M, d)
        t = (nxt - obs) / scale  # (N, d)
        d = t.shape[-1]
        err = ((mu.mean(1) - t) ** 2).mean(-1)  # (N,)
        # log N(t | mu_m, sigma^2 I), summed over dims: (N, M)
        ll = -0.5 * (((t[:, None] - mu) / sigma) ** 2).sum(-1) - d * (
            jnp.log(sigma) + 0.5 * jnp.log(2 * jnp.pi)
        )
        log_m = jnp.log(n_samples)
        nll1 = -(jax.nn.logsumexp(ll, axis=1) - log_m)  # (N,)
        n = obs.shape[0]
        a1 = jax.random.randint(k_a, (n_batches,), 0, n)
        a2 = (
            a1 + jax.random.randint(jax.random.fold_in(k_a, 1), (n_batches,), 1, n)
        ) % n
        k1 = jax.random.binomial(k_c, tau, 0.5, (n_batches,))  # draws of anchor 1
        joint = k1[:, None] * ll[a1] + (tau - k1)[:, None] * ll[a2]  # (B, M)
        nll_joint = -(jax.nn.logsumexp(joint, axis=1) - log_m) / tau  # per transition
        eig = model.batch_uncertainty(x, z, "eig")  # (N,), the bonus's own estimate
        top = err >= jnp.quantile(err, 0.9)
        return {
            "mse": err.mean(),
            "mse_p95": jnp.quantile(err, 0.95),
            "nll": nll1.mean(),
            "nll_joint": nll_joint.mean(),
            "spearman_eig_err": spearman(eig, err),
            "auroc_eig_top10": auroc(eig, top),
            "eig": eig.mean(),
        }

    return fn


def _num_steps(rollout) -> int:
    """Real-env transitions per seed in a rollout batch (B, T, num_envs, ...)."""
    return rollout.obs.shape[1] * rollout.obs.shape[2]


class ModelEvaluator:
    """Scores a run's seed-batched world models on the sets above.

    ``env``: the real env (its D4RL engine re-simulates rollout states)."""

    def __init__(self, env, env_name: str, cfg: ModelEvalConfig):
        self.cfg = cfg
        self.heldout = load_heldout(env_name, cfg.heldout)
        if not self.heldout:
            raise FileNotFoundError(
                f"--model-eval: no D4RL v2 file for {env_name} and no "
                f"{coverage_path(env_name)}"
            )
        self.scale = heldout_scale(self.heldout)  # fixed across runs and rounds
        self.true_step = make_true_step(env)
        fn = make_metric_fn(self.scale, cfg.sigma, cfg.samples)
        # Over seeds: models (and per-seed data) batched, held-out data shared.
        self._shared = nnx.jit(nnx.vmap(fn, in_axes=(0, None, None, None, None)))
        self._per_seed = nnx.jit(nnx.vmap(fn, in_axes=(0, 0, 0, 0, None)))

    def due(self, experience) -> bool:
        """Whether the update on ``experience`` (an ``agents.Experience``) evaluates:
        its latest rollout crossed a multiple of ``every`` real-env steps, or it is
        the jumpstart update (no rollout yet)."""
        if experience.latest is None:
            return True
        step, every = experience.step, self.cfg.every
        return step // every > (step - _num_steps(experience.latest)) // every

    def _log(self, loggers, name, metrics, step):
        for b, logger in enumerate(loggers):
            for k, v in metrics.items():
                logger.log_scalar(f"model_eval/{name}/{k}", float(v[b]), step)

    def online(self, loggers, models, experience, key):
        """The latest rollout's transitions, before the model trains on them."""
        if experience.latest is None:
            return
        t0 = time.perf_counter()
        new = slice(experience.size - _num_steps(experience.latest), experience.size)
        b = experience.buffer
        data = (b.obs[:, new], b.action[:, new], b.info["final_observation"][:, new])
        m = self._per_seed(models, *data, key)
        self._log(loggers, "online", m, experience.step)
        log_time(loggers, "time/model_eval_online_s", t0, experience.step)

    def heldout_sets(self, loggers, models, key, step):
        t0 = time.perf_counter()
        d4rl = []
        for name, (o, a, o2) in self.heldout.items():
            m = self._shared(models, o, a, o2, key)
            self._log(loggers, name, m, step)
            if name.startswith("d4rl_"):
                d4rl.append(m)
        if d4rl:
            mean = jax.tree.map(lambda *v: jnp.mean(jnp.stack(v), 0), *d4rl)
            self._log(loggers, "d4rl_mean", mean, step)
        log_time(loggers, "time/model_eval_heldout_s", t0, step)

    def rollouts(self, loggers, models, obs, act, key, step, name):
        """Rollout start states with a learner's env-space actions, (B, N, ·); the
        true next state is re-simulated in the engine. No-op without one."""
        if self.true_step is None:
            return
        t0 = time.perf_counter()
        flat = lambda v: v.reshape((-1,) + v.shape[2:])
        nxt = self.true_step(flat(obs), flat(act))[0].reshape(obs.shape[:2] + (-1,))
        self._log(loggers, name, self._per_seed(models, obs, act, nxt, key), step)
        log_time(loggers, f"time/model_eval_{name}_s", t0, step)
