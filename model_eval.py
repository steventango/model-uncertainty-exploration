"""Cross-run dynamics-model evaluation: accuracy, joint likelihood, uncertainty ranking.

Every model is scored on transition sets that are fixed across runs (or re-simulated
in the true engine), with one fixed per-dimension scale, so numbers are comparable
between runs, exploration methods and seeds. Three metric groups per set:

* **Accuracy**: squared error of the posterior-mean prediction of Δs, each dim divided
  by the fixed scale (std of Δs over a held-out set, below), averaged over dims;
  mean and 95th percentile over transitions.
* **Likelihood** (Osband et al. 2107.08924, 2110.04629, 2202.13509): marginal NLL
  (τ = 1) and dyadic joint NLL (τ = 10, κ = 2 anchors; reported per transition, i.e.
  divided by τ) of the true Δs under the index-mixture predictive
  p(y) = (1/M) Σ_m N(y | μ_m(x), σ² I), with the fixed observation noise σ (a fraction
  of the fixed scale) shared by every run. For an exact posterior the joint KL equals
  the information gain, the quantity the EIG bonus estimates.
* **Ranking** (Lu et al. 2110.04135; DEVOTE 2609.35525): Spearman ρ between the
  per-transition EIG and the squared error, and the AUROC of EIG for flagging the
  transitions whose error is above the set's 90th percentile.

Sets (see :class:`ModelEvaluator`): held-out D4RL transitions per dataset of the
env's body (``d4rl_<dataset>``), held-out rows of the env's uniform-coverage file
(``coverage``, written by ``scripts/make_coverage_dataset.py``; every env, the
classic-control ones included), model-rollout states with each learner's policy
action re-simulated in the true engine (Lu et al.'s "True Model-Based" replay), and
the newest online transitions before the model trains on them.

Held-out rows: ``heldout_indices(n_rows, n)`` of each file; the jumpstart loader
drops the same rows (``load_d4rl_transitions(exclude_heldout=n)``), the coverage
file's included. Files: ``$D4RL_DATA_DIR/<body>_<dataset>-v2.hdf5`` (the ones on
disk) and ``$MODEL_EVAL_COVERAGE_DIR/<env>.hdf5`` (default ``~/data/coverage``).

Fixed scale: the std of Δs over the coverage held-out rows when the env's coverage
file exists, else over the pooled D4RL held-out rows. Runs of one env are comparable
only when they use the same source (same files on disk); the coverage file, being
one fixed file per env, is the preferred one.
"""

import os

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from offline_data import d4rl_dataset_path, d4rl_obs

D4RL_DATASETS = (
    "random",
    "medium-replay",
    "full-replay",
    "medium",
    "medium-expert",
    "expert",
)
_D4RL_BODIES = (
    ("D4RL-HalfCheetah", "halfcheetah"),
    ("D4RL-Walker2d", "walker2d"),
    ("D4RL-Hopper", "hopper"),
    ("D4RL-Ant", "ant"),
)
COVERAGE_DIR_ENV = "MODEL_EVAL_COVERAGE_DIR"


def d4rl_body(env_name: str) -> str | None:
    """The D4RL dataset body of an env (``D4RL-HalfCheetah-SinCos`` → ``halfcheetah``),
    or None for envs without D4RL Gym-MuJoCo datasets."""
    return next((b for p, b in _D4RL_BODIES if env_name.startswith(p)), None)


def d4rl_files(env_name: str) -> dict:
    """{dataset: path} of the env body's D4RL v2 files present on disk."""
    body = d4rl_body(env_name)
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


def heldout_indices(n_rows: int, n: int, seed: int = 0) -> np.ndarray:
    """The rows of a D4RL file reserved for evaluation (sorted); the jumpstart loader
    drops the same rows (``offline_data.load_d4rl_transitions(exclude_heldout=n)``)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=min(n, n_rows), replace=False))


def to_sincos(obs: np.ndarray) -> np.ndarray:
    """D4RL HalfCheetah obs (17-D, raw root angle) → the D4RL-HalfCheetah-SinCos
    encoding [z, sin th, joints(6), qvel(9), cos th] (18-D)."""
    th = obs[..., 1:2]
    return np.concatenate([obs[..., :1], np.sin(th), obs[..., 2:], np.cos(th)], -1)


def _heldout_rows(path: str, n: int) -> tuple:
    with h5py.File(path, "r") as h:
        idx = heldout_indices(h["observations"].shape[0], n)
        obs, act, nxt = (
            h[k][idx].astype(np.float32)
            for k in ("observations", "actions", "next_observations")
        )
    return d4rl_obs(obs), act, d4rl_obs(nxt)


def load_heldout(env_name: str, n: int) -> dict:
    """{set: (obs, action, next_obs)}: ``d4rl_<dataset>`` for each of the env body's
    D4RL v2 files on disk (in ``env_name``'s observation encoding) and ``coverage``
    when the env's coverage file exists; n held-out rows each."""
    out = {}
    for ds, path in d4rl_files(env_name).items():
        obs, act, nxt = _heldout_rows(path, n)
        if env_name.endswith("-SinCos"):
            obs, nxt = to_sincos(obs), to_sincos(nxt)
        out[f"d4rl_{ds}"] = (obs, act, nxt)
    if os.path.exists(coverage_path(env_name)):
        out["coverage"] = _heldout_rows(coverage_path(env_name), n)
    return out


def heldout_scale(heldout: dict) -> np.ndarray:
    """The fixed per-dim scale of Δs (module docstring): coverage rows if present,
    else the pooled D4RL rows."""
    sets = [heldout["coverage"]] if "coverage" in heldout else heldout.values()
    pooled = np.concatenate([o2 - o for o, _, o2 in sets])
    return np.maximum(pooled.std(0), 1e-6)


def _unwrap_physics_env(env):
    """The D4RL remote env under any wrappers (has ``_physics_step``), or None."""
    seen = 0
    while env is not None and not hasattr(env, "_physics_step") and seen < 10:
        env = getattr(env, "_env", None)
        seen += 1
    return env


def make_true_step(env, env_name: str, batched: bool = True):
    """obs (N, d), action (N, a) → true (next_obs, reward, terminated), by
    re-simulating in the env's own engine, for the D4RL HalfCheetah (all variants),
    Walker2d and Hopper envs. Their obs is [qpos[1:], qvel] (SinCos: root angle as
    sin/cos), the full physics state except root x, which the dynamics do not depend
    on; the solver warm start is zeroed, as after a reset. Walker2d/Hopper obs clip
    qvel to ±10, so a clipped row's state is not recovered. None when the env does
    not support it. ``batched=False``: the per-row function (obs (d,), action (a,))."""
    base = _unwrap_physics_env(env)
    if base is None or d4rl_body(env_name) is None:
        return None
    from environments.d4rl_remote import _PARTS, D4RLState

    nq, nv = base.nq, base.nv
    skip = getattr(base, "obs_qpos_skip", 1)  # root coords the obs leaves out
    sincos = env_name.endswith("-SinCos")

    def one(obs, act):
        if sincos:  # back to the raw [z, th, joints, qvel]
            th = jnp.arctan2(obs[1], obs[-1])
            obs = jnp.concatenate([obs[:1], th[None], obs[2:-1]])
        qpos = jnp.concatenate([jnp.zeros(skip), obs[: nq - skip]])
        qvel = obs[nq - skip : nq - skip + nv]
        hi = jnp.concatenate([qpos, qvel, jnp.zeros(nv)])
        phys = jnp.stack([hi] + [jnp.zeros_like(hi)] * (_PARTS - 1))
        state = D4RLState(phys=phys, goal=jnp.zeros(2), time=jnp.zeros((), jnp.int32))
        nxt, _, reward, terminated, _ = base.step_env(None, state, act)
        return nxt, reward, terminated

    return jax.vmap(one) if batched else one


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


def make_metric_fn(model_def, scale, sigma, n_samples, tau=10, n_batches=2000):
    """(model_state, obs, act, next_obs, key) → dict of scalars, for one model.

    ``scale`` (obs_dim,): the fixed per-dim scale of Δs; ``sigma``: observation-noise
    std in scaled units (shared by all runs); ``n_samples``: epistemic indices M."""
    from flax import nnx

    scale = jnp.asarray(scale)

    def fn(model_state, obs, act, nxt, key):
        model = nnx.merge(model_def, model_state)
        k_z, k_a, k_c = jax.random.split(key, 3)
        z = model.sample_index(k_z, n_samples)  # (M, index_dim)
        x = jax.vmap(model.single_input)(obs, act)  # (N, in)
        y = jax.vmap(lambda xi: model.predict_samples(xi, z))(x)  # (N, M, out)
        mu = model.denormalize_delta_obs(y[..., : model.obs_dim])
        mu = mu / scale  # (N, M, d), scaled units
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


class ModelEvaluator:
    """Scores the seed-batched models of a run on the sets above and logs
    ``model_eval/<set>/<metric>``.

    ``n_heldout``: held-out rows per file; ``n_samples``: epistemic indices M;
    ``sigma``: observation-noise std, in units of the fixed scale."""

    def __init__(
        self, env, env_name, model_def, n_seeds, *, n_heldout, n_samples, sigma
    ):
        self.heldout = load_heldout(env_name, n_heldout)
        if not self.heldout:
            raise FileNotFoundError(
                f"model eval: no D4RL v2 file for {env_name} and no "
                f"{coverage_path(env_name)}"
            )
        self.scale = heldout_scale(self.heldout)  # fixed across runs and rounds
        self.true_step = make_true_step(env, env_name)
        fn = make_metric_fn(model_def, self.scale, sigma, n_samples)
        # vmap over seeds: models and (per-seed) data batched, shared data broadcast
        self._shared = jax.jit(jax.vmap(fn, in_axes=(0, None, None, None, None)))
        self._per_seed = jax.jit(jax.vmap(fn, in_axes=(0, 0, 0, 0, None)))
        self.n_seeds = n_seeds

    def _log(self, loggers, name, metrics, step):
        for b, logger in enumerate(loggers):
            for k, v in metrics.items():
                logger.log_scalar(f"model_eval/{name}/{k}", float(v[b]), step)

    def online(self, loggers, model_state, obs, act, nxt, key, step):
        """Newest real transitions, before the model trains on them: (B, N, ·)."""
        self._log(
            loggers, "online", self._per_seed(model_state, obs, act, nxt, key), step
        )

    def heldout_sets(self, loggers, model_state, key, step):
        pooled = {}
        for name, (o, a, o2) in self.heldout.items():
            m = self._shared(model_state, o, a, o2, key)
            self._log(loggers, name, m, step)
            if name.startswith("d4rl_"):
                for k, v in m.items():
                    pooled.setdefault(k, []).append(v)
        if pooled:
            self._log(
                loggers,
                "d4rl_mean",
                {k: jnp.mean(jnp.stack(v), 0) for k, v in pooled.items()},
                step,
            )

    def rollouts(self, loggers, model_state, obs, act, key, step, name):
        """Model-rollout start states with a learner's policy actions, (B, N, ·);
        the true next state is re-simulated in the engine."""
        if self.true_step is None:
            return
        flat = lambda v: v.reshape((-1,) + v.shape[2:])
        nxt = self.true_step(flat(obs), flat(act))[0].reshape(obs.shape[:2] + (-1,))
        self._log(loggers, name, self._per_seed(model_state, obs, act, nxt, key), step)
