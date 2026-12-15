"""Cross-run dynamics-model evaluation: accuracy, joint likelihood, uncertainty ranking.

Every model is scored on transition sets that are fixed across runs (or re-simulated
in the true engine), with one fixed per-dimension scale, so numbers are comparable
between runs, exploration methods and seeds. Three metric groups per set:

* **Accuracy**: squared error of the posterior-mean prediction of Δs, each dim divided
  by a fixed scale (std of Δs over the pooled D4RL held-out set), averaged over dims;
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

Sets (see :class:`ModelEvaluator`): held-out D4RL transitions per dataset, model-
rollout states with each learner's policy action re-simulated in the true engine
(Lu et al.'s "True Model-Based" replay), and the newest online transitions before the
model trains on them.
"""

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from offline_data import d4rl_dataset_path

HALFCHEETAH_DATASETS = (
    "random",
    "medium-replay",
    "full-replay",
    "medium",
    "medium-expert",
    "expert",
)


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


def load_heldout(env_name: str, n: int, datasets=HALFCHEETAH_DATASETS) -> dict:
    """{dataset: (obs, action, next_obs)} held-out rows of each D4RL HalfCheetah v2
    file present on disk, in ``env_name``'s observation encoding."""
    out = {}
    for ds in datasets:
        try:
            path = d4rl_dataset_path(f"d4rl:halfcheetah-{ds}-v2")
        except FileNotFoundError:
            continue
        with h5py.File(path, "r") as h:
            idx = heldout_indices(h["observations"].shape[0], n)
            obs = h["observations"][idx].astype(np.float32)
            act = h["actions"][idx].astype(np.float32)
            nxt = h["next_observations"][idx].astype(np.float32)
        if env_name.endswith("-SinCos"):
            obs, nxt = to_sincos(obs), to_sincos(nxt)
        out[ds] = (obs, act, nxt)
    return out


def _unwrap_physics_env(env):
    """The D4RL remote env under any wrappers (has ``_physics_step``), or None."""
    seen = 0
    while env is not None and not hasattr(env, "_physics_step") and seen < 10:
        env = getattr(env, "_env", None)
        seen += 1
    return env


def make_true_step(env, env_name: str):
    """obs (N, d), action (N, a) → true next obs, by re-simulating in the env's own
    engine, for D4RL HalfCheetah variants (the obs holds the full physics state
    except root x, which the dynamics do not depend on; the solver warm start is
    zeroed, as after a reset). None when the env does not support it."""
    base = _unwrap_physics_env(env)
    if base is None or "HalfCheetah" not in env_name or "Sparse" in env_name:
        return None
    from environments.d4rl_remote import _PARTS, D4RLState

    sincos = env_name.endswith("-SinCos")

    def one(obs, act):
        if sincos:
            th = jnp.arctan2(obs[1], obs[-1])
            qpos = jnp.concatenate([jnp.zeros(1), obs[:1], th[None], obs[2:8]])
            qvel = obs[8:17]
        else:
            qpos = jnp.concatenate([jnp.zeros(1), obs[:8]])
            qvel = obs[8:17]
        hi = jnp.concatenate([qpos, qvel, jnp.zeros(base.nv)])
        phys = jnp.stack([hi] + [jnp.zeros_like(hi)] * (_PARTS - 1))
        state = D4RLState(phys=phys, goal=jnp.zeros(2), time=jnp.zeros((), jnp.int32))
        nxt, _, _, _, _ = base.step_env(None, state, act)
        return nxt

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
    """Scores the seed-batched models of an MBPO run on the three sets and logs
    ``model_eval/<set>/<metric>``."""

    def __init__(self, env, env_name, model_def, cfg, n_seeds):
        self.cfg = cfg
        self.heldout = load_heldout(env_name, cfg.model_eval_heldout)
        if not self.heldout:
            raise FileNotFoundError(
                "--sac.model-eval: no D4RL HalfCheetah v2 files found"
            )
        pooled = np.concatenate([o2 - o for o, _, o2 in self.heldout.values()])
        self.scale = np.maximum(pooled.std(0), 1e-6)  # fixed across runs and rounds
        self.true_step = make_true_step(env, env_name)
        fn = make_metric_fn(
            model_def, self.scale, cfg.model_eval_sigma, cfg.model_eval_samples
        )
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
        for ds, (o, a, o2) in self.heldout.items():
            m = self._shared(model_state, o, a, o2, key)
            self._log(loggers, f"d4rl_{ds}", m, step)
            for k, v in m.items():
                pooled.setdefault(k, []).append(v)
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
        nxt = self.true_step(flat(obs), flat(act)).reshape(obs.shape[:2] + (-1,))
        self._log(loggers, name, self._per_seed(model_state, obs, act, nxt, key), step)
