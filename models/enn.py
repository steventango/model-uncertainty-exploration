from functools import partial
from typing import Literal

import distrax
import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax.scipy.stats import norm

from batching import make_compacting_while
from models.base import WorldModel, head_out_features, register_model
from networks import ENN, effective_fan_in_init


class ENNModel(WorldModel):
    """ENN-based dynamics model. Epistemic uncertainty via index-variable sampling.

    ``head`` selects the output:
      deterministic: point estimate of the normalized delta-obs (+ reward/terminated).
      gaussian: diagonal Gaussian over the normalized delta-obs (aleatoric noise).
      categorical: distribution over the next state (Discrete obs, one-hot encoded).
    For the distributional heads each epistemic index z yields a full predictive
    distribution; exploration uses only the disagreement across z (epistemic).
    """

    def __init__(
        self,
        enn: ENN,
        in_features: int,
        obs_dim: int,
        act_dim: int | None = None,
        eps: float = 1e-8,
        predict_reward_terminated: bool = True,
        head: Literal["deterministic", "gaussian"] = "deterministic",
        bootstrap: Literal["none", "bernoulli", "gaussian"] = "none",
        bootstrap_noise: float = 1.0,
        l2: float = 0.0,
        weight_decay: float | None = None,
        label_smoothing: float = 0.0,
        *,
        min_scale: float,
        beta_nll: float,
        rngs: nnx.Rngs,
        logvar_bounds: bool = False,
        elite_samples: int = 0,
        num_elites: int = 5,
        early_stop_patience: int = 0,
        max_epochs: int = 1000,
        min_epoch_steps: int = 50,
        epinet_loc_only: bool = False,
        decouple_base: bool = False,
        nll_scale: float = 1.0,
    ):
        super().__init__(
            in_features=in_features,
            obs_dim=obs_dim,
            act_dim=act_dim,
            eps=eps,
            predict_reward_terminated=predict_reward_terminated,
        )
        head_out_features(head, obs_dim, predict_reward_terminated)  # validates
        self.head = head
        self.min_scale = min_scale
        self.logvar_bounds = logvar_bounds
        if logvar_bounds:  # PETS/MBPO init, in normalized delta-obs units
            self.max_logvar = nnx.Param(jnp.full((obs_dim,), 0.5, jnp.float32))
            self.min_logvar = nnx.Param(jnp.full((obs_dim,), -10.0, jnp.float32))
        self.beta_nll = beta_nll
        self.enn = enn
        self.bootstrap = bootstrap
        self.bootstrap_noise = bootstrap_noise
        self.l2 = l2
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.bootstrap_key = nnx.Variable(rngs.bootstrap())
        self.elite_samples = elite_samples
        self.early_stop_patience = early_stop_patience
        self.max_epochs = max_epochs
        self.min_epoch_steps = min_epoch_steps
        self.epinet_loc_only = epinet_loc_only
        self.decouple_base = decouple_base
        self.nll_scale = nll_scale
        if elite_samples:
            self.elite_z = nnx.Variable(jnp.zeros((num_elites, enn.index_dim)))

    @property
    def index_dim(self):
        return self.enn.index_dim

    def predict_sample(self, x, index):
        """Single input x, single index vector → sample output."""
        y, ys = self.enn(x, index)
        if self.epinet_loc_only and self.head == "gaussian":
            # the index perturbs only the mean; the log-variance is the base net's
            ys = jnp.concatenate([ys[..., : self.obs_dim], y[..., self.obs_dim :]], -1)
        return ys

    def sample_index(self, key, num_samples: int):
        if self.elite_samples:  # one of the held-out-best indices (MBPO elites)
            z = self.elite_z[...]
            return z[jax.random.randint(key, (num_samples,), 0, z.shape[0])]
        return jax.random.normal(key, (num_samples, self.index_dim))

    def predict_mean(self, x):
        """Expected normalized delta-obs from the base network for a single input.

        gaussian: the Gaussian loc. categorical: the next-state probabilities
        (there is no delta; see ``predict_next_obs``).
        """
        y, _ = self.enn.base(x)
        if self.head == "gaussian":
            return y[..., : self.obs_dim]
        if self.head == "categorical":
            return jax.nn.softmax(y, axis=-1)
        return y

    # --- Distributional heads ---

    def build_input(self, obs, action):
        """Categorical: obs holds Discrete state indices; encode them one-hot."""
        if self.head == "categorical":
            obs = jax.nn.one_hot(jnp.reshape(obs, (-1,)), self.obs_dim)
        return super().build_input(obs, action)

    def _loc_scale(self, y):
        loc, raw_scale = y[..., : self.obs_dim], y[..., self.obs_dim :]
        if self.logvar_bounds:
            mx, mn = self.max_logvar[...], self.min_logvar[...]
            logvar = mx - jax.nn.softplus(mx - raw_scale)
            logvar = mn + jax.nn.softplus(logvar - mn)
            return loc, jnp.exp(0.5 * logvar)
        return loc, jax.nn.softplus(raw_scale) + self.min_scale

    def dist_from_output(self, y) -> distrax.Distribution:
        """Raw network output → distrax predictive distribution."""
        if self.head == "gaussian":
            return distrax.MultivariateNormalDiag(*self._loc_scale(y))
        if self.head == "categorical":
            return distrax.Categorical(logits=y)
        raise ValueError("deterministic head has no predictive distribution")

    def sample_delta(self, x, index, key):
        if self.head == "deterministic":
            return super().sample_delta(x, index, key)
        if self.head == "categorical":
            raise NotImplementedError(
                "categorical predicts the next state, not a delta; use predict_next_obs"
            )
        return self.dist_from_output(self.predict_sample(x, index)).sample(seed=key)

    def predict_next_obs(self, x, obs, index, key, mean: bool):
        if self.head != "categorical":
            return super().predict_next_obs(x, obs, index, key, mean)
        # Discrete obs are state indices: the sampled class, or the mode.
        if mean:
            next_obs = jnp.argmax(self.predict_mean(x), axis=-1)
        else:
            dist = self.dist_from_output(self.predict_sample(x, index))
            next_obs = dist.sample(seed=key)
        return next_obs.astype(obs.dtype)

    def _targets(self, obs, next_obs):
        """Distribution-space targets: next-state class or normalized delta-obs."""
        if self.head == "categorical":
            return jnp.reshape(next_obs, (-1,)).astype(jnp.int32)
        return self.normalize_delta_obs(next_obs - obs)

    def nll(self, x, obs, next_obs):
        """Joint NLL of the normalized delta-obs under the base network's predictive
        distribution (epinet and index excluded). Zero for the deterministic head."""
        if self.head == "deterministic":
            return super().nll(x, obs, next_obs)
        y, _ = self.enn.base(x)
        return -self.dist_from_output(y).log_prob(self._targets(obs, next_obs))

    def update_stats(self, dataset, pointer):
        if self.head == "categorical":
            # Obs are state indices, encoded one-hot in build_input. Nothing to
            # normalize: a per-column std is ~0 for unvisited states and would
            # blow up the input, deltas are not regressed, and the reward is
            # the oracle's. The identity stats from __init__ stay in place.
            return
        super().update_stats(dataset, pointer)

    def uncertainty(self, x, z, kind="std", reduce_output=True):
        """Epistemic-only uncertainty at a single x over S indices z.

        Aleatoric noise is excluded: it is the spread *within* each index's
        predictive distribution, while these measure disagreement *across* z.
          categorical, eig: BALD mutual information H[E_z p] - E_z H[p], split
            into per-class terms that sum to it.
          gaussian, eig: ½ log(1 + Var_z[μ] / E_z[σ²]) per obs dim (Gaussian
            information gain with the predicted aleatoric noise).
          std: sqrt(Var_z) of the mean parameters (probs or μ).
        """
        if self.head == "deterministic":
            return super().uncertainty(x, z, kind, reduce_output)
        y = self.predict_samples(x, z)  # (S, out_features)
        if self.head == "categorical":
            p = jax.nn.softmax(y, axis=-1)
            if kind == "eig":
                p_bar = p.mean(axis=0)
                u = -jax.scipy.special.xlogy(p_bar, p_bar) + jax.scipy.special.xlogy(
                    p, p
                ).mean(axis=0)
            else:
                u = p.std(axis=0)
            return u.sum(axis=-1) if reduce_output else u
        loc, scale = self._loc_scale(y)
        if kind == "eig":
            u = 0.5 * jnp.log1p(loc.var(axis=0) / (scale**2).mean(axis=0))
        else:
            u = loc.std(axis=0)
        return u.sum(axis=-1) if reduce_output else u

    def bootstrap_c(self, indices, num: int):
        key = self.bootstrap_key[...]
        c = jax.vmap(
            lambda i: jax.random.normal(
                jax.random.fold_in(key, i), (num, self.index_dim)
            )
        )(indices)
        return c / jnp.linalg.norm(c, axis=-1, keepdims=True)


def _bootstrap(model: ENNModel, indices, z, num_outputs: int, p: float = 0.5):
    n = indices.shape[0]
    keep = jnp.ones(n, dtype=bool)
    noise = jnp.zeros((n, num_outputs))
    if model.bootstrap == "bernoulli":
        cz = model.bootstrap_c(indices, 1)[:, 0] @ z
        keep = cz > norm.ppf(p)
    elif model.bootstrap == "gaussian":
        noise = model.bootstrap_noise * (model.bootstrap_c(indices, num_outputs) @ z)
    return keep, noise


def _loss_fn(model: ENNModel, batch, indices, rngs: nnx.Rngs):
    x = model.build_input(batch.obs, batch.action)
    x = model.normalize_input(x)
    z = jax.random.normal(rngs(), shape=(model.index_dim,))
    logits = model.batch_predict_sample(x, z)
    num_outputs = model.obs_dim + int(model.predict_reward_terminated)
    keep, noise = _bootstrap(model, indices, z, num_outputs)

    def masked_mean(loss):
        return jnp.where(keep.any(), jnp.mean(loss, where=keep), 0.0)

    if model.head == "categorical":
        target = model._targets(batch.obs, batch.info["final_observation"])
        soft = optax.smooth_labels(
            jax.nn.one_hot(target, model.obs_dim), model.label_smoothing
        )
        nll = masked_mean(-(soft * jax.nn.log_softmax(logits)).sum(-1))
        return nll, (nll, jnp.zeros(()), jnp.zeros(()))

    delta_next_state = batch.info["final_observation"] - batch.obs
    delta_next_state = model.normalize_delta_obs(delta_next_state)
    delta_next_state_target = delta_next_state + noise[:, : model.obs_dim]

    if model.head == "gaussian":
        if model.decouple_base:
            # base on its own likelihood; the epinet on top of the stopped base (its
            # inputs are already stopped), so index noise never reaches the base
            yb = model.enn.base(x)[0]
            nll = masked_mean(_beta_nll(model, yb, delta_next_state_target))
            ys = jax.lax.stop_gradient(yb) + (logits - yb)
            nll = nll + masked_mean(_beta_nll(model, ys, delta_next_state_target))
        else:
            nll = masked_mean(_beta_nll(model, logits, delta_next_state_target))
        nll = model.nll_scale * nll
        loss = nll
        if model.logvar_bounds:  # keeps the bounds tight (PETS)
            loss += 0.01 * (model.max_logvar[...].sum() - model.min_logvar[...].sum())
        return loss, (nll, jnp.zeros(()), jnp.zeros(()))

    delta_next_state_loss = (
        logits[..., : model.obs_dim] - delta_next_state_target
    ) ** 2
    delta_next_state_loss = masked_mean(delta_next_state_loss.mean(-1))

    if model.predict_reward_terminated:
        reward_target = model.normalize_reward(batch.reward) + noise[:, model.obs_dim]
        reward_loss = (logits[..., -2] - reward_target) ** 2
        reward_loss = masked_mean(reward_loss)

        terminated_target = batch.terminated.astype(jnp.float32)
        terminated_pred = logits[..., -1]
        terminated_loss = optax.sigmoid_binary_cross_entropy(
            terminated_pred, terminated_target
        )
        terminated_loss = masked_mean(terminated_loss)
    else:
        reward_loss = jnp.zeros(())
        terminated_loss = jnp.zeros(())

    loss = delta_next_state_loss + reward_loss + terminated_loss
    return loss, (delta_next_state_loss, reward_loss, terminated_loss)


def _beta_nll(model: ENNModel, y, target):
    """Per-point Gaussian NLL, each dim weighted by sg(σ^2β) (Seitzer et al. 2022).

    β=0 is the NLL; β=1 gives the mean the MSE gradient. The per-point optimum
    (μ, σ) is unchanged; only the weighting across points differs.
    """
    loc, scale = model._loc_scale(y)
    nll = 0.5 * ((target - loc) / scale) ** 2 + jnp.log(scale)
    weight = jax.lax.stop_gradient(scale ** (2 * model.beta_nll))
    return (weight * nll).mean(-1)


@nnx.jit
def _train_step(
    model: ENNModel,
    optimizer: nnx.Optimizer,
    metrics: nnx.MultiMetric,
    rngs: nnx.Rngs,
    batch,
    indices,
):
    grad_fn = nnx.value_and_grad(_loss_fn, has_aux=True)
    (loss, aux), grads = grad_fn(model, batch, indices, rngs)
    delta_next_state_loss, reward_loss, terminated_loss = aux
    metrics.update(
        loss=loss,
        delta_next_state_loss=delta_next_state_loss,
        reward_loss=reward_loss,
        terminated_loss=terminated_loss,
    )
    optimizer.update(model, grads)


@nnx.jit
def _eval_step(
    model: ENNModel,
    metrics: nnx.MultiMetric,
    rngs: nnx.Rngs,
    batch,
    indices,
):
    loss, aux = _loss_fn(model, batch, indices, rngs)
    delta_next_state_loss, reward_loss, terminated_loss = aux
    metrics.update(
        loss=loss,
        delta_next_state_loss=delta_next_state_loss,
        reward_loss=reward_loss,
        terminated_loss=terminated_loss,
    )


def _start_fit(model: ENNModel, optimizer: nnx.Optimizer, dataset, pointer):
    model.update_stats(dataset, pointer)
    decay = model.l2 / pointer if model.weight_decay is None else model.weight_decay
    optimizer.opt_state.hyperparams["l2"][...] = decay


def _train_model(
    model: ENNModel,
    optimizer: nnx.Optimizer,
    metrics: nnx.MultiMetric,
    dataset,
    update_steps: int,
    pointer: int,
    minibatch_size: int,
    rngs: nnx.Rngs,
):
    _start_fit(model, optimizer, dataset, pointer)

    if model.elite_samples:  # hold out min(20%, 5000) random rows for elite ranking
        N = dataset.obs.shape[0]
        HM = min(5000, N)
        n = jnp.asarray(pointer)
        H = jnp.minimum((n * 0.2).astype(jnp.int32), HM)
        perm = jnp.argsort(jnp.where(jnp.arange(N) < n, jax.random.uniform(rngs(), (N,)), 2.0))

        def draw(key):
            return perm[H + jax.random.randint(key, (minibatch_size,), 0, jnp.maximum(n - H, 1))]
    else:

        def draw(key):
            return jax.random.randint(key, (minibatch_size,), 0, pointer)

    def train_step_fn(train_state, _):
        model, optimizer, metrics, rngs = train_state
        indices = draw(rngs())
        minibatch = jax.tree_util.tree_map(
            lambda x: jnp.take(x, indices, axis=0), dataset
        )
        metrics.reset()
        _train_step(model, optimizer, metrics, rngs, minibatch, indices)
        return (model, optimizer, metrics, rngs), metrics.compute()

    train_state = (model, optimizer, metrics, rngs)
    _, history = nnx.scan(train_step_fn, length=update_steps)(train_state, None)
    if model.elite_samples:
        hold = perm[:HM]
        w = (jnp.arange(HM) < H).astype(jnp.float32)
        x = model.normalize_input(model.build_input(dataset.obs[hold], dataset.action[hold]))
        y = model.normalize_delta_obs(dataset.info["final_observation"][hold] - dataset.obs[hold])
        z = jax.random.normal(rngs(), (model.elite_samples, model.index_dim))
        pred = model.batch_predict_samples(x, z)[..., : model.obs_dim]  # (K, H, obs)
        mse = (((pred - y[None]) ** 2).mean(-1) * w).sum(-1) / jnp.maximum(w.sum(), 1.0)
        k = model.elite_z[...].shape[0]
        model.elite_z[...] = z[jnp.argsort(mse)[:k]]
        history = {**history, "elite_mse": jnp.broadcast_to(jnp.sort(mse)[:k].mean(), (update_steps,))}
    return history


# MBPO's model training (bnn.py ``train``), for one seed: epochs over a shuffled
# training split until no epoch has improved the holdout delta-obs MSE by more than 1%
# for more than ``early_stop_patience`` epochs (or ``max_epochs``), then restore the
# weights of the last epoch that did (``_set_state``).
#
# Holdout: every row with index % 5 == 4 (20%), never trained on, so the warm-started
# net has not seen it (MBPO redraws a random one each call, which leaks); scored on
# at most 5000 of them, spread over the buffer. Scored on the base net's loc.


def _start_early_stop(model, optimizer, metrics, dataset, pointer, rngs):
    """The fit up to its first epoch: ``(per_row, carry)`` for :func:`_epoch`."""
    _start_fit(model, optimizer, dataset, pointer)
    if model.elite_samples:
        rngs()  # the elite holdout's key, unused here; keeps the random stream
    N = dataset.obs.shape[0]
    HR = max(1, min(5000, N // 5))
    K = jnp.asarray(pointer) // 5  # holdout rows below the pointer: 4, 9, ..., 5K - 1
    j = jnp.arange(HR)
    hold = jnp.minimum(5 * jnp.where(K <= HR, j, (j * K) // HR) + 4, N - 1)
    w = (j < K).astype(jnp.float32)
    x = model.normalize_input(model.build_input(dataset.obs[hold], dataset.action[hold]))
    y = model.normalize_delta_obs(dataset.info["final_observation"][hold] - dataset.obs[hold])
    holdout = (x, y, w)
    best = jax.tree.map(jnp.copy, nnx.to_pure_dict(nnx.state(model, nnx.Param)))
    state = nnx.state((model, optimizer, metrics, rngs))
    carry = (state, best, _holdout_mse(model, *holdout), jnp.int32(0), jnp.int32(0), jnp.zeros(()))
    return (dataset, holdout), carry


def _holdout_mse(model, x, y, w):
    pred, _ = model.enn.base(x)
    se = ((pred[..., : model.obs_dim] - y) ** 2).mean(-1)
    return (se * w).sum() / jnp.maximum(w.sum(), 1.0)


def _running(carry, patience: int, max_epochs: int):
    *_, since, ep, _ = carry
    return (since <= patience) & (ep < max_epochs)


def _epoch(graphdef, minibatch_size: int, pointer, per_row, carry):
    dataset, holdout = per_row
    state, best, best_mse, since, ep, _ = carry
    model, optimizer, metrics, rngs = nnx.merge(graphdef, state)
    N, B = dataset.obs.shape[0], minibatch_size
    rows = jnp.arange(N)
    train_ok = (rows < pointer) & (rows % 5 != 4)
    n_train = jnp.maximum(train_ok.sum(), 1)
    # at least min_epoch_steps per epoch: with ~1000 rows a pass is ~3 steps, too few
    # for the untrained net to gain 1% in the patience window, and every retrain then
    # rewinds to the untrained weights (MBPO first trains at 5000 rows, 7 nets).
    steps = jnp.maximum((n_train + B - 1) // B, model.min_epoch_steps)
    perm = jnp.argsort(jnp.where(train_ok, jax.random.uniform(rngs(), (N,)), 2.0))
    metrics.reset()

    def step(i, objs):
        m, o, me, r = objs
        idx = perm[(i * B + jnp.arange(B)) % n_train]
        batch = jax.tree_util.tree_map(lambda a: jnp.take(a, idx, axis=0), dataset)
        _train_step(m, o, me, r, batch, idx)
        return m, o, me, r

    objs = nnx.fori_loop(0, steps, step, (model, optimizer, metrics, rngs))
    model, _, metrics, _ = objs
    mse = _holdout_mse(model, *holdout)
    better = mse < 0.99 * best_mse  # bnn.py _save_best: improvement > 1%
    cur = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    best = jax.tree.map(lambda a, b: jnp.where(better, a, b), cur, best)
    best_mse = jnp.where(better, mse, best_mse)
    since = jnp.where(better, 0, since + 1)
    loss = metrics.compute()["loss"]
    return nnx.state(objs), best, best_mse, since, ep + 1, loss


def _finish_early_stop(model, optimizer, metrics, rngs, carry):
    state, best, best_mse, _, ep, loss = carry
    nnx.update((model, optimizer, metrics, rngs), state)
    params = nnx.state(model, nnx.Param)
    nnx.replace_by_pure_dict(params, best)
    nnx.update(model, params)
    return {"loss": loss[None], "holdout_mse": best_mse[None], "epochs": ep[None]}


def _make_batched_model(
    model_config,
    in_features,
    obs_dim,
    out_features,
    act_dim,
    keys,
    predict_reward_terminated: bool = True,
    head: Literal["deterministic", "gaussian"] = "deterministic",
):
    # Active inputs per example: a one-hot block (Discrete obs / action) has 1 active
    # entry, a dense block has all of its entries active.
    obs_active = 1 if head == "categorical" else obs_dim
    act_active = 1 if act_dim is not None else in_features - obs_dim
    fan_in = obs_active + act_active

    @nnx.vmap
    def build(key):
        rngs = nnx.Rngs(key)
        epinet = model_config["EPINET"]
        enn = ENN(
            in_features,
            model_config["HIDDEN_DIM"],
            epinet["learnable_hidden_dim"],
            epinet["prior_hidden_dim"],
            out_features,
            epinet["index_dim"],
            use_layer_norm=model_config.get("USE_LAYER_NORM", False),
            num_layers=model_config["NUM_LAYERS"],
            activation=model_config["ACTIVATION"],
            prior_scale=model_config["PRIOR_SCALE"],
            first_kernel_init=effective_fan_in_init(in_features, fan_in),
            epinet_num_layers=epinet["num_layers"],
            epinet_activation=epinet["activation"],
            epinet_prior=epinet.get("prior", "mlp"),
            epinet_rfn_lengthscale=epinet.get("rfn_lengthscale", 1.0),
            epinet_rfn_features=epinet.get("rfn_features", 1024),
            epinet_input=epinet.get("input", "raw"),
            rngs=rngs,
        )
        init_scale = model_config.get("INIT_SCALE", 1.0)
        if init_scale != 1.0:
            for _, node in nnx.iter_graph(enn.base):
                if isinstance(node, nnx.Linear):
                    node.kernel[...] = node.kernel[...] * init_scale
        model = ENNModel(
            enn,
            in_features,
            obs_dim,
            act_dim=act_dim,
            predict_reward_terminated=predict_reward_terminated,
            head=head,
            min_scale=model_config["MIN_SCALE"],
            beta_nll=model_config["BETA_NLL"],
            logvar_bounds=model_config.get("LOGVAR_BOUNDS", False),
            elite_samples=model_config.get("ELITE_SAMPLES", 0),
            num_elites=model_config.get("NUM_ELITES", 5),
            early_stop_patience=model_config.get("EARLY_STOP_PATIENCE", 0),
            max_epochs=model_config.get("MAX_EPOCHS", 1000),
            min_epoch_steps=model_config.get("MIN_EPOCH_STEPS", 50),
            epinet_loc_only=model_config.get("EPINET_LOC_ONLY", False),
            decouple_base=model_config.get("DECOUPLE_BASE", False),
            nll_scale=model_config.get("NLL_SCALE", 1.0),
            bootstrap=model_config["BOOTSTRAP"],
            bootstrap_noise=model_config["BOOTSTRAP_NOISE"],
            l2=model_config["L2"],
            weight_decay=model_config["WEIGHT_DECAY"],
            label_smoothing=model_config["LABEL_SMOOTHING"],
            rngs=rngs,
        )
        if model_config["WEIGHT_DECAY"] is None:
            tx = optax.inject_hyperparams(
                lambda l2: optax.chain(
                    optax.add_decayed_weights(l2),
                    optax.adamw(model_config["LR"], weight_decay=1e-4),
                )
            )(l2=0.0)
        else:
            tx = optax.inject_hyperparams(
                lambda l2: optax.adamw(model_config["LR"], weight_decay=l2)
            )(l2=0.0)
        not_prior_params = nnx.All(nnx.Param, nnx.Not(nnx.PathContains("prior")))
        optimizer = nnx.Optimizer(model, tx, wrt=not_prior_params)
        metrics = nnx.MultiMetric(
            loss=nnx.metrics.Average("loss"),
            delta_next_state_loss=nnx.metrics.Average("delta_next_state_loss"),
            reward_loss=nnx.metrics.Average("reward_loss"),
            terminated_loss=nnx.metrics.Average("terminated_loss"),
        )
        return model, optimizer, metrics

    model, optimizer, metrics = build(keys)
    return model, (optimizer, metrics)


def _make_batched_train_model(update_steps, minibatch_size):
    def core(model, optimizer, metrics, dataset, pointer, rngs):
        return _train_model(
            model,
            optimizer,
            metrics,
            dataset,
            update_steps,
            pointer,
            minibatch_size,
            rngs,
        )

    batched = nnx.jit(nnx.vmap(core, in_axes=(0, 0, 0, 0, None, 0), out_axes=0))

    start = nnx.jit(nnx.vmap(_start_early_stop, in_axes=(0, 0, 0, 0, None, 0)))
    finish = nnx.jit(nnx.vmap(_finish_early_stop))
    fits = {}  # the compacting loop per graph definition (one, in practice)

    def train_early_stop(model, optimizer, metrics, dataset, pointer, rngs):
        per_row, carry = start(model, optimizer, metrics, dataset, pointer, rngs)
        key = nnx.graphdef((model, optimizer, rngs))  # metrics' definition is unhashable
        if key not in fits:
            graphdef = nnx.graphdef((model, optimizer, metrics, rngs))
            fits[key] = make_compacting_while(
                partial(_running, patience=model.early_stop_patience, max_epochs=model.max_epochs),
                partial(_epoch, graphdef, minibatch_size),
            )
        carry = fits[key](pointer, per_row, carry)
        return finish(model, optimizer, metrics, rngs, carry)

    def train_fn(model, train_state, dataset, pointer, rngs):
        optimizer, metrics = train_state
        fit = train_early_stop if model.early_stop_patience else batched
        return fit(model, optimizer, metrics, dataset, pointer, rngs)

    return train_fn


register_model("enn")(
    {
        "make_batched_model": _make_batched_model,
        "make_batched_train_model": _make_batched_train_model,
    }
)
