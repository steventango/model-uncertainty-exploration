"""In-Sample Actor-Critic (InAC; Xiao et al., 2023, arXiv 2302.14372), ported
from the official code https://github.com/hwang-ua/inac_pytorch
(core/agent/in_sample.py, core/network/*).

A dataset is a dict of arrays with a leading row axis: ``obs``, ``action``
(int ``(N,)`` for discrete actions), ``reward``, ``terminated``, ``next_obs``.
A batch is the tuple ``(obs, action, reward, terminated, next_obs)``.
``config`` is a dict with ``TAU``, ``GAMMA``, ``POLYAK``, ``EPS``,
``EXP_THRESHOLD``, plus ``BATCH_SIZE`` and ``OFFLINE_UPDATES`` for
``make_offline_train``.
"""

import itertools

import distrax
import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax.nn import initializers


class MLP(nnx.Module):
    """ReLU MLP, two hidden layers, xavier-uniform kernels, zero biases (FCNetwork)."""

    def __init__(self, in_dim, hidden_dim, out_dim, *, rngs: nnx.Rngs):
        dims = (in_dim, hidden_dim, hidden_dim)
        self.layers = nnx.List(
            [
                nnx.Linear(
                    d_in,
                    d_out,
                    kernel_init=initializers.xavier_uniform(),
                    bias_init=initializers.zeros,
                    rngs=rngs,
                )
                for d_in, d_out in itertools.pairwise(dims)
            ]
        )
        self.head = nnx.Linear(
            hidden_dim,
            out_dim,
            kernel_init=initializers.xavier_uniform(),
            bias_init=initializers.zeros,
            rngs=rngs,
        )

    def __call__(self, x):
        for layer in self.layers:
            x = nnx.relu(layer(x))
        return self.head(x)


class DiscretePolicy(nnx.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim, *, rngs: nnx.Rngs):
        self.net = MLP(obs_dim, hidden_dim, action_dim, rngs=rngs)

    def __call__(self, obs):
        return distrax.Categorical(logits=self.net(obs))


class GaussianPolicy(nnx.Module):
    """tanh-bounded mean, state-independent sigmoid-bounded log-std (MLPCont).

    The distribution itself is not squashed: dataset actions are scored as is.
    """

    min_log_std = -6.0
    max_log_std = 0.0

    def __init__(self, obs_dim, action_dim, hidden_dim, action_range, *, rngs):
        self.net = MLP(obs_dim, hidden_dim, action_dim, rngs=rngs)
        self.log_std_logits = nnx.Param(jnp.zeros(action_dim))
        self.action_range = action_range

    def __call__(self, obs):
        mu = jnp.tanh(self.net(obs)) * self.action_range
        log_std = self.min_log_std + jax.nn.sigmoid(self.log_std_logits.get_value()) * (
            self.max_log_std - self.min_log_std
        )
        return distrax.MultivariateNormalDiag(
            mu, jnp.broadcast_to(jnp.exp(log_std), mu.shape)
        )


class DoubleQ(nnx.Module):
    """Twin critics. Discrete: Q(s, .) heads indexed by action; continuous: Q(s, a)."""

    def __init__(self, obs_dim, action_dim, hidden_dim, discrete, *, rngs):
        self.discrete = discrete
        in_dim, out_dim = (
            (obs_dim, action_dim) if discrete else (obs_dim + action_dim, 1)
        )
        self.q1 = MLP(in_dim, hidden_dim, out_dim, rngs=rngs)
        self.q2 = MLP(in_dim, hidden_dim, out_dim, rngs=rngs)

    def __call__(self, obs, action):
        if self.discrete:
            idx = action[..., None].astype(jnp.int32)
            q1 = jnp.take_along_axis(self.q1(obs), idx, axis=-1)[..., 0]
            q2 = jnp.take_along_axis(self.q2(obs), idx, axis=-1)[..., 0]
        else:
            x = jnp.concatenate([obs, action], axis=-1)
            q1 = self.q1(x)[..., 0]
            q2 = self.q2(x)[..., 0]
        return jnp.minimum(q1, q2), q1, q2


class InACAgent(nnx.Module):
    """Policy pi, behaviour policy beh_pi, twin critic q (+ target), value_net."""

    def __init__(
        self, obs_dim, action_dim, hidden_dim, discrete, action_range=1.0, *, rngs
    ):
        if discrete:
            self.pi = DiscretePolicy(obs_dim, action_dim, hidden_dim, rngs=rngs)
            self.beh_pi = DiscretePolicy(obs_dim, action_dim, hidden_dim, rngs=rngs)
        else:
            self.pi = GaussianPolicy(
                obs_dim, action_dim, hidden_dim, action_range, rngs=rngs
            )
            self.beh_pi = GaussianPolicy(
                obs_dim, action_dim, hidden_dim, action_range, rngs=rngs
            )
        self.q = DoubleQ(obs_dim, action_dim, hidden_dim, discrete, rngs=rngs)
        self.value_net = MLP(obs_dim, hidden_dim, 1, rngs=rngs)
        self.q_target = nnx.clone(self.q)


class InACOptimizers(nnx.Module):
    def __init__(self, agent: InACAgent, lr: float):
        self.pi = nnx.Optimizer(agent.pi, optax.adam(lr), wrt=nnx.Param)
        self.beh_pi = nnx.Optimizer(agent.beh_pi, optax.adam(lr), wrt=nnx.Param)
        self.q = nnx.Optimizer(agent.q, optax.adam(lr), wrt=nnx.Param)
        self.value = nnx.Optimizer(agent.value_net, optax.adam(lr), wrt=nnx.Param)


def polyak_update(source: nnx.Module, target: nnx.Module, polyak: float):
    """target <- polyak * target + (1 - polyak) * source."""
    new = optax.incremental_update(
        nnx.state(source, nnx.Param), nnx.state(target, nnx.Param), 1.0 - polyak
    )
    nnx.update(target, new)


def inac_update(agent: InACAgent, optimizers: InACOptimizers, batch, key, config):
    """One InAC step (official ``InSampleAC.update``): beta, V, Q, pi, then target.

    Updates the modules in place and returns a dict of scalar losses/diagnostics.
    """
    obs, action, reward, terminated, next_obs = batch
    tau, gamma = config["TAU"], config["GAMMA"]
    key_v, key_q = jax.random.split(key)

    # Behaviour policy: maximum likelihood on dataset actions.
    def beta_loss_fn(beh_pi):
        return -beh_pi(obs).log_prob(action).mean()

    loss_beta, grads = nnx.value_and_grad(beta_loss_fn)(agent.beh_pi)
    optimizers.beh_pi.update(agent.beh_pi, grads)

    # V(s) -> E_{a~pi}[min Q_targ(s, a) - tau log pi(a|s)].
    a_pi, logp_pi = agent.pi(obs).sample_and_log_prob(seed=key_v)
    min_q_pi, _, _ = agent.q_target(obs, a_pi)
    v_target = jax.lax.stop_gradient(min_q_pi - tau * logp_pi)

    def value_loss_fn(value_net):
        v = value_net(obs)[..., 0]
        return (0.5 * (v - v_target) ** 2).mean(), v

    (loss_v, v), grads = nnx.value_and_grad(value_loss_fn, has_aux=True)(
        agent.value_net
    )
    optimizers.value.update(agent.value_net, grads)

    # Q(s, a) -> r + gamma (1 - term) E_{a'~pi}[min Q_targ(s', a') - tau log pi(a'|s')],
    # as the official code does; the paper's Eq. (q-loss) bootstraps on v(s').
    next_a, next_logp = agent.pi(next_obs).sample_and_log_prob(seed=key_q)
    min_q_next, _, _ = agent.q_target(next_obs, next_a)
    q_target = jax.lax.stop_gradient(
        reward + gamma * (1.0 - terminated) * (min_q_next - tau * next_logp)
    )

    def q_loss_fn(q):
        min_q, q1, q2 = q(obs, action)
        loss = 0.5 * (
            (0.5 * (q_target - q1) ** 2).mean() + (0.5 * (q_target - q2) ** 2).mean()
        )
        return loss, min_q

    (loss_q, min_q), grads = nnx.value_and_grad(q_loss_fn, has_aux=True)(agent.q)
    optimizers.q.update(agent.q, grads)

    # Policy: in-sample softmax weights exp((Q - V)/tau - log beta), clipped,
    # with the just-updated Q, V and beta.
    min_q_new, _, _ = agent.q(obs, action)
    value_new = agent.value_net(obs)[..., 0]
    beh_logp = agent.beh_pi(obs).log_prob(action)
    weight = jax.lax.stop_gradient(
        jnp.clip(
            jnp.exp((min_q_new - value_new) / tau - beh_logp),
            config["EPS"],
            config["EXP_THRESHOLD"],
        )
    )

    def pi_loss_fn(pi):
        return -(weight * pi(obs).log_prob(action)).mean()

    loss_pi, grads = nnx.value_and_grad(pi_loss_fn)(agent.pi)
    optimizers.pi.update(agent.pi, grads)

    polyak_update(agent.q, agent.q_target, config["POLYAK"])

    return {
        "beta": loss_beta,
        "actor": loss_pi,
        "critic": loss_q,
        "value": loss_v,
        "q_info": min_q.mean(),
        "v_info": v.mean(),
        "logp_info": logp_pi.mean(),
    }


def sample_batch(dataset, count, key, batch_size):
    """Uniformly sample ``batch_size`` rows from the first ``count`` of ``dataset``.

    ``count`` may be traced, so a fixed-size buffer can fill up under ``jit``.
    """
    idx = jax.random.randint(key, (batch_size,), 0, count)
    return (
        dataset["obs"][idx],
        dataset["action"][idx],
        dataset["reward"][idx].astype(jnp.float32),
        dataset["terminated"][idx].astype(jnp.float32),
        dataset["next_obs"][idx],
    )


def make_offline_train(config):
    """``train(agent, optimizers, dataset, count, key) -> losses``:
    ``OFFLINE_UPDATES`` InAC steps on the first ``count`` rows of ``dataset``,
    updating ``agent`` and ``optimizers`` in place. Each loss is a
    per-update series of shape ``(OFFLINE_UPDATES,)``.
    """

    def train(agent, optimizers, dataset, count, key):
        def step(carry, key):
            agent, optimizers = carry
            key_sample, key_update = jax.random.split(key)
            batch = sample_batch(dataset, count, key_sample, config["BATCH_SIZE"])
            losses = inac_update(agent, optimizers, batch, key_update, config)
            return (agent, optimizers), losses

        keys = jax.random.split(key, config["OFFLINE_UPDATES"])
        _, losses = nnx.scan(step)((agent, optimizers), keys)
        return losses

    return train
