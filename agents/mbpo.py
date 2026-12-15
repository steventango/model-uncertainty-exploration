"""MBPO (Janner et al. 2019): SAC on short model rollouts branched from real states.

Each update fits the world model to the replay buffer, then, for the real-env
steps of the latest rollout, in chunks of ``rollout_freq`` steps:
  * branches ``rollouts_per_step * rollout_freq`` rollouts of ``rollout_length``
    model steps from uniformly sampled buffer states with the current policy,
    into a FIFO model buffer, and
  * takes ``updates_per_step * rollout_freq`` SAC gradient steps on batches that
    are ``real_ratio`` real data and the rest model data.

As in :class:`agents.model_based.ModelBasedAgent`, two SAC learners per seed
share the world model, each with its own model buffer of its own rollouts:
explore trains on ``alpha * r + beta * u(s, a)`` (``u`` the model's uncertainty
bonus, ``--alpha``/``--beta``) and acts in the real env by sampling; eval trains
on the task reward ``r`` and is evaluated deterministically (tanh of the mean).

With ``--offline-dataset``, the buffer's first ``size - step`` rows are offline
data and the first update comes before any real-env step: the model fits them,
and SAC trains for ``offline_env_steps`` steps' worth (``--sac.jumpstart full``),
waits for online data (``model``, whose SAC never samples the offline rows), or
starts from actors and critics that offline InAC trained on them (``inac``).
"""

import functools
import math
import os
import time
from typing import Any, ClassVar, NamedTuple

import distrax
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx
from gymnax.environments import environment, spaces

import inac
import validation
from agents.base import Config, Env, Experience, PolicyState
from batching import seed_slice, vsplit
from config import SACConfig
from logger import ExperimentLogger, log_time, log_validation
from model_env import ModelEnvironment, ModelEnvState
from model_eval import ModelEvaluator
from models import make_batched_model, make_batched_rngs, make_batched_train_model
from models.base import WorldModel
from planning_diag import PlanningDiagnostics
from ppo import unstack_train_state
from sac import SAC, SACActor, SACCritic, SACPolicy, SACState


class ModelBuffer(NamedTuple):
    """FIFO buffer of model transitions; SAC's actions, in [-1, 1]."""

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    next_obs: jax.Array
    done: jax.Array
    ptr: jax.Array
    count: jax.Array


class MBPOState(NamedTuple):
    models: WorldModel
    model_train_state: Any
    rngs: nnx.Rngs
    sac: SACState  # (B, L): seeds, learners
    model_buffer: ModelBuffer  # (B, L): each learner rolls out its own policy


def _env_affine(low, high):
    """Elementwise map of [-1, 1] onto [low, high]."""
    low, high = jnp.asarray(low), jnp.asarray(high)
    return distrax.ScalarAffine(shift=(high + low) / 2, scale=(high - low) / 2)


class EnvActionPolicy(nnx.Module):
    """Maps a SAC policy's [-1, 1] actions affinely onto the env's Box bounds."""

    def __init__(self, policy: SACPolicy, low: tuple, high: tuple):
        self.policy = policy
        self.low = low
        self.high = high

    def __call__(self, obs):
        pi, value = self.policy(obs)
        affine = distrax.Block(_env_affine(self.low, self.high), 1)
        return distrax.Transformed(pi, affine), value


def _masked_mean_std(x, lo, count):
    """Per-dim mean and std over rows [lo, count) of ``x`` (N, d)."""
    i = jnp.arange(x.shape[0])
    mask = ((i >= lo) & (i < count))[:, None]
    mean = jnp.mean(x, axis=0, where=mask)
    std = jnp.sqrt(jnp.mean((x - mean) ** 2, axis=0, where=mask))
    return mean, std + 1e-6


class _InACPolicy(nnx.Module):
    """A SAC actor as inac.py calls a policy: obs -> action distribution."""

    def __init__(self, actor: SACActor):
        self.actor = actor

    def __call__(self, obs):
        return self.actor.dist(obs)[0]


class _InACTwinQ(nnx.Module):
    """A SAC critic as inac.py calls one: (min Q, Q1, Q2)."""

    def __init__(self, critic: SACCritic):
        self.critic = critic

    def __call__(self, obs, action):
        q1, q2 = self.critic(obs, action)
        return jnp.minimum(q1, q2), q1, q2


class _InACValue(nnx.Module):
    """InAC's V(s), on obs normalized as the SAC networks normalize them."""

    def __init__(self, obs_dim, hidden_dim, mean, std, *, rngs):
        self.net = inac.MLP(obs_dim, hidden_dim, 1, rngs=rngs)
        self.obs_mean = nnx.Variable(mean)
        self.obs_std = nnx.Variable(std)

    def __call__(self, obs):
        return self.net((obs - self.obs_mean[...]) / self.obs_std[...])


class _SACInAC(inac.InACAgent):
    """InAC on one SAC learner: its actor is pi, its critics q and q_target. The
    behaviour policy (a fresh SAC actor) and V(s) exist for InAC only."""

    def __init__(self, sac: SAC, s: SACState, key):
        k_beh, k_value = jax.random.split(key)
        mean, std = s.actor["obs_mean"][...], s.actor["obs_std"][...]
        beh = sac.set_obs_stats(sac.init(k_beh), mean, std).actor
        self.pi = _InACPolicy(sac.actor(s.actor))
        self.beh_pi = _InACPolicy(sac.actor(beh))
        self.q = _InACTwinQ(nnx.merge(sac.critic_def, s.critic))
        self.q_target = _InACTwinQ(nnx.merge(sac.critic_def, s.target))
        self.value_net = _InACValue(
            sac.obs_dim, sac.cfg.hidden_dim, mean, std, rngs=nnx.Rngs(k_value)
        )


def inac_pretrain(sac: SAC, s: SACState, data: dict, size: int, key):
    """Offline InAC (:func:`inac.inac_update`) on SAC learners ``s`` (B seeds, L
    learners): ``sac.cfg.inac_updates`` updates at temperature ``inac_tau`` on
    rows [0, size) of each seed's ``data``, inac.py's dataset dict with a leading
    seed axis and actions in SAC's [-1, 1]. ``key``: one per seed.

    Returns the learners, normalizing obs with the stats of those rows, with
    InAC's actor and critics, alpha ``inac_tau`` and, with ``keep_inac_entropy``,
    the InAC policy's entropy on the data's states as the target entropy; and
    InAC's losses, (B, L), averaged over the last chunk of updates.
    """
    cfg = sac.cfg
    # Updates per jitted call: at most 10_000, and a divisor of inac_updates.
    chunk = math.gcd(cfg.inac_updates, 10_000)
    train = inac.make_offline_train(
        {
            "TAU": cfg.inac_tau,
            "GAMMA": cfg.gamma,
            "POLYAK": 1.0 - cfg.tau,
            "EPS": 1e-8,
            "EXP_THRESHOLD": 1e4,
            "BATCH_SIZE": cfg.batch_size,
            "OFFLINE_UPDATES": chunk,
        }
    )
    # Inside (-1, 1), where the tanh-Gaussian log-probabilities are finite.
    data = {**data, "action": jnp.clip(data["action"], -0.999, 0.999)}
    mean, std = jax.vmap(_masked_mean_std, in_axes=(0, None, None))(
        data["obs"], 0, size
    )
    s = jax.vmap(jax.vmap(sac.set_obs_stats, in_axes=(0, None, None)))(s, mean, std)

    def make(s, key):
        agent = _SACInAC(sac, s, key)
        return agent, inac.InACOptimizers(agent, cfg.lr)

    one = seed_slice(s, (0, 0))
    graphdef = nnx.graphdef(nnx.eval_shape(make, one, jax.random.key(0)))

    def init(s, key):
        return nnx.state(make(s, key))

    def run(state, data, key):
        agent, optimizers = nnx.merge(graphdef, state)
        losses = train(agent, optimizers, data, size, key)
        return nnx.state((agent, optimizers)), jax.tree.map(jnp.mean, losses)

    def moments(template, optimizer):
        # pi and q wrap SAC's own actor and critic, and both sides use
        # optax.adam(lr): the same leaves in the same order.
        leaves = jax.tree.leaves(optimizer.opt_state)
        assert len(leaves) == len(jax.tree.leaves(template))
        return jax.tree.unflatten(jax.tree.structure(template), leaves)

    def finish(s, state, obs, key):
        agent, optimizers = nnx.merge(graphdef, state)
        target_entropy = s.target_entropy
        if cfg.keep_inac_entropy:
            k_idx, k_pi = jax.random.split(key)
            idx = jax.random.randint(k_idx, (10_000,), 0, size)
            _, logp = agent.pi(obs[idx]).sample_and_log_prob(seed=k_pi)
            target_entropy = -logp.mean()
        return s._replace(
            actor=nnx.state(agent.pi.actor),
            critic=nnx.state(agent.q.critic),
            target=nnx.state(agent.q_target.critic),
            # Online SAC continues InAC's Adam moments: with fresh ones it moves
            # the policy at full step size (returns collapsed in offline_to_online).
            actor_opt=moments(s.actor_opt, optimizers.pi),
            critic_opt=moments(s.critic_opt, optimizers.q),
            log_alpha=jnp.full_like(s.log_alpha, jnp.log(cfg.inac_tau)),
            target_entropy=target_entropy,
        )

    def per_learner(f, *in_axes):  # vmapped over seeds, then learners
        return jax.jit(jax.vmap(jax.vmap(f, in_axes=in_axes)))

    L = s.log_alpha.shape[1]
    key, k_init = vsplit(key, 2)
    state = per_learner(init, 0, 0)(s, vsplit(k_init, L).T)
    run = per_learner(run, 0, None, 0)
    t0 = time.perf_counter()
    for done in range(chunk, cfg.inac_updates + 1, chunk):
        key, k_run = vsplit(key, 2)
        state, losses = run(state, data, vsplit(k_run, L).T)
        if done % 100_000 == 0 or done == cfg.inac_updates:
            q = float(losses["q_info"].mean())
            print(f"InAC {done} updates, {time.perf_counter() - t0:.0f}s, q {q:.1f}")
    finish = per_learner(finish, 0, 0, None, 0)
    return finish(s, state, data["obs"], vsplit(key, L).T), losses


class MBPOAgent:
    on_policy: ClassVar[bool] = False
    LEARNERS: ClassVar[int] = 2
    EXPLORE: ClassVar[int] = 0
    EVAL: ClassVar[int] = 1

    def __init__(
        self,
        *,
        model_name: str,
        model_config: Config,
        model_dims: tuple[int, int, int, int],  # in_features, obs, out_features, act
        predict_reward_terminated: bool,
        head: str,
        sac_config: SACConfig,
        env: Env,
        env_params: environment.EnvParams,
        model_env: ModelEnvironment,
        alpha: float,
        beta: float,
        loggers: list[ExperimentLogger],
        val_data=None,
        model_eval: ModelEvaluator | None = None,
        planning_diag: PlanningDiagnostics | None = None,
    ):
        space = env.action_space(seed_slice(env_params, 0))
        if not isinstance(space, spaces.Box):
            raise TypeError("--solver mbpo needs a continuous (Box) action space")
        self.model_name = model_name
        self.model_config = model_config
        self.model_dims = model_dims
        self.predict_reward_terminated = predict_reward_terminated
        self.head = head
        self.cfg = sac_config
        self.model_env = model_env
        self.alphas = jnp.array([alpha, 1.0])  # indexed by EXPLORE, EVAL
        self.betas = jnp.array([beta, 0.0])
        both = sac_config.soft_reset_scope == "both"
        self.reset_fracs = sac_config.soft_reset * jnp.array([1.0, float(both)])
        self.loggers = loggers
        self.val_data = val_data
        self.model_eval = model_eval
        self.planning_diag = planning_diag
        self.act_low = tuple(map(float, jnp.broadcast_to(space.low, space.shape)))
        self.act_high = tuple(map(float, jnp.broadcast_to(space.high, space.shape)))
        self.to_env = _env_affine(self.act_low, self.act_high)
        self.obs_dim, self.act_dim = model_dims[1], space.shape[0]
        self.sac = SAC(sac_config, self.obs_dim, self.act_dim)
        self.capacity = (
            sac_config.rollouts_per_step
            * sac_config.rollout_length
            * sac_config.model_retain_steps
        )
        self._train_model = make_batched_train_model(
            model_name, model_config["UPDATE_STEPS"], model_config["MINIBATCH_SIZE"]
        )
        self._val_metrics = validation.make_batched_validation_metrics()
        self._train_sac = {}  # jitted per number of real-env steps per update
        self._soft_reset = jax.jit(
            jax.vmap(jax.vmap(self.sac.soft_reset), in_axes=(0, None, 0))
        )

    def init(self, key: jax.Array) -> MBPOState:
        sac_key, model_key, rngs_key, val_key = vsplit(key, 4)
        models, model_train_state = make_batched_model(
            self.model_name,
            self.model_config,
            *self.model_dims,
            model_key,
            predict_reward_terminated=self.predict_reward_terminated,
            **({"head": self.head} if self.head != "deterministic" else {}),
        )
        if self.val_data is not None:
            log_validation(
                self.loggers, self._val_metrics, models, *self.val_data, 0, val_key
            )
        L = self.LEARNERS
        sac = jax.vmap(jax.vmap(self.sac.init))(vsplit(sac_key, L).T)
        B = sac.log_alpha.shape[0]
        cap, d, a = self.capacity, self.obs_dim, self.act_dim
        model_buffer = ModelBuffer(
            obs=jnp.zeros((B, L, cap, d)),
            action=jnp.zeros((B, L, cap, a)),
            reward=jnp.zeros((B, L, cap)),
            next_obs=jnp.zeros((B, L, cap, d)),
            done=jnp.zeros((B, L, cap)),
            ptr=jnp.zeros((B, L), jnp.int32),
            count=jnp.zeros((B, L), jnp.int32),
        )
        return MBPOState(
            models, model_train_state, make_batched_rngs(rngs_key), sac, model_buffer
        )

    def _policy(self, agent_state: MBPOState, learner: int) -> PolicyState:
        actor = jax.tree.map(lambda x: x[:, learner], agent_state.sac.actor)
        deterministic = learner == self.EVAL
        policy = SACPolicy(self.sac.actor(actor), deterministic)
        return (EnvActionPolicy(policy, self.act_low, self.act_high), None, None, None)

    def explore_policy(self, agent_state: MBPOState) -> PolicyState:
        return self._policy(agent_state, self.EXPLORE)

    def eval_policy(self, agent_state: MBPOState) -> PolicyState:
        return self._policy(agent_state, self.EVAL)

    def _make_train_sac(self, model_def, env_steps: int):
        cfg, sac, me = self.cfg, self.sac, self.model_env
        freq = min(cfg.rollout_freq, env_steps)
        n_chunks = env_steps // freq
        M = cfg.rollouts_per_step * freq
        n_real = round(cfg.batch_size * cfg.real_ratio)
        n_model = cfg.batch_size - n_real

        def per_learner(
            model,
            params,
            buffer,
            lo,
            size,
            n_offline,
            sac_state,
            mbuf,
            alpha,
            beta,
            key,
        ):
            def reward(r, u):
                return alpha * r + beta * u

            def rollout(actor, obs, key):
                """``rollout_length`` model steps from ``obs`` with ``actor``."""
                k_z, key = jax.random.split(key)
                state = ModelEnvState(
                    obs=obs,
                    terminated=jnp.bool_(False),
                    time=0,
                    z=model.sample_index(k_z, me.samples),
                    last_action=me._zero_action,
                )

                def step(carry, key):
                    state, alive = carry
                    k_a, k_s = jax.random.split(key)
                    a = sac.act(actor, state.obs, k_a)
                    # params weigh the task reward 1 and the bonus 0: r is the
                    # task reward, and the learner's weights apply below.
                    next_obs, next_state, r, term, info = me.step_env(
                        k_s, state, self.to_env.forward(a), params
                    )
                    # Past a termination, store absorbing no-ops.
                    r = jnp.where(alive, r, 0.0)
                    u = jnp.where(alive, info["uncertainty"], 0.0)
                    done = (term | ~alive).astype(jnp.float32)
                    tr = (state.obs, a, reward(r, u), next_obs, done)
                    return (next_state, alive & ~term), (tr, (r, u))

                keys = jax.random.split(key, cfg.rollout_length)
                return jax.lax.scan(step, (state, jnp.bool_(True)), keys)[1]

            def add_rollouts(actor, mbuf, key):
                k_start, k_roll = jax.random.split(key)
                start = jax.random.randint(k_start, (M,), lo, size)
                obs0 = buffer.obs[start]
                keys = jax.random.split(k_roll, M)
                one = lambda obs, key: rollout(actor, obs, key)
                C = cfg.rollout_chunk
                if C and C < M and M % C == 0:
                    # M / C sequential chunks of the same rollouts (same keys):
                    # peak memory of C rollouts.
                    split = lambda x: x.reshape((M // C, C) + x.shape[1:])
                    tr = jax.lax.map(
                        lambda a: jax.vmap(one)(*a), (split(obs0), split(keys))
                    )
                    tr = jax.tree.map(lambda x: x.reshape((M,) + x.shape[2:]), tr)
                else:
                    tr = jax.vmap(one)(obs0, keys)  # (M, k, ...)
                tr, (r, u) = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), tr)
                n = M * cfg.rollout_length
                pos = (mbuf.ptr + jnp.arange(n)) % self.capacity
                fields = [
                    getattr(mbuf, f).at[pos].set(v) for f, v in zip(mbuf._fields, tr)
                ]
                return ModelBuffer(
                    *fields,
                    ptr=(mbuf.ptr + n) % self.capacity,
                    count=jnp.minimum(mbuf.count + n, self.capacity),
                ), {
                    "train_reward": tr[2].mean(),
                    "model_reward": r.mean(),
                    "bonus": u.mean(),
                    "rollout_offline_frac": (start < n_offline).mean(),
                }

            def real_batch(key):
                k_idx, k_z = jax.random.split(key)
                idx = jax.random.randint(k_idx, (n_real,), lo, size)
                obs, action = buffer.obs[idx], buffer.action[idx]
                x = jax.vmap(model.single_input)(obs, action)
                z = model.sample_index(k_z, me.samples)
                u = model.batch_uncertainty(x, z, me.explore_bonus)
                return (
                    obs,
                    self.to_env.inverse(action),
                    reward(buffer.raw_reward[idx], u),
                    buffer.info["final_observation"][idx],
                    buffer.terminated[idx].astype(jnp.float32),
                ), (idx < n_offline).mean()

            def grad_step(mbuf, sac_state, key):
                k_m, k_r, k_u = jax.random.split(key, 3)
                idx = jax.random.randint(k_m, (n_model,), 0, mbuf.count)
                batch = tuple(getattr(mbuf, f)[idx] for f in mbuf._fields[:5])
                if not n_real:
                    return sac.update(sac_state, batch, k_u)
                real, offline_frac = real_batch(k_r)
                batch = jax.tree.map(lambda m, r: jnp.concatenate([m, r]), batch, real)
                sac_state, metrics = sac.update(sac_state, batch, k_u)
                return sac_state, {**metrics, "real_offline_frac": offline_frac}

            def chunk(carry, key):
                sac_state, mbuf = carry
                k_roll, k_grad = jax.random.split(key)
                mbuf, rollout_metrics = add_rollouts(sac_state.actor, mbuf, k_roll)
                sac_state, metrics = jax.lax.scan(
                    lambda s, k: grad_step(mbuf, s, k),
                    sac_state,
                    jax.random.split(k_grad, cfg.updates_per_step * freq),
                )
                metrics = jax.tree.map(jnp.mean, metrics)
                return (sac_state, mbuf), {**metrics, **rollout_metrics}

            (sac_state, mbuf), metrics = jax.lax.scan(
                chunk, (sac_state, mbuf), jax.random.split(key, n_chunks)
            )
            return sac_state, mbuf, jax.tree.map(jnp.mean, metrics)

        def per_seed(
            model_state, params, buffer, lo, size, n_offline, sac_state, mbuf, key
        ):
            model = nnx.merge(model_def, model_state)
            params = params.replace(model=model)
            keys = jax.random.split(key, self.LEARNERS)
            in_axes = (None, None, None, None, None, None, 0, 0, 0, 0, 0)
            return jax.vmap(per_learner, in_axes=in_axes)(
                model,
                params,
                buffer,
                lo,
                size,
                n_offline,
                sac_state,
                mbuf,
                self.alphas,
                self.betas,
                keys,
            )

        axes = me.default_params.seed_vmap_axes()
        in_axes = (0, axes, 0, None, None, None, 0, 0, 0)
        return jax.jit(jax.vmap(per_seed, in_axes=in_axes))

    def update(
        self, agent_state: MBPOState, experience: Experience, key: jax.Array
    ) -> MBPOState:
        val_keys, sac_keys = vsplit(key, 2)
        step = experience.step
        size = jnp.asarray(experience.size)
        buffer = experience.buffer
        ev = self.model_eval
        eval_due = ev is not None and ev.due(experience)
        if eval_due:
            ev.online(self.loggers, agent_state.models, experience, val_keys[0])

        t0 = time.perf_counter()
        history = self._train_model(
            agent_state.models,
            agent_state.model_train_state,
            buffer,
            size,
            agent_state.rngs,
        )
        jax.block_until_ready(history)
        log_time(self.loggers, "time/model_train_s", t0, step)
        for b, logger in enumerate(self.loggers):
            logger.log_loss_history(seed_slice(history, b), experience.rollout)
        if self.val_data is not None:
            log_validation(
                self.loggers,
                self._val_metrics,
                agent_state.models,
                *self.val_data,
                step,
                val_keys,
            )
        if eval_due:
            ev.heldout_sets(self.loggers, agent_state.models, val_keys[0], step)

        if experience.latest is None and self.cfg.jumpstart == "inac":
            return self._inac_jumpstart(agent_state, experience, sac_keys)
        n_offline = experience.size - experience.step
        lo = n_offline if self.cfg.jumpstart == "model" else 0  # first row SAC sees
        if experience.latest is None:  # jumpstart update, before any real-env step
            env_steps, sac_env_steps = 0, self.cfg.offline_env_steps
        else:
            latest = experience.latest.obs
            env_steps = sac_env_steps = latest.shape[1] * latest.shape[2]
        if lo == experience.size or not sac_env_steps:
            return agent_state  # SAC waits for online data

        mean, std = jax.vmap(_masked_mean_std, in_axes=(0, None, None))(
            buffer.obs, lo, size
        )
        set_stats = jax.vmap(self.sac.set_obs_stats, in_axes=(0, None, None))
        sac_state = jax.vmap(set_stats)(agent_state.sac, mean, std)

        every = self.cfg.soft_reset_every
        if self.cfg.soft_reset and step // every > (step - env_steps) // every:
            sac_keys, reset_keys = vsplit(sac_keys, 2)
            reset_keys = vsplit(reset_keys, self.LEARNERS).T
            sac_state = self._soft_reset(sac_state, self.reset_fracs, reset_keys)
            for logger in self.loggers:
                for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
                    frac = float(self.reset_fracs[c])
                    logger.log_scalar(f"sac_{name}/soft_reset", frac, step)
        if eval_due:  # this round's rollout starts and policies
            self._eval_rollouts(
                agent_state.models, buffer, lo, size, sac_state, val_keys[0], step
            )
        model_def, model_state = nnx.split(agent_state.models)
        if sac_env_steps not in self._train_sac:
            self._train_sac[sac_env_steps] = self._make_train_sac(
                model_def, sac_env_steps
            )
        train_sac = functools.partial(
            self._train_sac[sac_env_steps],
            model_state,
            self.model_env.default_params,
            buffer,
            jnp.asarray(lo),
            size,
            jnp.asarray(n_offline),
        )
        t0 = time.perf_counter()
        sac_state, model_buffer, metrics = train_sac(
            sac_state, agent_state.model_buffer, sac_keys
        )
        jax.block_until_ready(metrics)
        log_time(self.loggers, "time/sac_train_s", t0, step)
        if not n_offline:
            metrics = {k: v for k, v in metrics.items() if "offline" not in k}
        self._log_learners(metrics, step)
        new_state = agent_state._replace(sac=sac_state, model_buffer=model_buffer)
        if self.planning_diag is not None and experience.latest is not None:
            n_seeds = len(self.loggers)

            def policies(state):  # state: (SAC state, model buffer)
                learners = new_state._replace(sac=state[0])
                return {
                    "explore": self.explore_policy(learners),
                    "eval": self.eval_policy(learners),
                }

            def replan(state, key):
                return train_sac(*state, jax.random.split(key, n_seeds))[:2]

            self.planning_diag.log(
                step,
                sac_keys[0],
                self.model_env.default_params.replace(model=agent_state.models),
                (sac_state, model_buffer),
                policies,
                replan,
            )
        return new_state

    def _inac_jumpstart(
        self, agent_state: MBPOState, experience: Experience, key: jax.Array
    ) -> MBPOState:
        """Both learners start from offline InAC on the buffer's offline rows."""
        buffer = experience.buffer
        data = {
            "obs": buffer.obs,
            "action": self.to_env.inverse(buffer.action),
            "reward": buffer.raw_reward,
            "terminated": buffer.terminated,
            "next_obs": buffer.info["final_observation"],
        }
        t0 = time.perf_counter()
        sac_state, losses = inac_pretrain(
            self.sac, agent_state.sac, data, experience.size, key
        )
        jax.block_until_ready(sac_state)
        log_time(self.loggers, "time/inac_pretrain_s", t0, experience.step)
        metrics = {f"inac_{k}": v for k, v in losses.items()}
        metrics["target_entropy"] = sac_state.target_entropy
        self._log_learners(metrics, experience.step)
        return agent_state._replace(sac=sac_state)

    def _log_learners(self, metrics: dict, step: int) -> None:
        """Logs each (B, L) metric as sac_explore/<k> and sac_eval/<k>."""
        for b, logger in enumerate(self.loggers):
            for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
                for k, v in metrics.items():
                    logger.log_scalar(f"sac_{name}/{k}", float(v[b, c]), step)

    def _eval_rollouts(self, models, buffer, lo, size, sac_state, key, step):
        """Scores the model on rollout start states (uniform over SAC's buffer rows,
        as the rollouts draw them) with each learner's stochastic policy action."""
        k_idx, k_act = jax.random.split(key)
        idx = jax.random.randint(k_idx, (self.model_eval.cfg.rollouts,), lo, size)
        obs = buffer.obs[:, idx]  # (B, n, d)
        act_fn = jax.vmap(self.sac.act, in_axes=(0, 0, None))
        for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
            actor = jax.tree.map(lambda x, c=c: x[:, c], sac_state.actor)
            act = self.to_env.forward(act_fn(actor, obs, jax.random.fold_in(k_act, c)))
            self.model_eval.rollouts(
                self.loggers, models, obs, act, key, step, f"rollout_{name}"
            )

    def save(self, agent_state: MBPOState, seed_dir: str, b: int) -> None:
        checkpointer = ocp.StandardCheckpointer()
        base = os.path.join(os.path.abspath(seed_dir), "checkpoint")
        _, model_state = nnx.split(unstack_train_state(agent_state.models, b))
        checkpointer.save(os.path.join(base, "model"), model_state)
        for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
            actor = jax.tree.map(lambda x, c=c: x[b, c], agent_state.sac.actor)
            checkpointer.save(os.path.join(base, f"sac_{name}", "actor"), actor)
        checkpointer.wait_until_finished()
