"""MBPO-style agent (Janner et al. 2019): SAC on short branched model rollouts.

Each update fits the world model, then for every real-env step since the last
update (``SACConfig.offline_env_steps`` for the jumpstart update, which has no
real steps) it:
  * every ``rollout_freq`` steps, branches ``rollouts_per_step * rollout_freq``
    k-step model rollouts from uniformly sampled real-buffer states with the
    current policy and adds them to a FIFO model buffer, and
  * takes ``updates_per_step`` SAC gradient steps on batches that are
    ``real_ratio`` real data and the rest model data.

As in :class:`agents.model_based.ModelBasedAgent`, two configs train per seed:
explore (alpha, beta from the args) acts in the real env and eval (alpha=1,
beta=eval_beta) is evaluated; the reward is ``alpha * r + beta * u(s, a)``.
Unlike PPO there, the SAC learners persist across updates.
"""

import os
import time
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx

from agents.base import Config, Env, Experience, PolicyState
from batching import seed_slice, vsplit
from config import ModelEvalConfig, SACConfig
from logger import ExperimentLogger, log_time, log_validation
from model_env import ModelEnvironment, ModelEnvState, data_obs_bounds
from models import make_batched_model, make_batched_rngs, make_batched_train_model
from models.base import WorldModel
from ppo import unstack_train_state
from sac import SAC, SACPolicy, SACState
import validation



def _flipped(o):
    """Cheetah upside down: cos(root pitch) < 0 (18-D sin/cos obs keeps cos last)."""
    return o[..., -1] < 0 if o.shape[-1] == 18 else jnp.cos(o[..., 1]) < 0

class ModelBuffer(NamedTuple):
    """FIFO buffer of model transitions for one (seed, config)."""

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
    sac: SACState  # (B, C) leading
    model_buffer: ModelBuffer  # (B, C) leading


def _masked_mean_std(x, lo, count):
    i = jnp.arange(x.shape[0])
    mask = ((i >= lo) & (i < count))[:, None]
    n = jnp.maximum(count - lo, 1)
    mean = jnp.where(mask, x, 0.0).sum(0) / n
    var = jnp.where(mask, (x - mean) ** 2, 0.0).sum(0) / n
    return mean, jnp.sqrt(var) + 1e-6


class MBPOAgent:
    on_policy: ClassVar[bool] = False
    EXPLORE: ClassVar[int] = 0
    EVAL: ClassVar[int] = 1

    def __init__(
        self,
        *,
        model_name: str,
        model_config: Config,
        model_dims: tuple[int, int, int, int],
        predict_reward_terminated: bool,
        head: str,
        sac_config: SACConfig,
        env: Env,
        env_params,
        model_env: ModelEnvironment,
        alpha: float,
        beta: float,
        eval_beta: float,
        loggers: list[ExperimentLogger],
        clip_obs_to_data: bool = False,
        val_data=None,
        n_offline: int = 0,
        env_name: str = "",
        model_eval_cfg=None,
        num_rollouts: int | None = None,
    ):
        if predict_reward_terminated:
            raise ValueError("--solver mbpo uses the oracle reward/termination")
        self.model_name = model_name
        self.model_config = model_config
        self.model_dims = model_dims
        self.head = head
        self.cfg = sac_config
        self.env = env
        self.env_params = env_params
        self.model_env = model_env
        model_env.bonus_dims = tuple(sac_config.bonus_dims)
        model_env.bonus_active = beta != 0 or eval_beta != 0
        self.alphas = jnp.array([alpha, 1.0])
        self.betas = jnp.array([beta, eval_beta])
        self.loggers = loggers
        self.clip_obs_to_data = clip_obs_to_data
        self.val_data = val_data
        self.env_name = env_name
        self.model_eval_cfg = model_eval_cfg or ModelEvalConfig()
        self._model_eval = None  # model_eval.ModelEvaluator, built on first use
        self.diag = None  # planning_diag.PlanningDiagnostics, set by main.py
        self._model_eval_last = -(10**9)
        # First buffer row SAC may sample: with a model-only jumpstart the
        # offline prefix [0, n_offline) feeds the world model only.
        self.sac_lo = n_offline if sac_config.jumpstart == "model" else 0
        obs_dim = model_dims[1]
        single = seed_slice(env_params, 0)
        act_dim = env.action_space(single).shape[0]
        self.obs_dim, self.act_dim = obs_dim, act_dim
        space = env.action_space(single)
        # SAC acts in the env's units: its tanh output alone only spans [-1, 1],
        # half of Pendulum's torque range.
        self.sac = SAC(sac_config, obs_dim, act_dim, space.low, space.high)
        k_max = (sac_config.rollout_schedule[3] if sac_config.rollout_schedule
                 else sac_config.rollout_length)
        self.capacity = (
            sac_config.rollouts_per_step * k_max * sac_config.model_retain_steps
        )
        self._train_model = make_batched_train_model(
            model_name, model_config["UPDATE_STEPS"], model_config["MINIBATCH_SIZE"],
            **({"config": model_config} if model_name == "pe" else {}),
        )
        self._val_metrics = validation.make_batched_validation_metrics()
        self._train_sac = {}  # jitted per (number of chunks, train_actor)
        self._online_updates = 0
        self._env_steps = 0  # online real-env steps seen by update()
        self._soft_reset_k = 0
        self.num_rollouts = num_rollouts  # real rollouts in the run (None: unknown)

    # --- state -----------------------------------------------------------

    def init(self, key: jax.Array) -> MBPOState:
        sac_key, model_key, rngs_key, val_key = vsplit(key, 4)
        models, model_train_state = make_batched_model(
            self.model_name,
            self.model_config,
            *self.model_dims,
            model_key,
            predict_reward_terminated=False,
            **({"head": self.head} if self.head != "deterministic" else {}),
        )
        if self.cfg.model_reinit:  # restored before every retrain
            self._model_init = jax.tree.map(
                jnp.copy, (nnx.state(models), nnx.state(model_train_state[0]))
            )
        if self.val_data is not None:
            log_validation(
                self.loggers, self._val_metrics, models, *self.val_data, 0, val_key
            )
        C = 2
        sac = jax.vmap(jax.vmap(self.sac.init))(vsplit(sac_key, C).T)
        B = sac.log_alpha.shape[0]
        cap, d, a = self.capacity, self.obs_dim, self.act_dim
        z = jnp.zeros
        mbuf = ModelBuffer(
            obs=z((B, C, cap, d)),
            action=z((B, C, cap, a)),
            reward=z((B, C, cap)),
            next_obs=z((B, C, cap, d)),
            done=z((B, C, cap)),
            ptr=z((B, C), jnp.int32),
            count=z((B, C), jnp.int32),
        )
        return MBPOState(
            models, model_train_state, make_batched_rngs(rngs_key), sac, mbuf
        )

    def _policy(self, agent_state: MBPOState, c: int) -> PolicyState:
        actor = jax.tree.map(lambda x: x[:, c], agent_state.sac.actor)
        deterministic = c == self.EVAL and self.cfg.deterministic_eval
        return (SACPolicy(self.sac.actor(actor), deterministic), None, None, None)

    def explore_policy(self, agent_state: MBPOState) -> PolicyState:
        """The data-collection policy. With explore_every > 1 the eval learner,
        sampling its actions, collects all but one episode in explore_every."""
        cfg = self.cfg
        episode = self._online_updates // cfg.explore_block
        if self._env_steps < cfg.random_steps:  # official MBPO initial exploration
            actor = jax.tree.map(lambda x: x[:, self.EXPLORE], agent_state.sac.actor)
            return (SACPolicy(self.sac.actor(actor), False, uniform=True), None, None, None)
        if cfg.explore_every > 1 and episode % cfg.explore_every:
            actor = jax.tree.map(lambda x: x[:, self.EVAL], agent_state.sac.actor)
            return (SACPolicy(self.sac.actor(actor), False), None, None, None)
        return self._policy(agent_state, self.EXPLORE)

    def _explore_is_idle(self) -> bool:
        """Whether no remaining rollout of the run can use the explore learner.

        Rollouts still to come see ``_online_updates`` values from the current one up to
        ``num_rollouts - 1``; :meth:`explore_policy` picks the explore learner in every
        ``explore_every``-th episode of them."""
        cfg = self.cfg
        if not cfg.freeze_idle_explore or self.num_rollouts is None:
            return False
        first = self._online_updates // cfg.explore_block
        last = max(self.num_rollouts - 1, 0) // cfg.explore_block
        next_explore = -(-first // cfg.explore_every) * cfg.explore_every
        return next_explore > last

    def eval_policy(self, agent_state: MBPOState) -> PolicyState:
        return self._policy(agent_state, self.EVAL)

    # --- training ----------------------------------------------------------

    def rollout_length(self) -> int:
        """k now: fixed, or MBPO's schedule by epoch (1000 steps after random_steps)."""
        cfg = self.cfg
        if not cfg.rollout_schedule:
            return cfg.rollout_length
        e0, e1, k0, k1 = cfg.rollout_schedule
        epoch = max(0, self._env_steps - cfg.random_steps) // 1000
        if epoch <= e0:
            return int(k0)
        return int(min((epoch - e0) / (e1 - e0), 1) * (k1 - k0) + k0)

    def _run_sac(self, fn_key, model_state, params, buffer, lo, size, sac_state, mbuf, *per_seed):
        """Train the learners ``fn_key`` names (all, or the eval learner alone)."""
        if fn_key not in self._train_sac:  # recompiles when the scheduled k changes
            self._train_sac[fn_key] = self._make_train_sac(*fn_key)
        train = self._train_sac[fn_key]
        learners = fn_key[-1]
        if len(learners) == 2:
            return train(model_state, params, buffer, lo, size, sac_state, mbuf, *per_seed)
        only = slice(learners[0], learners[0] + 1)
        if mbuf.ptr.shape[1] == 2:  # the idle learner's buffer is dropped for good
            mbuf = jax.tree.map(lambda x: x[:, only], mbuf)
        trained, mbuf, metrics = train(
            model_state, params, buffer, lo, size,
            jax.tree.map(lambda x: x[:, only], sac_state), mbuf, *per_seed,
        )
        sac_state = jax.tree.map(lambda x, new: x.at[:, only].set(new), sac_state, trained)
        return sac_state, mbuf, metrics

    def _make_train_sac(
        self, n_chunks: int, train_actor: bool = True, k: int | None = None,
        learners: tuple[int, ...] = (0, 1),
    ):
        cfg, sac, me = self.cfg, self.sac, self.model_env
        k = cfg.rollout_length if k is None else k
        M = cfg.rollouts_per_step * cfg.rollout_freq
        steps_per_chunk = cfg.updates_per_step * cfg.rollout_freq
        n_real = int(round(cfg.batch_size * cfg.real_ratio))
        n_model = cfg.batch_size - n_real
        bonus = me.explore_bonus

        def per_config(
            model, params, buffer, lo, size, sac_state, mbuf, alpha, beta, key,
            anchor_actor, anchor_w, te, anchor_critic,
        ):
            params = params.replace(model=model, alpha=alpha, beta=beta)
            if cfg.eig_value_gate:
                actor_e = sac.actor(anchor_actor)
                critic_e = nnx.merge(sac.critic_def, anchor_critic)

                def q_eval(o):
                    return jnp.minimum(*critic_e(o, actor_e.mean_action(o)))

                qs = q_eval(buffer.obs[jax.random.randint(jax.random.fold_in(key, 7), (10_000,), lo, size)])
                q_lo, q_hi = jnp.percentile(qs, jnp.array([cfg.gate_lo_pct, 95.0]))

                def gate(o):  # o: (N, obs_dim)
                    return jnp.clip((q_eval(o) - q_lo) / jnp.maximum(q_hi - q_lo, 1e-6), 0.0, 1.0)

            def model_rollouts(sac_state, mbuf, key):
                k_start, k_roll = jax.random.split(key)
                idx = jax.random.randint(k_start, (M,), lo, size)
                obs0 = buffer.obs[idx]
                # true_sim: branch from the real env's exact state at that row
                sim0 = (
                    jax.tree.map(lambda x: x[idx], buffer.info["sim"])
                    if me.true_sim
                    else jnp.zeros(M)
                )

                def one(obs, sim, key):
                    k_z, key = jax.random.split(key)
                    state = ModelEnvState(
                        obs=obs,
                        terminated=jnp.bool_(False),
                        time=0,
                        z=model.sample_index(k_z, me.samples),
                        last_action=me._zero_action,
                        sim=sim if me.true_sim else None,
                    )

                    def step(carry, key):
                        state, alive = carry
                        k_a, k_s = jax.random.split(key)
                        a = sac.act(sac_state.actor, state.obs, k_a)
                        p_s = (
                            params.replace(beta=params.beta * gate(state.obs[None])[0])
                            if cfg.eig_value_gate
                            else params
                        )
                        next_obs, nstate, r, term, _ = me.step_env(
                            k_s, state, a, p_s
                        )
                        # Past a termination, store absorbing no-ops.
                        r = jnp.where(alive, r, 0.0)
                        done = (term | ~alive).astype(jnp.float32)
                        tr = (state.obs, a, r, next_obs, done)
                        return (nstate, alive & ~term), tr

                    keys = jax.random.split(key, k)
                    return jax.lax.scan(step, (state, jnp.bool_(True)), keys)[1]

                keys = jax.random.split(k_roll, M)
                C = cfg.rollout_chunk
                if C and C < M and M % C == 0:
                    # Same per-rollout keys, M/C sequential chunks: the same
                    # rollouts up to float rounding (matmul shapes change; ~0.1%
                    # in Q), peak memory of C rollouts (EIG over the index
                    # samples is the largest activation).
                    split = lambda x: jax.tree.map(lambda y: y.reshape((M // C, C) + y.shape[1:]), x)
                    tr = jax.lax.map(
                        lambda a: jax.vmap(one)(*a), (split(obs0), split(sim0), split(keys))
                    )
                    tr = jax.tree.map(lambda x: x.reshape((M,) + x.shape[2:]), tr)
                else:
                    tr = jax.vmap(one)(obs0, sim0, keys)  # (M, k, ...)
                tr = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), tr)
                n = M * k
                pos = (mbuf.ptr + jnp.arange(n)) % self.capacity
                fields = [
                    getattr(mbuf, f).at[pos].set(v)
                    for f, v in zip(
                        ("obs", "action", "reward", "next_obs", "done"), tr
                    )
                ]
                return ModelBuffer(
                    *fields,
                    ptr=(mbuf.ptr + n) % self.capacity,
                    count=jnp.minimum(mbuf.count + n, self.capacity),
                ), tr[2].mean()

            def real_batch(key):
                idx = jax.random.randint(key, (n_real,), lo, size)
                obs, act = buffer.obs[idx], buffer.action[idx]
                r = alpha * buffer.raw_reward[idx]
                if me.bonus_active:
                    z = model.sample_index(jax.random.fold_in(key, 1), me.samples)
                    x = jax.vmap(model.single_input)(obs, act)
                    bw = beta * gate(obs) if cfg.eig_value_gate else beta
                    r = r + bw * (
                        model.batch_uncertainty(x, z, bonus, reduce_output=False)[
                            :, jnp.array(cfg.bonus_dims)
                        ].sum(-1)
                        if cfg.bonus_dims
                        else model.batch_uncertainty(x, z, bonus)
                    )
                return (
                    obs,
                    act,
                    r,
                    buffer.info["final_observation"][idx],
                    buffer.terminated[idx].astype(jnp.float32),
                )

            def grad_step(mbuf, sac_state, key):
                k_m, k_r, k_u = jax.random.split(key, 3)
                if cfg.rollout_schedule:  # official pool holds M * k * retain: newest only
                    n_eff = jnp.minimum(
                        mbuf.count, cfg.rollouts_per_step * k * cfg.model_retain_steps
                    )
                    back = jax.random.randint(k_m, (n_model,), 0, n_eff)
                    idx = (mbuf.ptr - 1 - back) % self.capacity
                else:
                    idx = jax.random.randint(k_m, (n_model,), 0, mbuf.count)
                mb = (
                    mbuf.obs[idx],
                    mbuf.action[idx],
                    mbuf.reward[idx],
                    mbuf.next_obs[idx],
                    mbuf.done[idx],
                )
                if n_real:
                    rb = real_batch(k_r)
                    mb = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), mb, rb)
                bc = None
                if cfg.explore_anchor:  # explore actor -> eval learner's mean action
                    a_anc = sac.actor(anchor_actor).mean_action(mb[0])
                    bc = (mb[0], jax.lax.stop_gradient(a_anc), anchor_w)
                if cfg.bc_alpha:  # behaviour-cloning anchor on real (dataset) actions
                    k_u, k_bc = jax.random.split(k_u)
                    idx = jax.random.randint(k_bc, (cfg.batch_size,), lo, size)
                    bc = (buffer.obs[idx], buffer.action[idx])
                return sac.update(sac_state, mb, k_u, train_actor, bc, te)

            def chunk(carry, key):
                sac_state, mbuf = carry
                k_roll, k_grad = jax.random.split(key)
                mbuf, model_r = model_rollouts(sac_state, mbuf, k_roll)
                sac_state, metrics = jax.lax.scan(
                    lambda s, k: grad_step(mbuf, s, k),
                    sac_state,
                    jax.random.split(k_grad, steps_per_chunk),
                )
                metrics = jax.tree.map(lambda x: x.mean(), metrics)
                return (sac_state, mbuf), {**metrics, "model_reward": model_r}

            (sac_state, mbuf), metrics = jax.lax.scan(
                chunk, (sac_state, mbuf), jax.random.split(key, n_chunks)
            )
            return sac_state, mbuf, jax.tree.map(lambda x: x[-1], metrics)

        def per_seed(model_state, params, buffer, lo, size, sac_state, mbuf, key, alpha_div, beta_mul):
            model = nnx.merge(self._model_def, model_state)
            ids, ev = jnp.array(learners), learners.index(self.EVAL)
            anchor_actor = jax.tree.map(lambda x: x[ev], sac_state.actor)
            anchor_w = jnp.zeros(2).at[self.EXPLORE].set(cfg.explore_anchor)
            te = jnp.full(2, sac.target_entropy)
            if cfg.explore_target_entropy is not None:
                te = te.at[self.EXPLORE].set(cfg.explore_target_entropy)
            anchor_critic = jax.tree.map(lambda x: x[ev], sac_state.critic)
            per_learner = (
                sac_state, mbuf, (self.alphas / alpha_div)[ids], (self.betas * beta_mul)[ids],
                jax.random.split(key, 2)[ids], anchor_w[ids], te[ids],
            )

            def one(sac_state, mbuf, alpha, beta, key, anchor_w, te):
                return per_config(
                    model, params, buffer, lo, size, sac_state, mbuf, alpha, beta, key,
                    anchor_actor, anchor_w, te, anchor_critic,
                )

            if len(learners) > 1:
                return jax.vmap(one)(*per_learner)
            # A size-1 learner axis costs ~15%: XLA transposes around every matmul.
            out = one(*jax.tree.map(lambda x: x[0], per_learner))
            return jax.tree.map(lambda x: x[None], out)

        axes = self.model_env.default_params.seed_vmap_axes()
        return jax.jit(jax.vmap(per_seed, in_axes=(0, axes, 0, None, None, 0, 0, 0, 0, 0)))

    def update(
        self, agent_state: MBPOState, experience: Experience, key: jax.Array
    ) -> MBPOState:
        cfg = self.cfg
        step = experience.step
        val_keys, sac_key = vsplit(key, 2)
        size = jnp.asarray(experience.size)

        if cfg.log_pose and experience.latest is not None:
            self._log_calibration(agent_state.models, experience.buffer, int(size), val_keys[0], step)
        eval_due = self.model_eval_cfg.enabled and step - self._model_eval_last >= self.model_eval_cfg.every
        t_eval = 0.0
        if eval_due:
            t0 = time.perf_counter()
            self._model_eval_last = step
            ev = self._get_model_eval(agent_state.models)
            if experience.latest is not None:  # newest real data, before training on it
                n = experience.latest.obs.shape[1] * experience.latest.obs.shape[2]
                sl = slice(int(size) - n, int(size))
                b = experience.buffer
                ev.online(
                    self.loggers, nnx.split(agent_state.models)[1], b.obs[:, sl],
                    b.action[:, sl], b.info["final_observation"][:, sl], val_keys[0], step,
                )
            t_eval += time.perf_counter() - t0
        n_new = 0 if experience.latest is None else experience.latest.obs.shape[1] * experience.latest.obs.shape[2]
        f = cfg.model_train_freq
        # first online update, then every f env steps (and always offline)
        train_due = not f or experience.latest is None or self._env_steps == 0 or (
            (self._env_steps + n_new) // f > self._env_steps // f
        )
        if (cfg.model_after_random and experience.latest is not None
                and self._env_steps + n_new < cfg.random_steps):
            train_due = False
        if train_due:
            t0 = time.perf_counter()
            if cfg.model_reinit:
                m0, o0 = jax.tree.map(jnp.copy, self._model_init)
                nnx.update(agent_state.models, m0)
                nnx.update(agent_state.model_train_state[0], o0)
            history = self._train_model(
                agent_state.models,
                agent_state.model_train_state,
                experience.buffer,
                size,
                agent_state.rngs,
            )
            jax.block_until_ready(history)
            log_time(self.loggers, "time/model_train_s", t0, step)
            history = jax.device_get(history)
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

        if cfg.log_pose and experience.latest is not None:
            o = experience.latest.obs  # (B, T, N, 17): obs[1] root angle, obs[8] x-velocity
            ax = tuple(range(1, o.ndim - 1))
            pose = {
                "pose/flipped_frac": _flipped(o).mean(ax),
                "pose/abs_angle": jnp.abs(o[..., 1]).mean(ax),
                "pose/x_vel": o[..., 8].mean(ax),
                "pose/x_vel_max": o[..., 8].max(ax),
            }
            for b, logger in enumerate(self.loggers):
                for k, v in pose.items():
                    logger.log_scalar(k, float(v[b]), step)
        if eval_due:
            t0 = time.perf_counter()
            self._model_eval.heldout_sets(
                self.loggers, nnx.split(agent_state.models)[1], val_keys[0], step
            )
            t_eval += time.perf_counter() - t0
            if experience.latest is None and self.sac_lo:
                for logger in self.loggers:
                    logger.log_scalar("time/model_eval_s", t_eval, step)
        if experience.latest is None and self.sac_lo:
            return agent_state  # model-only jumpstart: SAC waits for online data
        if experience.latest is not None:
            obs_l = experience.latest.obs
            self._env_steps += obs_l.shape[1] * obs_l.shape[2]
            if self._env_steps < cfg.random_steps:
                return agent_state  # official MBPO: no SAC before the random phase ends
        buffer = experience.buffer
        lo = jnp.asarray(self.sac_lo)
        mean, std = jax.vmap(_masked_mean_std, in_axes=(0, None, None))(
            buffer.obs, lo, size
        )
        if not cfg.normalize_obs:
            mean, std = jnp.zeros_like(mean), jnp.ones_like(std)
        sac_state = agent_state.sac
        if cfg.explore_reset and experience.latest is not None:
            # Fresh explore learner each online round: EIG is non-stationary,
            # so its critic is never carried over (the eval learner is).
            sac_key, k_reset = vsplit(sac_key, 2)
            fresh = jax.vmap(self.sac.init)(k_reset)  # (B,) one per seed
            sac_state = jax.tree.map(
                lambda old, new: old.at[:, self.EXPLORE].set(new), sac_state, fresh
            )
        if cfg.soft_reset and experience.latest is not None:
            k = step // cfg.soft_reset_every
            if k > self._soft_reset_k:
                self._soft_reset_k = k
                sac_key, k_sr = vsplit(sac_key, 2)
                fresh = jax.vmap(jax.vmap(self.sac.init))(vsplit(k_sr, 2).T)
                lam = jnp.zeros(2).at[self.EXPLORE].set(cfg.soft_reset)
                if cfg.soft_reset_scope == "both":
                    lam = lam.at[self.EVAL].set(cfg.soft_reset)

                def mix(old, new):
                    if not jnp.issubdtype(old.dtype, jnp.floating):
                        return old
                    l = lam.reshape((1, 2) + (1,) * (old.ndim - 2))
                    return (1 - l) * old + l * new

                sac_state = sac_state._replace(
                    actor=jax.tree.map(mix, sac_state.actor, fresh.actor),
                    critic=jax.tree.map(mix, sac_state.critic, fresh.critic),
                    target=jax.tree.map(mix, sac_state.target, fresh.target),
                )
                for logger in self.loggers:
                    logger.log_scalar("sac/soft_reset", float(cfg.soft_reset), step)
        sac_state = jax.vmap(
            jax.vmap(self.sac.set_obs_stats, in_axes=(0, None, None))
        )(sac_state, mean, std)

        if experience.latest is None and cfg.jumpstart == "inac":
            sac_state = self._inac_pretrain(sac_state, buffer, size, mean, std, sac_key, step)
            return agent_state._replace(sac=sac_state)

        params = self.model_env.default_params.replace(
            env_params=self.env_params, model=None
        )
        if self.clip_obs_to_data:
            # Rows SAC samples only: with a model-only jumpstart, rollouts must
            # not leave the online data the critic is normalised on.
            bounds = jax.vmap(data_obs_bounds, in_axes=(0, None, None))
            low, high = bounds(buffer.obs, size, lo)
            nlow, nhigh = bounds(buffer.info["final_observation"], size, lo)
            params = params.replace(
                obs_low=jnp.minimum(low, nlow), obs_high=jnp.maximum(high, nhigh)
            )
        env_steps = (
            cfg.offline_env_steps
            if experience.latest is None
            else experience.latest.obs.shape[1] * experience.latest.obs.shape[2]
        )
        n_chunks = max(1, env_steps // cfg.rollout_freq)
        self._model_def, model_state = nnx.split(agent_state.models)
        if cfg.log_pose and experience.latest is not None:
            self._log_pose_eig(model_state, experience.latest, sac_key[0], step)
        # Critic warm-up: the first cfg.critic_warmup online updates train the
        # critics only, so they fit the policy's own (model-imagined) actions
        # before the actor follows their action gradient.
        online = experience.latest is not None
        train_actor = not (online and self._online_updates < cfg.critic_warmup)
        self._online_updates += int(online)
        k = self.rollout_length()
        if cfg.rollout_schedule and online:
            for logger in self.loggers:
                logger.log_scalar("sac/rollout_length", k, self._env_steps)
        learners = (self.EVAL,) if online and self._explore_is_idle() else (self.EXPLORE, self.EVAL)
        fn_key = (n_chunks, train_actor, k, learners)
        n_seeds = jax.tree.leaves(sac_state)[0].shape[0]
        alpha_div = jnp.ones((n_seeds, 2))
        beta_mul = jnp.ones((n_seeds, 2))
        if cfg.beta_reward_scale and online:
            r_bar = jnp.maximum(
                experience.latest.raw_reward.reshape(n_seeds, -1).mean(-1), 0.0
            )
            beta_mul = beta_mul.at[:, self.EXPLORE].set(r_bar)
            for b, logger in enumerate(self.loggers):
                logger.log_scalar("sac_explore/beta_mul", float(r_bar[b]), step)
        if cfg.beta_decay_steps:
            m = max(0.0, 1.0 - step / cfg.beta_decay_steps)
            beta_mul = beta_mul.at[:, self.EXPLORE].set(m)
            for logger in self.loggers:
                logger.log_scalar("sac_explore/beta_mul", m, step)
        if cfg.explore_value_norm:
            sac_key, k_scale = vsplit(sac_key, 2)  # per-seed keys
            scale = self._value_scale(sac_state, buffer, lo, size, k_scale)
            alpha_div = alpha_div.at[:, self.EXPLORE].set(scale)
            for b, logger in enumerate(self.loggers):
                logger.log_scalar("sac_explore/value_scale", float(scale[b]), step)
        if eval_due:  # the rollout starts and policies this round's model data uses
            t0 = time.perf_counter()
            self._eval_rollouts(model_state, buffer, lo, size, sac_state, sac_key[0], step)
            t_eval += time.perf_counter() - t0
            for logger in self.loggers:
                logger.log_scalar("time/model_eval_s", t_eval, step)
        t0 = time.perf_counter()
        sac_state, mbuf, metrics = self._run_sac(
            fn_key, model_state, params, buffer, lo, size, sac_state, agent_state.model_buffer,
            sac_key, alpha_div, beta_mul,
        )
        jax.block_until_ready(metrics)
        if train_due:  # per-step updates (model_train_freq): log at model retrains only
            log_time(self.loggers, "time/sac_train_s", t0, step)
            metrics = jax.device_get(metrics)
            for b, logger in enumerate(self.loggers):
                for i, c in enumerate(learners):
                    name = "eval" if c == self.EVAL else "explore"
                    for k, v in metrics.items():
                        logger.log_scalar(f"sac_{name}/{k}", float(v[b, i]), step)
        if cfg.log_pose and online:
            self._log_flip_value(sac_state, experience.latest, sac_key[0], step)
        new_state = agent_state._replace(sac=sac_state, model_buffer=mbuf)
        diag = self.diag
        if diag is not None and online:
            t0 = time.perf_counter()
            mparams = params.replace(model=agent_state.models)
            if diag.due(step):
                diag.log_round(
                    step,
                    {
                        "eval": self.eval_policy(new_state),
                        "explore": self._policy(new_state, self.EXPLORE),
                    },
                    mparams,
                    sac_key[0],
                )
            if diag.probe_due(step):

                def replan(state, k):
                    keys = jax.random.split(k, n_seeds)
                    s, mb, _ = self._run_sac(
                        fn_key, model_state, params, buffer, lo, size, *state, keys,
                        alpha_div, beta_mul,
                    )
                    return s, mb

                diag.probe(
                    step,
                    (sac_state, mbuf),
                    replan,
                    lambda state: self.eval_policy(new_state._replace(sac=state[0])),
                    mparams,
                    jax.random.fold_in(sac_key[0], 1),
                )
            log_time(self.loggers, "time/planning_diag_s", t0, step)
        return new_state

    def _get_model_eval(self, models):
        if self._model_eval is None:
            from model_eval import ModelEvaluator

            cfg = self.model_eval_cfg
            self._model_eval = ModelEvaluator(
                self.env,
                self.env_name,
                nnx.split(models)[0],
                len(self.loggers),
                n_heldout=cfg.heldout,
                n_samples=cfg.samples,
                sigma=cfg.sigma,
            )
        return self._model_eval

    def _eval_rollouts(self, model_state, buffer, lo, size, sac_state, key, step):
        """Model-rollout start states (uniform over the SAC rows of the buffer, as
        the rollouts draw them) with each learner's stochastic policy action; the
        model's prediction is scored against the true engine step."""
        n = self.model_eval_cfg.rollouts
        k_idx, k_act = jax.random.split(key)
        idx = jax.random.randint(k_idx, (n,), lo, size)
        obs = buffer.obs[:, idx]  # (B, n, d)
        for name, c in (("rollout_explore", self.EXPLORE), ("rollout_eval", self.EVAL)):
            actor = jax.tree.map(lambda x, c=c: x[:, c], sac_state.actor)
            act = jax.vmap(self.sac.act, in_axes=(0, 0, None))(actor, obs, jax.random.fold_in(k_act, c))
            self._model_eval.rollouts(self.loggers, model_state, obs, act, key, step, name)

    def _log_calibration(self, models, buffer, size, key, step, n=250):
        """Diagnostic: is EIG predictive of model error on fresh data? On the n
        newest real transitions, before the model trains on them: Spearman
        rank correlation of per-transition EIG with the posterior-mean squared
        error (all dims, and x-velocity dim 8 alone), and the error of the top
        EIG quintile relative to the mean error."""
        model_def, model_state = nnx.split(models)
        if not hasattr(self, "_calib_fn"):
            me = self.model_env

            def rank(v):
                return jnp.argsort(jnp.argsort(v)).astype(jnp.float32)

            def spearman(a, b):
                a, b = rank(a), rank(b)
                a, b = a - a.mean(), b - b.mean()
                return (a * b).sum() / jnp.sqrt((a * a).sum() * (b * b).sum())

            def per_seed(model_state, obs, act, nxt, key):
                model = nnx.merge(model_def, model_state)
                z = model.sample_index(key, me.samples)
                x = jax.vmap(model.single_input)(obs, act)
                u = model.batch_uncertainty(x, z, "eig", reduce_output=False)  # (n, 17)
                y = jax.vmap(lambda xi: model.predict_samples(xi, z))(x)  # (n, S, out)
                mu = y[..., : model.obs_dim].mean(1)
                tgt = model.normalize_delta_obs(nxt - obs)
                e = (mu - tgt) ** 2
                ut, et = u.sum(-1), e.sum(-1)
                top = ut >= jnp.quantile(ut, 0.8)
                var = y[..., : model.obs_dim].var(1).sum(-1)  # raw epistemic variance
                fl = _flipped(obs)
                pm = lambda v, w: jnp.where(w.sum() > 0, (v * w).sum() / jnp.maximum(w.sum(), 1), jnp.nan)
                split = (pm(et, fl), pm(et, ~fl), pm(ut, fl), pm(ut, ~fl))
                return split + (
                    spearman(ut, et),
                    spearman(var, et),
                    spearman(u[:, 8], e[:, 8]),
                    (et * top).sum() / top.sum() / et.mean(),
                    et.mean(),
                )

            self._calib_fn = jax.jit(jax.vmap(per_seed, in_axes=(0, 0, 0, 0, None)))
        sl = slice(size - n, size)
        ef, eu, uf, uu, r_all, r_var, r_vel, top, err = self._calib_fn(
            model_state,
            buffer.obs[:, sl],
            buffer.action[:, sl],
            buffer.info["final_observation"][:, sl],
            key,
        )
        for b, logger in enumerate(self.loggers):
            logger.log_scalar("calib/spearman_eig_err", float(r_all[b]), step)
            logger.log_scalar("calib/spearman_eig_err_vel", float(r_vel[b]), step)
            logger.log_scalar("calib/spearman_var_err", float(r_var[b]), step)
            logger.log_scalar("calib/top20_err_ratio", float(top[b]), step)
            logger.log_scalar("calib/fresh_err", float(err[b]), step)
            logger.log_scalar("calib/fresh_err_flipped", float(ef[b]), step)
            logger.log_scalar("calib/fresh_err_upright", float(eu[b]), step)
            logger.log_scalar("calib/fresh_eig_flipped", float(uf[b]), step)
            logger.log_scalar("calib/fresh_eig_upright", float(uu[b]), step)

    def _log_flip_value(self, sac_state, latest, key, step):
        """Diagnostic: each learner's Q(s, pi(s)) on the latest upright vs flipped
        states, and (on rounds that start an episode) the step of the first flip."""
        if not hasattr(self, "_flip_value_fn"):
            sac = self.sac

            def per_seed(s, obs, key):
                obs = obs.reshape(-1, obs.shape[-1])
                fl = _flipped(obs)
                first = jnp.where(fl.any(), jnp.argmax(fl), fl.shape[0])

                def per_learner(sc, k):
                    a = sac.act(sc.actor, obs, k)
                    q = jnp.minimum(*nnx.merge(sac.critic_def, sc.critic)(obs, a))
                    m = lambda w: jnp.where(w.sum() > 0, (q * w).sum() / jnp.maximum(w.sum(), 1), jnp.nan)
                    return m(fl), m(~fl)

                qf, qu = jax.vmap(per_learner)(s, jax.random.split(key, 2))
                return qf, qu, first

            self._flip_value_fn = jax.jit(jax.vmap(per_seed, in_axes=(0, 0, None)))
        qf, qu, first = self._flip_value_fn(sac_state, latest.obs, key)
        episode_start = (self._online_updates - 1) % self.cfg.explore_block == 0
        for b, logger in enumerate(self.loggers):
            for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
                logger.log_scalar(f"pose/q_flipped_{name}", float(qf[b, c]), step)
                logger.log_scalar(f"pose/q_upright_{name}", float(qu[b, c]), step)
            if episode_start:
                logger.log_scalar("pose/first_flip_step", float(first[b]), step)

    def _log_pose_eig(self, model_state, latest, key, step):
        """Diagnostic: mean EIG of the latest real transitions, split by whether
        the cheetah is flipped (|obs[1]| > pi/2), under each seed's current model."""
        if not hasattr(self, "_pose_eig_fn"):
            me = self.model_env

            def per_seed(model_state, obs, act, key):
                model = nnx.merge(self._model_def, model_state)
                obs = obs.reshape(-1, obs.shape[-1]); act = act.reshape(-1, act.shape[-1])
                z = model.sample_index(key, me.samples)
                x = jax.vmap(model.single_input)(obs, act)
                u = model.batch_uncertainty(x, z, "eig")
                fl = _flipped(obs)
                mean = lambda m: jnp.where(m.sum() > 0, (u * m).sum() / jnp.maximum(m.sum(), 1), jnp.nan)
                return mean(fl), mean(~fl), u.mean()

            self._pose_eig_fn = jax.jit(jax.vmap(per_seed, in_axes=(0, 0, 0, None)))
        fl, up, all_ = self._pose_eig_fn(model_state, latest.obs, latest.action, key)
        for b, logger in enumerate(self.loggers):
            logger.log_scalar("pose/eig_flipped", float(fl[b]), step)
            logger.log_scalar("pose/eig_upright", float(up[b]), step)
            logger.log_scalar("pose/eig_all", float(all_[b]), step)

    def _value_scale(self, sac_state, buffer, lo, size, key, n=10_000):
        """Per seed S = max(1, p95 - p5) of the eval learner's Q(s, a ~ pi_eval)
        over n buffer states (DEVOTE's robust percentile scale, refreshed per
        update instead of an EMA: one update is thousands of SAC steps)."""
        if not hasattr(self, "_value_scale_fn"):
            sac, ev = self.sac, self.EVAL

            def per_seed(s, obs_buf, lo, size, key):
                s = jax.tree.map(lambda x: x[ev], s)
                k_i, k_a = jax.random.split(key)
                obs = obs_buf[jax.random.randint(k_i, (n,), lo, size)]
                a = sac.act(s.actor, obs, k_a)
                q = jnp.minimum(*nnx.merge(sac.critic_def, s.critic)(obs, a))
                lo_q, hi_q = jnp.percentile(q, jnp.array([5.0, 95.0]))
                return jnp.maximum(1.0, hi_q - lo_q)

            self._value_scale_fn = jax.jit(jax.vmap(per_seed, in_axes=(0, 0, None, None, 0)))
        return self._value_scale_fn(sac_state, buffer.obs, lo, size, key)  # key: per seed

    def _inac_pretrain(self, sac_state, buffer, size, mean, std, key, step):
        """InAC on the offline rows [0, size) for cfg.inac_updates steps, per
        seed and config (task reward only; no model data), then alpha = tau."""
        cfg, sac = self.cfg, self.sac
        tau = cfg.inac_tau
        chunk = 10_000

        def per_learner(s, aux, obs, act, rew, nxt, term, key):
            def body(carry, k):
                s, aux = carry
                k_i, k_u = jax.random.split(k)
                idx = jax.random.randint(k_i, (cfg.batch_size,), 0, size)
                batch = (obs[idx], act[idx], rew[idx], nxt[idx], term[idx])
                s, aux, m = sac.inac_update(s, aux, batch, k_u, tau)
                return (s, aux), m

            (s, aux), m = jax.lax.scan(body, (s, aux), jax.random.split(key, chunk))
            return s, aux, jax.tree.map(lambda x: x.mean(), m)

        per_seed = jax.vmap(per_learner, in_axes=(0, 0, None, None, None, None, None, 0))
        run = jax.jit(jax.vmap(per_seed))  # (B, C) learners; data per seed
        C = sac_state.log_alpha.shape[1]
        k_init, key = vsplit(key, 2)  # key: one per seed
        init_one = jax.vmap(sac.init_inac, in_axes=(0, None, None))
        aux = jax.vmap(init_one)(vsplit(k_init, C).T, mean, std)
        data = (
            buffer.obs, buffer.action, buffer.raw_reward,
            buffer.info["final_observation"], buffer.terminated.astype(jnp.float32),
        )
        n_chunks = max(1, cfg.inac_updates // chunk)
        t0 = time.perf_counter()
        for c in range(n_chunks):
            key, k = vsplit(key, 2)
            sac_state, aux, m = run(sac_state, aux, *data, vsplit(k, C).T)
            if (c + 1) % 10 == 0 or c + 1 == n_chunks:
                jax.block_until_ready(m)
                print(
                    f"inac {(c + 1) * chunk:>8d} updates ({time.perf_counter() - t0:.0f}s)"
                    f" q {float(m['inac_q'].mean()):.1f}"
                    f" actor {float(m['inac_actor_loss'].mean()):.3f}",
                    flush=True,
                )
        for b, logger in enumerate(self.loggers):
            for name, ci in (("explore", self.EXPLORE), ("eval", self.EVAL)):
                for k_, v in m.items():
                    logger.log_scalar(f"sac_{name}/{k_}", float(v[b, ci]), step)
        log_time(self.loggers, "time/inac_pretrain_s", t0, step)
        if cfg.keep_inac_entropy:
            # SAC's alpha tuning would otherwise drive the near-deterministic
            # InAC policy (entropy ~ -7 at tau 0.1) up to the -3 target within a
            # few hundred updates; keep the entropy the pretrained policy has.
            def entropy(actor_state, obs, key):
                k_i, k_s = jax.random.split(key)
                idx = jax.random.randint(k_i, (10_000,), 0, size)
                dist = sac.actor(actor_state).dist(obs[idx])[0]
                return -dist.sample_and_log_prob(seed=k_s)[1].mean()

            key, k = vsplit(key, 2)
            ent = jax.jit(jax.vmap(jax.vmap(entropy, in_axes=(0, None, 0))))(
                sac_state.actor, buffer.obs, vsplit(k, C).T
            )
            sac.target_entropy = float(ent.mean())
            print(f"inac policy entropy {sac.target_entropy:.2f} -> SAC target entropy", flush=True)
        return sac_state._replace(
            log_alpha=jnp.full_like(sac_state.log_alpha, jnp.log(tau))
        )

    def save(self, agent_state: MBPOState, seed_dir: str, b: int) -> None:
        checkpointer = ocp.StandardCheckpointer()
        base = os.path.join(os.path.abspath(seed_dir), "checkpoint")
        _, model_state = nnx.split(unstack_train_state(agent_state.models, b))
        checkpointer.save(os.path.join(base, "model"), model_state)
        for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
            actor = jax.tree.map(lambda x: x[b, c], agent_state.sac.actor)
            checkpointer.save(os.path.join(base, f"sac_{name}", "actor"), actor)
        checkpointer.wait_until_finished()
