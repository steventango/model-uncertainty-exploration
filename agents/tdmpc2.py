"""TD-MPC2 agent: MPPI at every real step with a policy prior and a terminal Q.

Each update fits our world model, then takes ``updates_per_step`` TD-MPC2
gradient steps per new real-env step on uniformly sampled real data (see
:mod:`tdmpc2_solver`): one-step transitions for the explicit variant (planning
in our world model), H-step within-episode sequences for the latent variant
(planning in TD-MPC2's own latent model; our world model then only supplies the
exploration bonus and the model evaluations).

As in :class:`agents.model_based.ModelBasedAgent`, two configs learn per seed:
explore (alpha, beta from the args) acts in the real env and eval (alpha=1,
beta=eval_beta) is evaluated. Each config's Q learns ``alpha * r + beta * u(s, a)``
on real data (u from the current model) and its planner maximises the same
reward in the model, so Q is the matching terminal value.
"""

import os
import time
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx

import validation
from agents.base import Config, Env, Experience
from batching import seed_slice, vsplit
from config import TDMPC2Config
from logger import ExperimentLogger, log_time, log_validation
from model_env import ModelEnvironment, data_obs_bounds
from models import make_batched_model, make_batched_rngs, make_batched_train_model
from models.base import WorldModel
from ppo import unstack_train_state
from tdmpc2_solver import (
    ExplicitPlanner,
    ExplicitTDMPC2,
    LatentPlanner,
    LatentTDMPC2,
    MPCPolicy,
)


class TDMPC2State(NamedTuple):
    models: WorldModel
    model_train_state: Any
    rngs: nnx.Rngs
    td: Any  # ExplicitState | LatentState, (B, C) leading
    obs_bounds: tuple[jax.Array, jax.Array] | None  # (B, obs_dim) each
    key: jax.Array  # (B,) planner keys


def sequence_starts(terminated, truncated, size, horizon):
    """Rows that start ``horizon`` consecutive transitions of one episode, packed
    first, and their count: rows ``i`` with ``i + horizon <= size`` and no episode
    end among transitions ``i .. i + horizon - 2`` (the last may end it)."""
    n = terminated.shape[0]
    done = (terminated | truncated).astype(jnp.int32)
    c = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(done)])
    i = jnp.arange(n)
    ends = c[jnp.minimum(i + horizon - 1, n)] - c[i]
    valid = (i + horizon <= size) & (ends == 0)
    return jnp.nonzero(valid, size=n, fill_value=0)[0], valid.sum()


class TDMPC2Agent:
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
        cfg: TDMPC2Config,
        env: Env,
        env_params,
        model_env: ModelEnvironment,
        alpha: float,
        beta: float,
        eval_beta: float,
        loggers: list[ExperimentLogger],
        rollout_envs: int,
        eval_envs: int,
        clip_obs_to_data: bool = False,
        val_data=None,
        env_name: str = "",
        model_eval_cfg=None,
    ):
        self.model_name = model_name
        self.model_config = model_config
        self.model_dims = model_dims
        self.predict_reward_terminated = predict_reward_terminated
        self.head = head
        self.cfg = cfg
        self.env = env
        self.env_params = env_params
        self.model_env = model_env
        self.alphas = (float(alpha), 1.0)
        self.betas = (float(beta), float(eval_beta))
        self.loggers = loggers
        self.rollout_envs, self.eval_envs = rollout_envs, eval_envs
        self.clip_obs_to_data = clip_obs_to_data
        self.val_data = val_data
        self.env_name = env_name
        self.model_eval_cfg = model_eval_cfg
        self._model_eval = None
        self._model_eval_last = -(10**12)

        single = seed_slice(env_params, 0)
        space = env.action_space(single)
        obs_dim, act_dim = model_dims[1], space.shape[0]
        self.seed_steps = cfg.seed_steps
        if cfg.latent:
            self.td = LatentTDMPC2(cfg, obs_dim, act_dim, cfg.gamma)
            self.planner = LatentPlanner(cfg, self.td, space.low, space.high)
        else:
            self.td = ExplicitTDMPC2(cfg, obs_dim, act_dim, cfg.gamma)
            self.planner = ExplicitPlanner(
                cfg, self.td, model_env, single, space.low, space.high
            )
        self._train_model = make_batched_train_model(
            model_name, model_config["UPDATE_STEPS"], model_config["MINIBATCH_SIZE"],
            **({"config": model_config} if model_name == "pe" else {}),
        )
        self._val_metrics = validation.make_batched_validation_metrics()
        self._train_td = {}  # jitted per number of gradient steps
        self._env_steps = 0  # online real-env steps seen by update()
        self._trained = False  # first post-seed update done
        self._policy_calls = 0

    # --- state -----------------------------------------------------------

    def init(self, key: jax.Array) -> TDMPC2State:
        td_key, model_key, rngs_key, val_key, plan_key = vsplit(key, 5)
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
        td = jax.vmap(jax.vmap(self.td.init))(vsplit(td_key, 2).T)
        return TDMPC2State(
            models, model_train_state, make_batched_rngs(rngs_key), td, None, plan_key
        )

    def _policy(self, agent_state: TDMPC2State, c: int, num_envs: int, uniform=False):
        n_seeds = agent_state.key.shape[0]
        self._policy_calls += 1
        keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(
            agent_state.key, self._policy_calls
        )
        H, A = self.cfg.horizon, self.td.act_dim
        return (
            MPCPolicy(
                self.planner,
                jax.tree.map(lambda x: x[:, c], agent_state.td),
                agent_state.models,
                agent_state.obs_bounds,
                jnp.zeros((n_seeds, num_envs, H, A)),
                jax.random.key_data(keys),
                self.alphas[c],
                self.betas[c],
                explore=c == self.EXPLORE,
                uniform=uniform,
            ),
            None,
            None,
            None,
        )

    def explore_policy(self, agent_state: TDMPC2State):
        uniform = self._env_steps < self.seed_steps
        return self._policy(agent_state, self.EXPLORE, self.rollout_envs, uniform)

    def eval_policy(self, agent_state: TDMPC2State):
        return self._policy(agent_state, self.EVAL, self.eval_envs)

    # --- training ----------------------------------------------------------

    def _make_train_td(self, n_steps: int):
        cfg, td, me, planner = self.cfg, self.td, self.model_env, self.planner
        use_bonus = any(b != 0.0 for b in self.betas)
        alphas, betas = jnp.array(self.alphas), jnp.array(self.betas)
        H = cfg.horizon if cfg.latent else 1

        def per_config(model, buffer, size, starts, n_starts, s, alpha, beta, key):
            def batch(key):
                """(H, N, ...) consecutive transitions; (N, ...) when not latent."""
                k_i, k_z = jax.random.split(key)
                j = jax.random.randint(k_i, (cfg.batch_size,), 0, n_starts)
                idx = starts[j][None] + jnp.arange(H)[:, None]  # (H, N)
                obs, act = buffer.obs[idx], buffer.action[idx]
                r = alpha * buffer.raw_reward[idx]
                if use_bonus:
                    z = model.sample_index(k_z, me.samples)
                    x = jax.vmap(model.single_input)(
                        obs.reshape(-1, obs.shape[-1]), act.reshape(-1, act.shape[-1])
                    )
                    u = model.batch_uncertainty(x, z, me.explore_bonus)
                    r = r + beta * u.reshape(r.shape)
                out = (
                    obs,
                    jnp.clip(planner.from_env(act), -1.0, 1.0),
                    r,
                    buffer.info["final_observation"][idx],
                    buffer.terminated[idx].astype(jnp.float32),
                )
                return out if cfg.latent else jax.tree.map(lambda x: x[0], out)

            def step(s, key):
                k_b, k_u = jax.random.split(key)
                return td.update(s, batch(k_b), k_u)

            s, metrics = jax.lax.scan(step, s, jax.random.split(key, n_steps))
            return s, jax.tree.map(lambda x: x.mean(), metrics)

        def per_seed(model_state, buffer, size, s, key):
            model = nnx.merge(self._model_def, model_state)
            starts, n_starts = sequence_starts(
                buffer.terminated, buffer.truncated, size, H
            )
            return jax.vmap(
                per_config, in_axes=(None, None, None, None, None, 0, 0, 0, 0)
            )(model, buffer, size, starts, n_starts, s, alphas, betas, jax.random.split(key, 2))

        return jax.jit(jax.vmap(per_seed, in_axes=(0, 0, None, 0, 0)))

    def update(
        self, agent_state: TDMPC2State, experience: Experience, key: jax.Array
    ) -> TDMPC2State:
        cfg = self.cfg
        step = experience.step
        val_keys, td_key = vsplit(key, 2)
        size = jnp.asarray(experience.size)

        mcfg = self.model_eval_cfg
        eval_due = (
            mcfg is not None and mcfg.enabled and step - self._model_eval_last >= mcfg.every
        )
        if eval_due:
            self._model_eval_last = step
            if experience.latest is not None:  # newest real data, before training
                n = experience.latest.obs.shape[1] * experience.latest.obs.shape[2]
                sl = slice(experience.size - n, experience.size)
                b = experience.buffer
                self._get_model_eval(agent_state.models).online(
                    self.loggers,
                    nnx.split(agent_state.models)[1],
                    b.obs[:, sl],
                    b.action[:, sl],
                    b.info["final_observation"][:, sl],
                    val_keys[0],
                    step,
                )
        t0 = time.perf_counter()
        history = self._train_model(
            agent_state.models,
            agent_state.model_train_state,
            experience.buffer,
            size,
            agent_state.rngs,
        )
        jax.block_until_ready(history)
        log_time(self.loggers, "time/model_train_s", t0, step)
        for b, logger in enumerate(self.loggers):
            logger.log_loss_history(seed_slice(history, b), experience.rollout)
        if eval_due:
            self._get_model_eval(agent_state.models).heldout_sets(
                self.loggers, nnx.split(agent_state.models)[1], val_keys[0], step
            )
        if self.val_data is not None:
            log_validation(
                self.loggers,
                self._val_metrics,
                agent_state.models,
                *self.val_data,
                step,
                val_keys,
            )

        buffer = experience.buffer
        if self.clip_obs_to_data:
            bounds = jax.vmap(data_obs_bounds, in_axes=(0, None))
            low, high = bounds(buffer.obs, size)
            nlow, nhigh = bounds(buffer.info["final_observation"], size)
            agent_state = agent_state._replace(
                obs_bounds=(jnp.minimum(low, nlow), jnp.maximum(high, nhigh))
            )

        # Gradient steps: TD-MPC2 trains nothing during the seed steps, then
        # takes seed_steps updates at once and updates_per_step per env step.
        if experience.latest is None:
            n_steps = cfg.offline_updates
        else:
            new = experience.latest.obs.shape[1] * experience.latest.obs.shape[2]
            self._env_steps += new
            if self._env_steps < self.seed_steps:
                return agent_state
            n_steps = round(
                cfg.updates_per_step * (new if self._trained else self._env_steps)
            )
            self._trained = True
        if n_steps == 0:
            return agent_state

        td_state = agent_state.td
        self._model_def, model_state = nnx.split(agent_state.models)
        if n_steps not in self._train_td:
            self._train_td[n_steps] = self._make_train_td(n_steps)
        t0 = time.perf_counter()
        td_state, metrics = self._train_td[n_steps](
            model_state, buffer, size, td_state, td_key
        )
        jax.block_until_ready(metrics)
        log_time(self.loggers, "time/tdmpc2_train_s", t0, step)
        for b, logger in enumerate(self.loggers):
            for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
                for k, v in metrics.items():
                    logger.log_scalar(f"tdmpc2_{name}/{k}", float(v[b, c]), step)
        return agent_state._replace(td=td_state)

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

    def save(self, agent_state: TDMPC2State, seed_dir: str, b: int) -> None:
        checkpointer = ocp.StandardCheckpointer()
        base = os.path.join(os.path.abspath(seed_dir), "checkpoint")
        _, model_state = nnx.split(unstack_train_state(agent_state.models, b))
        checkpointer.save(os.path.join(base, "model"), model_state)
        for name, c in (("explore", self.EXPLORE), ("eval", self.EVAL)):
            s = jax.tree.map(lambda x, c=c: x[b, c], agent_state.td)
            parts = {"pi": s.pi, **(s.model if self.cfg.latent else {"qs": s.qs})}
            for part, state in parts.items():
                checkpointer.save(os.path.join(base, f"tdmpc2_{name}", part), state)
        checkpointer.wait_until_finished()
