import dataclasses
import functools
import math
import os
import time
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import struct
from gymnax.environments import environment, spaces

from agents.base import Env, Experience
from batching import seed_slice
from config import OpaxConfig
from logger import log_time
from opax.models.active_learning_model import ActiveLearningHUCRLModel
from opax.optimizers.dummy_policy_optimizer import BestSequences
from opax.optimizers.icem_trajectory_optimizer import ICemTO
from opax.optimizers.sac_based_optimizer import SACOptimizer, SacState
from opax.utils.replay_buffer import Transition as OpaxTransition
from opax.utils.type_aliases import ModelProperties, default_model_properties
from ppo import Transition

# Floor on the OPAX normalizer's std (constant dims, e.g. before data varies).
NORMALIZER_EPS = 1e-6


class ActionCodec:
    """Converts actions between iCEM's plan space, the model's input and the env.

    Three spaces:
      plan  : what iCEM samples, unit scale [-1, 1], shape (..., act_dim + obs_dim).
              The first act_dim entries are the real action, the rest is HUCRL's eta.
      model : the applied action as the dynamics model sees it, shape (..., act_dim).
              Box -> unit scale [-1, 1]; Discrete -> centre of the chosen bin (act_dim = 1).
      env   : what env.step takes and the buffer stores.
              Box -> [low, high], shape (..., act_dim); Discrete -> int32 index, shape (...).

    Discrete actions use n equal bins over [-1, 1], so they stay a single ordered input
    (fine for CartPole / Acrobot / MountainCar). For unordered actions, switch snap and
    from_buffer to one-hot; nothing else changes.
    """

    def __init__(self, action_space: spaces.Discrete | spaces.Box):
        self.discrete = isinstance(action_space, spaces.Discrete)
        if self.discrete:
            self.n = int(action_space.n)
            self.act_dim = 1
        else:
            shape = tuple(action_space.shape)
            self.act_dim = math.prod(shape)
            self.low = jnp.broadcast_to(
                jnp.asarray(action_space.low, jnp.float32), shape
            )
            self.high = jnp.broadcast_to(
                jnp.asarray(action_space.high, jnp.float32), shape
            )
            if not (
                jnp.all(jnp.isfinite(self.low)) and jnp.all(jnp.isfinite(self.high))
            ):
                raise ValueError(
                    "ActionCodec needs a Box action space with finite bounds"
                )

    def _bin_index(self, u: jax.Array) -> jax.Array:
        i = jnp.floor((u + 1.0) / 2.0 * self.n)
        return jnp.clip(i, 0, self.n - 1).astype(jnp.int32)

    def _bin_center(self, i: jax.Array) -> jax.Array:
        return 2.0 * (i.astype(jnp.float32) + 0.5) / self.n - 1.0

    def snap(self, plan: jax.Array) -> jax.Array:
        """Plan space -> plan space with the real-action part replaced by the action that
        will actually be applied. Eta (entries past act_dim) passes through unchanged."""
        if not self.discrete:
            return plan
        center = self._bin_center(self._bin_index(plan[..., :1]))
        return plan.at[..., :1].set(center)

    def to_env(self, action: jax.Array) -> jax.Array:
        """Model space (..., act_dim) -> env action."""
        action = action[..., : self.act_dim]
        if self.discrete:
            return self._bin_index(action[..., 0])
        unit = jnp.clip(action, -1.0, 1.0)
        return self.low + (unit + 1.0) / 2.0 * (self.high - self.low)

    def from_buffer(self, action: jax.Array) -> jax.Array:
        """Env action in the buffer layout -> model space (..., act_dim).

        Buffer layout (data.collate_rollout / _batch_action): Box (..., act_dim);
        Discrete (..., 1) int indices.
        """
        if self.discrete:
            return self._bin_center(action[..., 0])[..., None]
        return 2.0 * (action - self.low) / (self.high - self.low) - 1.0


class OracleReward:
    """The reward model OPAX's dynamics model calls during planning.

    BayesianDynamicsModel/HUCRLModel call ``predict(obs, action, next_obs, rng)`` once per
    particle with unbatched obs (obs_dim,) and a model-space action (act_dim,) that is
    already snapped. The env's own reward oracle (``obs_to_reward_terminated``, from the
    state-reconstruction wrappers or the Brax wrapper) gives the reward. The planners
    ignore termination, so where the reward is constant (``env.constant_reward``) every
    plan would tie; there, terminal states give 0 instead. Elsewhere the env's reward is
    used as is: it may pay out on termination (MountainCarContinuous's +100).

    ``env_params`` must be a single (unbatched) params object, e.g.
    ``seed_slice(env_params, 0)``. The model's jitted evaluate functions capture this
    object at construction, outside any vmap over seeds, so it cannot be per-seed. That
    is fine because env params only differ per seed for DeepSea, which OPAX rejects.
    """

    def __init__(self, env: Env, env_params: environment.EnvParams, codec: ActionCodec):
        if not hasattr(env, "obs_to_reward_terminated"):
            raise ValueError(
                "OPAX needs an env with obs_to_reward_terminated (a state-reconstruction "
                "wrapper or a Brax wrapper that defines it)."
            )
        self.env = env
        self.env_params = env_params
        self.codec = codec
        self.zero_at_termination = getattr(env, "constant_reward", False)

    def predict(
        self,
        obs: jax.Array,
        action: jax.Array,
        next_obs: jax.Array,
        rng: jax.Array | None = None,
    ) -> jax.Array:
        reward, terminated = self.env.obs_to_reward_terminated(
            obs, self.codec.to_env(action), next_obs, self.env_params
        )
        if self.zero_at_termination:
            reward = jnp.where(terminated, 0.0, reward)
        return jnp.asarray(reward, jnp.float32)


class SnappedHUCRLModel(ActiveLearningHUCRLModel):
    """ActiveLearningHUCRLModel whose planning entry points see the applied action.

    iCEM samples continuous plans; ``evaluate`` (eval planner, mean model + oracle reward)
    and ``evaluate_for_exploration`` (explore planner, OPAX objective + optimism) first
    replace the real-action part of each plan step with ``codec.snap`` (the action the env
    will actually receive), so planning rolls out the same actions the model is trained
    on. Eta passes through unchanged.

    Done in ``_init_fn`` because every constructor in the parent chain calls it and
    rebuilds these two functions; the most-derived override runs last, so the wrap always
    survives. Each wrapper is jitted and assigned once per call, which keeps its identity
    stable: ``ICemTO._optimize_with_params`` takes ``evaluate_fn`` as a static jit arg.

    Only these two functions are snapped. Snap the action yourself before calling
    ``predict``, ``predict_with_mean`` or ``predict_with_uncertainty`` directly.
    """

    def __init__(self, codec: ActionCodec, *args, **kwargs):
        # Set before super().__init__: the parent constructors call _init_fn.
        self.codec = codec
        super().__init__(*args, **kwargs)

    def _init_fn(self):
        super()._init_fn()
        snap = self.codec.snap
        evaluate = self.evaluate
        evaluate_for_exploration = self.evaluate_for_exploration

        def snapped_evaluate(
            parameters,
            obs,
            action,
            rng,
            model_props: ModelProperties = default_model_properties,
            sampling_idx=None,
        ):
            return evaluate(
                parameters,
                obs,
                snap(action),
                rng,
                model_props=model_props,
                sampling_idx=sampling_idx,
            )

        def snapped_evaluate_for_exploration(
            parameters,
            obs,
            action,
            rng,
            model_props: ModelProperties = default_model_properties,
            sampling_idx=None,
        ):
            return evaluate_for_exploration(
                parameters,
                obs,
                snap(action),
                rng,
                model_props=model_props,
                sampling_idx=sampling_idx,
            )

        self.evaluate = jax.jit(snapped_evaluate)
        self.evaluate_for_exploration = jax.jit(snapped_evaluate_for_exploration)


def initial_model_props(
    obs_dim: int, act_dim: int, batch_shape: tuple[int, ...] = ()
) -> ModelProperties:
    # starts a model with identity transformations on the normalizer,
    # vmappable
    obs_shape = (*batch_shape, obs_dim)
    act_shape = (*batch_shape, act_dim)
    return ModelProperties(
        alpha=jnp.ones(obs_shape, jnp.float32),
        bias_obs=jnp.zeros(obs_shape, jnp.float32),
        bias_act=jnp.zeros(act_shape, jnp.float32),
        bias_out=jnp.zeros(obs_shape, jnp.float32),
        scale_obs=jnp.ones(obs_shape, jnp.float32),
        scale_act=jnp.ones(act_shape, jnp.float32),
        scale_out=jnp.ones(obs_shape, jnp.float32),
    )


class OpaxState(NamedTuple):
    model_params: Any
    # This seed's untrained ensemble, never changed: what every model reset returns to.
    initial_model_params: Any
    model_props: ModelProperties
    # SAC policies (--opax.planner sac); None under iCEM.
    sac: SacState | None = None
    # iCEM's last exploration plan (horizon, planning_dim), which the next one starts
    # from. As the original, never cleared: it carries over episodes and model updates.
    warm_start: jax.Array | None = None


@struct.dataclass(frozen=True)
class OpaxPolicy:
    model_params: Any
    model_props: ModelProperties
    # SAC policies (--opax.planner sac); None under iCEM, which plans with the model.
    sac: SacState | None = None
    # OpaxState.warm_start; None under SAC and for evaluation, which starts from zeros.
    warm_start: jax.Array | None = None
    # Static (part of the pytree structure, not a leaf) so the rollout can branch on it
    # with a plain `if` and jit compiles explore and eval rollouts separately.
    evaluation: bool = struct.field(pytree_node=False, default=False)


class OpaxAgent:
    """OPAX: optimistic active exploration with an MPC (iCEM) planner.

    Exploration plans with the OPAX objective (sum log(1 + sigma_ep^2 / sigma_al^2)) and
    HUCRL optimism; evaluation plans for the env's oracle reward with the mean model.
    The model is a probabilistic ensemble retrained on the whole buffer every update.
    """

    on_policy: ClassVar[bool] = False

    def __init__(
        self,
        config: OpaxConfig,
        env,
        env_params,
        obs_dim,
        loggers,
        val_data=None,
        uncertainty_points=None,
    ):
        # (obs, action) from validation.generate_opax_uncertainty_points, in the buffer
        # layout: logs the original's validation uncertainty after every update.
        self.uncertainty_points = uncertainty_points
        # Held-out transitions (validation.generate_validation_data), as for MUE: logs
        # validation/dynamics_mae after every update. Actions in the buffer layout.
        self.val_data = val_data
        # Env params are identical across seeds for every env OPAX supports (only
        # DeepSea differs, and it is rejected), so one slice serves all seeds.
        single_env_params = seed_slice(env_params, 0)
        action_remapper = ActionCodec(env.action_space(single_env_params))
        self.act_dim = action_remapper.act_dim  # 1 for Discrete (bin centre), not n
        self.obs_dim = obs_dim
        self.planning_dim = (
            self.act_dim + obs_dim
        )  # real action, then HUCRL's eta per obs dim

        self.codec = action_remapper
        self.model = SnappedHUCRLModel(
            codec=action_remapper,
            obs_dim=obs_dim,
            act_dim=self.act_dim,
            reward_model=OracleReward(env, single_env_params, action_remapper),
            model_class="ProbabilisticEnsembleModel",
            num_ensemble=config.num_ensembles,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            deterministic=config.deterministic_env,
            pred_diff=config.pred_diff,
            beta=config.beta,
            lr=config.model_lr,
        )

        self.optimizer = ICemTO(
            horizon=config.horizon,
            action_dim=(self.planning_dim,),
            dynamics_model_list=[self.model],
            n_particles=config.n_particles,
            num_samples=config.num_samples,
            num_elites=config.num_elites,
            init_std=config.init_std,
            alpha=config.alpha,
            num_steps=config.num_steps,
            exponent=config.exponent,
            elite_set_fraction=config.elite_set_fraction,
        )

        # SAC policy optimizer (--opax.planner sac), trained in the model after every
        # model update. Its own list: SACOptimizer appends the active-learning model
        # again, giving an eval agent (index 0) and an exploration agent (index -1).
        self.sac = None
        if config.planner == "sac":
            sac = config.sac
            self.sac = SACOptimizer(
                action_dim=(self.planning_dim,),
                dynamics_model_list=[self.model],
                horizon=sac.horizon,
                transitions_per_update=sac.initial_states_per_update,
                train_steps_per_model_update=sac.steps_per_model_update,
                normalize=sac.normalize,
                reset_actor_params=sac.reset_actor_params,
                target_soft_update_tau=sac.target_soft_update_tau,
                use_bugged_rng=sac.use_bugged_rng,
                sac_kwargs={
                    "discount": sac.discount,
                    "init_ent_coef": sac.init_ent_coef,
                    "lr_actor": sac.lr_actor,
                    "weight_decay_actor": sac.weight_decay_actor,
                    "lr_critic": sac.lr_critic,
                    "weight_decay_critic": sac.weight_decay_critic,
                    "lr_alpha": sac.lr_alpha,
                    "weight_decay_alpha": sac.weight_decay_alpha,
                    "actor_features": list(sac.actor_features),
                    "critic_features": list(sac.critic_features),
                    "scale_reward": sac.scale_reward,
                    "tune_entropy_coef": sac.tune_entropy_coef,
                    "tau": sac.tau,
                    "batch_size": sac.batch_size,
                    "train_steps": sac.train_steps,
                },
            )
        # Model updates so far; SAC agents reset while it is below
        # reset_optimizer_params_for (the original's ModelBasedAgent.update_steps).
        # Python state, not in OpaxState: it is not checkpointed.
        self.update_steps = 0

        self.config = config
        self.loggers = loggers

        # One compiled update for all seeds: per-seed core vmapped over the seed axis
        # (buffer arrays, state and keys batched; size shared). train_sac / reset_agent
        # are Python bools, the same for every seed, so they are static: SACOptimizer's
        # reset is a Python `if`. iCEM always passes False and compiles once.
        def update_batched(
            state,
            obs,
            action,
            next_obs,
            size,
            num_train_steps,
            key,
            train_sac,
            reset_agent,
        ):
            update_one = functools.partial(
                self._update_one, train_sac=train_sac, reset_agent=reset_agent
            )
            return jax.vmap(update_one, in_axes=(0, 0, 0, 0, None, None, 0))(
                state, obs, action, next_obs, size, num_train_steps, key
            )

        self._update = jax.jit(
            update_batched, static_argnames=("train_sac", "reset_agent")
        )
        self._uncertainty_metrics = jax.jit(jax.vmap(self.uncertainty_metrics))

    def init(self, keys: jax.Array) -> OpaxState:
        """keys: (B,) seed keys -> OpaxState with a leading B axis on every leaf."""
        state = jax.vmap(self.initialize_model)(keys)
        self._log_uncertainty(state, 0)
        return state

    def uncertainty_metrics(
        self, model_params, props: ModelProperties
    ) -> dict[str, jax.Array]:
        """One seed. The original's ModelBasedTrainer.validate_model, same names.

        The epistemic std is the ensemble's disagreement on the next obs, in raw obs
        units, summed over obs dims and not scaled by the calibration alpha."""
        obs, action = self.uncertainty_points
        zeros = jnp.zeros(obs.shape[0])
        means, stds = self.model.predict_raw(
            model_params,
            OpaxTransition(
                obs=obs,
                action=self.codec.from_buffer(action).astype(jnp.float32),
                next_obs=jnp.zeros_like(obs),
                reward=zeros,
                done=zeros,
            ),
            model_props=props,
        )
        eps_std = jnp.std(means, axis=0)
        al_std = jnp.sqrt(jnp.mean(jnp.square(stds), axis=0))
        info_gain = jnp.log(1 + jnp.square(eps_std / (al_std + 1e-6))).sum(axis=-1)
        eps_std = eps_std.sum(axis=-1)
        return {
            "validation_al_std": al_std.sum(axis=-1).mean(),
            "validation_eps_std_mean": eps_std.mean(),
            "validation_eps_std_max": eps_std.max(),
            "validation_eps_std_std": eps_std.std(),
            "max_info_gain": info_gain.max(),
            "mean_info_gain": info_gain.mean(),
        }

    def _log_uncertainty(self, state: OpaxState, step: int) -> None:
        if self.uncertainty_points is None:
            return
        metrics = self._uncertainty_metrics(state.model_params, state.model_props)
        for name, values in metrics.items():
            for b, logger in enumerate(self.loggers):
                logger.log_scalar(f"opax/{name}", values[b], step)

    # initializes an OpaxState with identity scaling and default parameters
    def initialize_model(self, key: jax.Array):
        props = initial_model_props(self.obs_dim, self.act_dim, ())
        params = self.model.init_params(key)
        sac_state = warm_start = None
        if self.sac is not None:
            # fold_in leaves `key` (and so the model's init) as it was under iCEM.
            sac_state = self.sac.init_state(jax.random.fold_in(key, 1))
        else:
            warm_start = jnp.zeros((self.optimizer.horizon, self.planning_dim))
        return OpaxState(params, params, props, sac_state, warm_start)

    def explore_policy(self, agent_state: OpaxState) -> "OpaxPolicy":
        return self.policy(agent_state, evaluation=False)

    def eval_policy(self, agent_state: OpaxState) -> "OpaxPolicy":
        return self.policy(agent_state, evaluation=True)

    def policy(self, agent_state: OpaxState, evaluation: bool) -> "OpaxPolicy":
        # no planning here, just a way to
        return OpaxPolicy(
            model_params=agent_state.model_params,
            model_props=agent_state.model_props,
            sac=agent_state.sac,
            warm_start=None if evaluation else agent_state.warm_start,
            evaluation=evaluation,
        )

    def after_rollout(self, agent_state: OpaxState, policy: OpaxPolicy) -> OpaxState:
        """Keep the last exploration plan for the next rollout (run_online's hook)."""
        return agent_state._replace(warm_start=policy.warm_start)

    def make_rollout(self, config, env, env_params, training=True):
        """Real-env rollout that plans with iCEM at every step (MPC).

        Same contract as ppo.make_rollout, so run_online and evaluation can use it:
        runner_state = (policy, env_state, obs, rng) for ONE seed (the callers nnx.vmap
        over seeds), obs (E, obs_dim) with E envs batched by VecEnv. Returns the updated
        runner_state and a ppo.Transition with (T, E, ...) leaves, T = config["NUM_STEPS"].

        ``training`` is ignored: OPAX has no in-rollout normalizer updates, and whether to
        explore or exploit is ``policy.evaluation`` (static), not this flag.
        """
        model_optimizer = self.optimizer
        sac = self.sac
        codec = self.codec
        horizon = model_optimizer.horizon
        planning_dim = self.planning_dim

        def to_transition(obs, action, reward, terminated, truncated, info):
            # PPO-only fields are zero; obs/action/reward equal their raw versions.
            zeros = jnp.zeros_like(reward)
            return Transition(
                terminated,
                truncated,
                action,
                zeros,  # value
                zeros,  # next_value
                reward,
                zeros,  # log_prob
                obs,
                info,
                obs,  # raw_obs
                action,  # raw_action
                reward,  # raw_reward
            )

        def sac_rollout(policy, env_state, obs, rng):
            """Act with the trained SAC policy; no planning, no warm start."""
            num_envs = obs.shape[0]

            def env_step(carry, unused):
                env_state, obs, rng = carry
                rng, act_rng, step_rng = jax.random.split(rng, 3)

                # ACT: eval takes the eval agent's mean action, exploration samples the
                # exploration agent (the original's get_action_for_eval / _exploration).
                # Both normalize obs themselves. Static flag, as for iCEM.
                if policy.evaluation:
                    plan = sac.get_action_for_eval(
                        policy.sac, obs, act_rng, agent_idx=0
                    )
                else:
                    plan = sac.get_action_for_exploration(policy.sac, obs, act_rng)
                # Drop eta, snap to the applied action, map to env scale.
                action = codec.to_env(codec.snap(plan))

                step_keys = jax.random.split(step_rng, num_envs)
                next_obs, env_state, reward, terminated, truncated, info = env.step(
                    step_keys, env_state, action, env_params
                )
                transition = to_transition(
                    obs, action, reward, terminated, truncated, info
                )
                return (env_state, next_obs, rng), transition

            (env_state, obs, rng), traj_batch = jax.lax.scan(
                env_step, (env_state, obs, rng), None, length=config["NUM_STEPS"]
            )
            return (policy, env_state, obs, rng), traj_batch

        def rollout(runner_state):
            policy, env_state, obs, rng = runner_state
            if sac is not None:
                return sac_rollout(policy, env_state, obs, rng)
            num_envs = obs.shape[0]

            def plan_one(obs_e, warm_e, key_e):
                """Plan for one env. obs_e (obs_dim,), warm_e that env's BestSequences.

                The planner vmaps over a batch of observations but keeps only the first
                one's warm start, so it is called with a batch of 1 per env, and envs are
                vmapped outside. Returns the first planned step (planning_dim,) and the
                env's updated warm start.
                """
                particle_key, optimizer_key = jax.random.split(key_e)
                plan_kwargs = {
                    "dynamics_params": policy.model_params,
                    "obs": obs_e[None],
                    "best_sequences": warm_e,
                    "key": particle_key[None],
                    "optimizer_key": optimizer_key[None],
                    "model_props": policy.model_props,
                }
                # Static flag: only one planner is traced into each compiled rollout.
                # Keyword-only call: optimize is a partial with model_index bound by name.
                if policy.evaluation:
                    sequence, _, warm_e = model_optimizer.optimize(**plan_kwargs)
                else:
                    sequence, _, warm_e = model_optimizer.optimize_for_exploration(
                        **plan_kwargs
                    )
                return sequence[0, 0], warm_e

            def env_step(carry, unused):
                warm, env_state, obs, rng = carry
                rng, plan_rng, step_rng = jax.random.split(rng, 3)

                # PLAN: one independent iCEM optimization per env.
                plan_keys = jax.random.split(plan_rng, num_envs)
                first_step, warm = jax.vmap(plan_one)(obs, warm, plan_keys)

                # ACT: drop eta, snap to the applied action, map to env scale.
                action = codec.to_env(codec.snap(first_step))

                # STEP ENV (VecEnv is batched over E).
                step_keys = jax.random.split(step_rng, num_envs)
                next_obs, env_state, reward, terminated, truncated, info = env.step(
                    step_keys, env_state, action, env_params
                )

                # Evaluation starts every episode afresh. Exploration keeps its plan when
                # the env auto-resets, as the original.
                if policy.evaluation:
                    done = jnp.logical_or(terminated, truncated)
                    warm = jax.tree.map(
                        lambda w: jnp.where(
                            done.reshape((num_envs,) + (1,) * (w.ndim - 1)), 0.0, w
                        ),
                        warm,
                    )

                transition = to_transition(
                    obs, action, reward, terminated, truncated, info
                )
                return (warm, env_state, next_obs, rng), transition

            # One warm start per env (eval keeps one sequence per model; there is one
            # model). Exploration continues from the last rollout's plan, eval from zeros.
            plan = policy.warm_start
            if plan is None:
                plan = jnp.zeros((horizon, planning_dim), jnp.float32)
            warm = BestSequences(
                evaluation_sequences=jnp.zeros(
                    (num_envs, 1, horizon, planning_dim), jnp.float32
                ),
                exploration_sequence=jnp.broadcast_to(plan, (num_envs, *plan.shape)),
            )
            (warm, env_state, obs, rng), traj_batch = jax.lax.scan(
                env_step, (warm, env_state, obs, rng), None, length=config["NUM_STEPS"]
            )
            if not policy.evaluation:
                # The original keeps the first env's plan (we explore with one env).
                policy = policy.replace(warm_start=warm.exploration_sequence[0])
            return (policy, env_state, obs, rng), traj_batch

        return rollout

    def update(
        self, agent_state: OpaxState, experience: Experience, key: jax.Array
    ) -> OpaxState:
        """Refit the ensemble and the OPAX normalizer on the whole buffer, per seed.

        key: (B,) per-seed keys (run_online passes vsplit(key)).
        """
        step = experience.size
        buffer = experience.buffer
        # As the original ModelBasedAgent: count every model update before SAC trains,
        # whether or not it trains; agents reset during the first updates.
        self.update_steps += 1
        train_sac = reset_agent = False
        if self.sac is not None:
            train_sac = experience.size > self.config.sac.initial_states_per_update
            reset_agent = self.update_steps < self.config.sac.reset_optimizer_params_for
        # Epoch-based step count, as the original ModelBasedAgent.train_step. Passed
        # traced (not static), so a growing buffer doesn't recompile the update.
        num_train_steps = min(
            math.ceil(
                experience.size
                * self.config.model_epochs
                / self.config.model_batch_size
            ),
            self.config.max_model_train_steps,
        )
        t0 = time.perf_counter()
        new_state, metrics = self._update(
            agent_state,
            buffer.obs,
            buffer.action,
            buffer.info["final_observation"],
            jnp.asarray(experience.size),
            jnp.asarray(num_train_steps),
            key,
            train_sac=train_sac,
            reset_agent=reset_agent,
        )
        jax.block_until_ready(new_state)
        log_time(self.loggers, "time/model_train_s", t0, step)
        for b, logger in enumerate(self.loggers):
            logger.log_scalar("opax/train_nll", metrics["train_nll"][b], step)
            logger.log_scalar("opax/grad_norm", metrics["grad_norm"][b], step)
            logger.log_scalar("opax/val_mse", metrics["val_mse"][b], step)
            logger.log_scalar(
                "opax/val_mse_no_change", metrics["val_mse_no_change"][b], step
            )
            logger.log_scalar("opax/calibration_alpha", metrics["alpha_mean"][b], step)
            logger.log_scalar(
                "opax/calibration_error", metrics["calibration_error"][b], step
            )
            if "dynamics_mae" in metrics:
                logger.log_scalar(
                    "validation/dynamics_mae", metrics["dynamics_mae"][b], step
                )
        self._log_uncertainty(new_state, step)
        return new_state

    def _update_one(
        self,
        state: OpaxState,
        obs: jax.Array,
        action: jax.Array,
        next_obs: jax.Array,
        size: jax.Array,
        num_train_steps: jax.Array,
        key: jax.Array,
        train_sac: bool = False,
        reset_agent: bool = True,
    ) -> tuple[OpaxState, dict[str, jax.Array]]:
        """One seed. obs/next_obs (N, obs_dim), action in buffer layout (N, act_dim) or
        (N, 1) ints for Discrete; only the first `size` rows are filled. The model
        takes num_train_steps gradient steps (same for every seed).

        train_sac / reset_agent (static) train the SAC agents in the refit model, as
        SACOptimizer.train(reset_agent=...); both are False under iCEM."""
        config = self.config
        train_key, val_key = jax.random.split(key)
        # As the original: a reset returns to the seed's own initial parameters, not a
        # fresh draw. The optimizer state is cleared every update, reset or not
        # (the original's reset_model_opt_state=True).
        params = (
            state.initial_model_params if config.reset_model else state.model_params
        )
        opt_state = self.model.init_opt_state(params)

        # Model space: unit-scale (Box) or bin-centre (Discrete) actions. The model
        # predicts the change in obs when pred_diff, else the next obs.
        action = self.codec.from_buffer(action).astype(jnp.float32)
        target = next_obs - obs if config.pred_diff else next_obs

        # OPAX normalizer from the filled rows only (masked mean/std, as in
        # models/base.py:update_stats); recomputed from scratch, not running stats.
        mask = (jnp.arange(obs.shape[0]) < size)[:, None]

        def mean_std(x):
            mean = jnp.mean(x, axis=0, where=mask)
            std = jnp.maximum(jnp.std(x, axis=0, where=mask), NORMALIZER_EPS)
            return mean.astype(jnp.float32), std.astype(jnp.float32)

        props = state.model_props
        if config.normalize:
            bias_obs, scale_obs = mean_std(obs)
            bias_out, scale_out = mean_std(target)
        else:
            bias_obs, scale_obs = props.bias_obs, props.scale_obs
            bias_out, scale_out = props.bias_out, props.scale_out
        # Box actions are normalized by the buffer's mean/std, as the original
        # (action_normalize=True). Discrete actions (no counterpart in the original)
        # stay identity: bin centres are already in [-1, 1], and the std would collapse
        # to the floor whenever the buffer holds a single action, blowing up every
        # other planned action.
        if config.normalize and not self.codec.discrete:
            bias_act, scale_act = mean_std(action)
        else:
            bias_act, scale_act = props.bias_act, props.scale_act

        # Training data is normalized here: BayesianDynamicsModel._train uses it as
        # given. (Planning passes raw obs; the model normalizes internally with props.)
        obs_n = (obs - bias_obs) / scale_obs
        act_n = (action - bias_act) / scale_act
        target_n = (target - bias_out) / scale_out
        batch_size = config.model_batch_size

        def sample(k):
            idx = jax.random.randint(k, (batch_size,), 0, size)
            return obs_n[idx], act_n[idx], target_n[idx]

        # fori_loop with a traced trip count lowers to a while_loop: one compile for
        # every buffer size. Metrics are the last step's, as logged before.
        def train_step(i, carry):
            params, opt_state, _, _ = carry
            o, a, y = sample(jax.random.fold_in(train_key, i))
            tran = OpaxTransition(
                obs=o,
                action=a,
                next_obs=y,
                reward=jnp.zeros(batch_size),
                done=jnp.zeros(batch_size),
            )
            params, opt_state, _, summary = self.model._train_step(
                tran, params, opt_state
            )
            return params, opt_state, summary.model_likelihood, summary.grad_norm

        zero = jnp.zeros((), jnp.float32)
        params, opt_state, train_nll, grad_norm = jax.lax.fori_loop(
            0, num_train_steps, train_step, (params, opt_state, zero, zero)
        )

        # Calibration once after training (it searches ~100 alphas), on a fresh sample.
        # In-sample: OPAX trains on the whole buffer, so there is no held-out split.
        val_o, val_a, val_y = sample(val_key)
        val_x = jnp.concatenate([val_o, val_a], axis=-1)
        alpha, calibration_error = self.model.model.calculate_calibration_alpha(
            params, val_x, val_y
        )
        # Sanity metric: the mean model should beat "obs does not change".
        mean_pred, _ = jnp.split(self.model.model._predict(params, val_x), 2, axis=-1)
        no_change = (jnp.zeros_like(bias_out) - bias_out) / scale_out
        if not config.pred_diff:
            no_change = (val_o * scale_obs + bias_obs - bias_out) / scale_out
        metrics = {
            "train_nll": train_nll,
            "grad_norm": grad_norm,
            "val_mse": jnp.mean(jnp.square(mean_pred.mean(axis=0) - val_y)),
            "val_mse_no_change": jnp.mean(jnp.square(no_change - val_y)),
            "alpha_mean": alpha.mean(),
            "calibration_error": calibration_error.mean(),
        }

        # Held-out dynamics error on MUE's validation set, in raw obs units: the
        # ensemble-mean predicted delta obs against the true delta obs.
        if self.val_data is not None:
            v_obs, v_act, v_delta = self.val_data[:3]
            v_x = jnp.concatenate(
                [
                    (v_obs - bias_obs) / scale_obs,
                    (self.codec.from_buffer(v_act) - bias_act) / scale_act,
                ],
                axis=-1,
            )
            v_mean, _ = jnp.split(self.model.model._predict(params, v_x), 2, axis=-1)
            v_pred = v_mean.mean(axis=0) * scale_out + bias_out
            if not config.pred_diff:
                v_pred = v_pred - v_obs
            metrics["dynamics_mae"] = jnp.mean(jnp.abs(v_pred - v_delta))

        new_props = ModelProperties(
            alpha=alpha.astype(jnp.float32),
            bias_obs=bias_obs,
            bias_act=bias_act,
            bias_out=bias_out,
            scale_obs=scale_obs,
            scale_act=scale_act,
            scale_out=scale_out,
        )

        # SAC trains in the refit model on initial states from the real buffer (raw
        # obs; the first `size` rows). Its key comes from fold_in, so the split above,
        # and with it the iCEM path, is unchanged.
        sac_state = state.sac
        if train_sac:
            sac_state, _, _ = self.sac.train(
                sac_state,
                jax.random.fold_in(key, 1),
                true_obs=obs,
                obs_size=size,
                dynamics_params=params,
                model_props=new_props,
                reset_agent=reset_agent,
            )
        new_state = state._replace(
            model_params=params, model_props=new_props, sac=sac_state
        )
        return new_state, metrics

    def save(self, agent_state: OpaxState, seed_dir: str, b: int) -> None:
        """Model parameters and normalizer/calibration for seed b, under
        seed_dir/checkpoint/opax_model/{params,props}; with SAC, also the trained
        agents (SacState.online) under seed_dir/checkpoint/opax_sac."""
        state = seed_slice(agent_state, b)
        base = os.path.join(os.path.abspath(seed_dir), "checkpoint", "opax_model")
        checkpointer = ocp.StandardCheckpointer()
        checkpointer.save(os.path.join(base, "params"), state.model_params)
        checkpointer.save(
            os.path.join(base, "props"), dataclasses.asdict(state.model_props)
        )
        if state.sac is not None:
            checkpointer.save(
                os.path.join(os.path.dirname(base), "opax_sac"), state.sac.online
            )
        checkpointer.wait_until_finished()
