"""Runs the original OPAX for test_opax_parity.py, in the original's own environment.

python original.py OUT.npz components
python original.py OUT.npz {icem,sac,random} SEED [SEED ...]
"""

import sys
from types import SimpleNamespace

import gym
import jax
import jax.numpy as jnp
import numpy as np
import spec
from gym.wrappers import RescaleAction, TimeLimit
from opax.agents.model_based.model_based_agent import ModelBasedAgent
from opax.models.environment_models.pendulum_swing_up import (
    CustomPendulumEnv,
    PendulumReward,
)
from opax.trainer.model_based.model_based_trainer import ModelBasedTrainer
from opax.utils.vec_env.env_util import make_vec_env

from opax.models.active_learning_model import ActiveLearningHUCRLModel
from opax.optimizers.dummy_policy_optimizer import BestSequences
from opax.optimizers.icem_trajectory_optimizer import ICemTO
from opax.optimizers.sac_based_optimizer import SACOptimizer
from opax.utils.replay_buffer import ReplayBuffer, Transition
from opax.utils.type_aliases import ModelProperties


def box(n):
    return gym.spaces.Box(-1, 1, (n,), np.float32)


def flat(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return np.concatenate([np.asarray(x, "f8").ravel() for x in leaves])


def make_model(seed, num_ensemble, hidden_dim, lr, beta):
    reward = PendulumReward(action_space=box(1), target_angle=0.0)
    reward.set_bounds(max_action=1.0)
    return ActiveLearningHUCRLModel(
        action_space=box(spec.ACT),
        observation_space=box(spec.OBS),
        num_ensemble=num_ensemble,
        reward_model=reward,
        features=[hidden_dim] * 2,
        pred_diff=True,
        beta=beta,
        seed=seed,
        use_log_uncertainties=True,
        use_al_uncertainties=True,
        deterministic=True,
        lr=lr,
    )


def make_buffer():
    buffer = ReplayBuffer(
        (spec.OBS,),
        (spec.ACT,),
        max_size=spec.N,
        normalize=True,
        action_normalize=True,
        learn_deltas=True,
    )
    zeros = np.zeros(spec.N)
    buffer.add(
        Transition(spec.BUFFER_OBS, spec.BUFFER_ACT, spec.BUFFER_NEXT, zeros, zeros)
    )
    return buffer


def normalizers(buffer):
    names = {"obs": "state", "act": "action", "out": "next_state"}
    stats = {k: getattr(buffer, f"{v}_normalizer") for k, v in names.items()}
    return {
        **{f"bias_{k}": s.mean for k, s in stats.items()},
        **{f"scale_{k}": s.std for k, s in stats.items()},
    }


def save_layers(out, prefix, params):
    for i in range(3):
        for kind in ("kernel", "bias"):
            out[f"{prefix}_{i}_{kind}"] = params["params"][f"Dense_{i}"][kind]


def components():
    out = {}
    model = make_model(0, spec.ENSEMBLE, spec.HIDDEN, 5e-4, spec.BETA)
    props = ModelProperties(**{k: jnp.asarray(v) for k, v in spec.MODEL_PROPS.items()})
    params = model.init_model_params
    save_layers(out, "init", params)
    out["predict"] = model.model._predict(params, spec.BATCH_X[0])

    opt_state = model.model.opt_state
    for x, y in zip(spec.BATCH_X, spec.BATCH_Y):
        params, opt_state, *_ = model.model._train_step(params, opt_state, x, y)
    save_layers(out, "trained", params)
    out["calibration_alpha"], out["calibration_error"] = (
        model.model.calculate_calibration_alpha(
            params, spec.BATCH_X[0], spec.BATCH_Y[0]
        )
    )

    # The original's own validation metrics, on fixed instead of redrawn points.
    zeros = np.zeros(spec.GRID_SIZE)
    points = Transition(spec.GRID_OBS, spec.GRID_ACT, 0 * spec.GRID_OBS, zeros, zeros)
    trainer = SimpleNamespace(
        validation_buffer=SimpleNamespace(sample=lambda rng, batch_size: points),
        validation_batch_size=spec.GRID_SIZE,
        agent=SimpleNamespace(
            is_gp=False,
            predict_next_state=lambda tran: model.predict_raw(
                parameters=params, tran=tran, model_props=props
            ),
        ),
    )
    out.update(ModelBasedTrainer.validate_model(trainer, None))

    key = jax.random.PRNGKey(3)
    for name in ("evaluate", "evaluate_for_exploration"):
        steps = [
            getattr(model, name)(
                params, o, a, key, model_props=props, sampling_idx=None
            )
            for o, a in zip(spec.PLAN_OBS, spec.PLANS)
        ]
        out[f"{name}_next_obs"] = np.stack([s[0] for s in steps])
        out[f"{name}_reward"] = np.stack([s[1] for s in steps])

    planning_dim = (spec.ACT + spec.OBS,)
    icem = ICemTO(
        horizon=spec.PLAN_HORIZON,
        action_dim=planning_dim,
        dynamics_model_list=[model],
        n_particles=4,
        **spec.ICEM,
    )
    warm = jnp.asarray(spec.WARM_START)
    icem.best_sequences = BestSequences(
        evaluation_sequences=warm[None], exploration_sequence=warm
    )
    for name, optimize in (
        ("icem_eval", icem.optimize),
        ("icem_explore", icem.optimize_for_exploration),
    ):
        out[f"{name}_plan"], out[f"{name}_value"] = optimize(
            dynamics_params=params,
            obs=jnp.asarray(spec.PLAN_OBS[:1]),
            key=jax.random.split(key, 1),
            optimizer_key=jax.random.split(jax.random.PRNGKey(5), 1),
            model_props=props,
        )

    # Consecutive exploration plans: each starts from the one before it.
    icem.best_sequences = BestSequences(
        evaluation_sequences=0 * warm[None], exploration_sequence=0 * warm
    )
    plans = []
    for i, obs in enumerate(spec.CHAIN_OBS):
        plan, _ = icem.optimize_for_exploration(
            dynamics_params=params,
            obs=jnp.asarray(obs[None]),
            key=jax.random.split(jax.random.PRNGKey(100 + i), 1),
            optimizer_key=jax.random.split(jax.random.PRNGKey(200 + i), 1),
            model_props=props,
        )
        plans.append(plan[0])
    out["icem_consecutive_plans"] = np.stack(plans)

    # What the first rollout plans with, before any data.
    untrained = make_model(0, 2, 8, 5e-4, spec.BETA)
    empty = ReplayBuffer((spec.OBS,), (spec.ACT,), max_size=10, learn_deltas=True)
    untrained.set_transforms(**normalizers(empty))
    out["untrained_props"] = np.concatenate(
        [
            np.broadcast_to(getattr(untrained.model_props, k), np.shape(v)).ravel()
            for k, v in sorted(spec.MODEL_PROPS.items())
        ]
    )

    buffer = make_buffer()
    out.update({f"normalizer_{k}": v for k, v in normalizers(buffer).items()})
    sac = SACOptimizer(
        action_dim=planning_dim,
        dynamics_model_list=[model],
        horizon=4,
        simulated_buffer_size=5000,
        **spec.SAC_OPTIMIZER,
    )
    out["sac_init_actor"] = flat(sac.optimizer_state.agent_train_state.actor_params)
    for i, reset in enumerate((True, False)):
        sac.train(
            rng=jax.random.PRNGKey(7 + i),
            buffer=buffer,
            dynamics_params=params,
            model_props=props,
            reset_agent=reset,
        )
        online = sac.optimizer_state.agent_train_state
        target = sac.target_optimizer_state.agent_train_state
        out[f"sac_train{i}_actor"] = flat(online.actor_params)
        out[f"sac_train{i}_critic"] = flat(online.critic_params)
        out[f"sac_train{i}_alpha"] = flat(online.alpha_params)
        out[f"sac_train{i}_target_actor"] = flat(target.actor_params)
    obs = jnp.asarray(spec.PLAN_OBS)
    out["sac_action_eval"] = sac.get_action_for_eval(obs, key, 0)
    out["sac_action_explore"] = sac.get_action_for_exploration(obs, key)

    for reset_model in (True, False):
        start, initial, last, clean = second_update_start(buffer, reset_model)
        out[f"restart_{reset_model}"] = np.array(
            [np.array_equal(start, initial), np.array_equal(start, last), clean]
        )
    return out


def second_update_start(buffer, reset_model):
    """Parameters the second model update starts from, seen by making it a no-op."""
    model = make_model(0, 2, 8, 5e-4, spec.BETA)
    agent = make_agent(model, "icem", reset_model=reset_model, max_train_steps=5)
    initial = flat(model.init_model_params)
    agent.train_step(jax.random.PRNGKey(0), buffer, validate=True, log_results=False)
    last = flat(model.model_params)
    assert not np.array_equal(initial, last)
    agent.step = lambda carry, ins: (carry, [jnp.zeros(())])
    agent.train_step(jax.random.PRNGKey(1), buffer, validate=True, log_results=False)
    clean = np.array_equal(
        flat(model.model_opt_state), flat(model.init_model_opt_state)
    )
    return flat(model.model_params), initial, last, clean


def make_agent(model, planner, reset_model=True, max_train_steps=spec.MAX_MODEL_STEPS):
    if planner == "sac":
        planner_kwargs = {
            "policy_optimizer_name": "SacOpt",
            "optimizer_kwargs": spec.LOOP_SAC,
            "horizon": spec.LOOP_SAC_HORIZON,
            "reset_optimizer_params_for": spec.LOOP_SAC_RESETS,
        }
    else:
        planner_kwargs = {
            "policy_optimizer_name": "iCemTO",
            "optimizer_kwargs": spec.LOOP_ICEM,
            "horizon": spec.LOOP_HORIZON,
            "n_particles": spec.LOOP_PARTICLES,
        }
    return ModelBasedAgent(
        train_steps=max_train_steps,
        batch_size=spec.MODEL_BATCH,
        max_train_steps=max_train_steps,
        num_epochs=spec.MODEL_EPOCHS,
        action_space=box(spec.ACT),
        observation_space=box(spec.OBS),
        dynamics_model=model,
        reset_model=reset_model,
        **planner_kwargs,
    )


class RecordingTrainer(ModelBasedTrainer):
    """The original training loop; its two logging hooks record our metrics instead."""

    def eval_policy(self, step=0, rng=None):
        return {"reward_task_0": 0.0}

    def save_agent(self, step=0, agent_name=None):
        pass

    def validate_model(self, rng):
        self.curve = getattr(self, "curve", [])
        if self.buffer.size > 0:  # train() also validates once before any data
            model = self.agent.dynamics_model
            plan = np.concatenate([spec.GRID_ACT, np.zeros_like(spec.GRID_OBS)], 1)
            predicted = jax.vmap(
                lambda o, a: model.predict_with_uncertainty(
                    model.model_params, o, a, None, model_props=model.model_props
                )
            )(spec.GRID_OBS, plan)
            visited = self.buffer.obs[: self.buffer.size]
            self.curve.append(spec.loop_metrics(visited, *predicted))
        return {}


def closed_loop(planner, seed):
    np.random.seed(seed)
    env = make_vec_env(
        env_id=CustomPendulumEnv,
        wrapper_class=lambda e: RescaleAction(
            TimeLimit(e, max_episode_steps=200), min_action=-1, max_action=1
        ),
        n_envs=1,
        seed=seed,
    )
    env.action_space.seed(seed)
    trainer = RecordingTrainer(
        agent=make_agent(make_model(seed, **spec.MODEL), planner),
        env=env,
        buffer_size=spec.UPDATES * spec.ROLLOUT_STEPS,
        total_train_steps=spec.UPDATES * spec.ROLLOUT_STEPS,
        rollout_steps=spec.ROLLOUT_STEPS,
        exploration_steps=0,
        train_freq=1,
        eval_freq=1,
        eval_episodes=1,
        use_wandb=False,
        validate=True,
        normalize=True,
        action_normalize=True,
        learn_deltas=True,
        uniform_exploration=planner == "random",
        seed=seed,
    )
    trainer.train()
    return np.array(trainer.curve)


if __name__ == "__main__":
    path, mode, *seeds = sys.argv[1:]
    if mode == "components":
        result = components()
    else:
        result = {seed: closed_loop(mode, int(seed)) for seed in seeds}
    np.savez(path, **{k: np.asarray(v) for k, v in result.items()})
