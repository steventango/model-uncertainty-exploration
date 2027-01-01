"""Our OPAX against the original implementation (experiments use it as a baseline).

The original needs its own old JAX, so it runs in a subprocess (opax_parity/original.py).
Set OPAX_ORIGINAL to a checkout holding `opax/` and a `.venv`; without it, all skip.

- Components: same weights, data and keys through both, compared number by number.
- Closed loop (slow, about 8 min per planner): both training loops explore Pendulum from the same
  start. Seeds draw different random numbers, so averages are compared.
"""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnax.environments.classic_control.pendulum import EnvState, Pendulum
from opax_parity import spec
from scipy import stats

pytest.importorskip("opax.models.active_learning_model")

import main
from agents import OpaxAgent
from config import OpaxConfig, OpaxSACConfig
from environments import make_state_reconstruction_wrapper
from opax.optimizers.dummy_policy_optimizer import BestSequences
from opax.optimizers.icem_trajectory_optimizer import ICemTO
from opax.optimizers.sac_based_optimizer import SACOptimizer
from opax.utils.type_aliases import ModelProperties

ORIGINAL = Path(
    os.environ.get("OPAX_ORIGINAL", "~/Desktop/Dossier/opax-original")
).expanduser()
PYTHON = ORIGINAL / ".venv" / "bin" / "python"
SCRIPT = Path(__file__).parent / "opax_parity" / "original.py"

pytestmark = pytest.mark.skipif(
    not PYTHON.exists(), reason="set OPAX_ORIGINAL to the original OPAX checkout"
)


def run_original(path, *args):
    env = {
        **os.environ,
        "PYTHONPATH": str(ORIGINAL / "opax"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "JAX_PLATFORMS": "cpu",
        "WANDB_MODE": "disabled",
    }
    # main.main sets flags for our JAX; the original's aborts on those it doesn't know.
    env.pop("XLA_FLAGS", None)
    done = subprocess.run(
        [PYTHON, SCRIPT, path, *args],
        env=env,
        cwd=path.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    with np.load(path) as f:
        return dict(f)


def flat(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return np.concatenate([np.asarray(x, "f8").ravel() for x in leaves])


def make_agent(config, env=None):
    base, params = gymnax.make("Pendulum-v1")
    env = make_state_reconstruction_wrapper(env or base, "Pendulum-v1")
    batched = jax.tree.map(lambda x: jnp.broadcast_to(x, (1, *jnp.shape(x))), params)
    return OpaxAgent(config, env, batched, spec.OBS, []), env, params


# ---------------------------------------------------------------- components

# name -> relative tolerance (of the largest original value). Training accumulates
# float32 rounding, hence the looser bounds after it.
COMPONENTS = {
    "predict": 1e-4,
    "trained_params": 1e-3,
    "calibration_alpha": 1e-3,
    "calibration_error": 1e-3,
    "evaluate_next_obs": 1e-4,
    "evaluate_reward": 1e-4,
    "evaluate_for_exploration_next_obs": 1e-4,
    "evaluate_for_exploration_reward": 1e-4,
    "icem_eval_plan": 1e-3,
    "icem_eval_value": 1e-3,
    "icem_explore_plan": 1e-3,
    "icem_explore_value": 1e-3,
    "icem_consecutive_plans": 1e-3,
    "untrained_props": 1e-6,
    "validation_al_std": 1e-4,
    "validation_eps_std_mean": 1e-4,
    "validation_eps_std_max": 1e-4,
    "validation_eps_std_std": 1e-4,
    "max_info_gain": 1e-4,
    "mean_info_gain": 1e-4,
    **{f"normalizer_bias_{k}": 1e-5 for k in ("obs", "act", "out")},
    **{f"normalizer_scale_{k}": 1e-5 for k in ("obs", "act", "out")},
    "sac_init_actor": 1e-6,
    **{
        f"sac_train{i}_{k}": 1e-2
        for i in (0, 1)
        for k in ("actor", "critic", "alpha", "target_actor")
    },
    "sac_action_eval": 2e-2,
    "sac_action_explore": 2e-2,
}


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    path = tmp_path_factory.mktemp("opax_original") / "components.npz"
    return run_original(path, "components")


@pytest.fixture(scope="module")
def ours(original):
    # The original's JAX draws random numbers the old way.
    before = jax.config.jax_threefry_partitionable
    jax.config.update("jax_threefry_partitionable", False)
    yield our_components(original)
    jax.config.update("jax_threefry_partitionable", before)


def load_params(template, saved, prefix):
    """The original's Dense_0..2 weights in our network's layout."""

    def leaf(path, x):
        name = jax.tree_util.keystr(path)
        layer = 2 if "out" in name else int("[1]" in name.split("blocks")[1])
        kind = "kernel" if "kernel" in name else "bias"
        value = saved[f"{prefix}_{layer}_{kind}"]
        assert value.shape == x.shape, name
        return jnp.asarray(value)

    return jax.tree_util.tree_map_with_path(leaf, template)


def our_components(saved):
    out = {}
    config = OpaxConfig(
        num_ensembles=spec.ENSEMBLE,
        hidden_dim=spec.HIDDEN,
        beta=spec.BETA,
        max_model_train_steps=2,
    )
    agent, _, _ = make_agent(config)
    model = agent.model
    template = model.init_params(jax.random.key(0))
    params = load_params(template, saved, "init")
    out["predict"] = model.model._predict(params, spec.BATCH_X[0])

    opt_state = model.init_opt_state(params)
    for x, y in zip(spec.BATCH_X, spec.BATCH_Y, strict=True):
        params, opt_state, *_ = model.model._train_step(params, opt_state, x, y)
    out["trained_params"] = flat(params)
    # Continue from the original's result, so later checks do not inherit rounding.
    params = load_params(template, saved, "trained")
    saved["trained_params"] = flat(params)
    out["calibration_alpha"], out["calibration_error"] = (
        model.model.calculate_calibration_alpha(
            params, spec.BATCH_X[0], spec.BATCH_Y[0]
        )
    )

    props = ModelProperties(**{k: jnp.asarray(v) for k, v in spec.MODEL_PROPS.items()})
    # Actions in the buffer layout: torques in [-2, 2].
    agent.uncertainty_points = (jnp.asarray(spec.GRID_OBS), 2 * spec.GRID_ACT)
    out.update(agent.uncertainty_metrics(params, props))

    key = jax.random.PRNGKey(3)
    for name in ("evaluate", "evaluate_for_exploration"):
        steps = [
            getattr(model, name)(
                params, o, a, key, model_props=props, sampling_idx=None
            )
            for o, a in zip(spec.PLAN_OBS, spec.PLANS, strict=True)
        ]
        out[f"{name}_next_obs"] = np.stack([s[0] for s in steps])
        out[f"{name}_reward"] = np.stack([s[1] for s in steps])
    # Known difference, evaluation planning only: the original's reward model charges
    # 0.001 * action^2 on the action in [-1, 1], ours on the real torque in [-2, 2], as
    # the environment does (in both codebases).
    action = spec.PLANS[:, 0]
    out["evaluate_reward"] = out["evaluate_reward"] + 0.001 * (2**2 - 1) * action**2

    planning_dim = (spec.ACT + spec.OBS,)
    icem = ICemTO(
        horizon=spec.PLAN_HORIZON,
        action_dim=planning_dim,
        dynamics_model_list=[model],
        n_particles=4,
        **spec.ICEM,
    )
    warm = jnp.asarray(spec.WARM_START)
    for name, optimize in (
        ("icem_eval", icem.optimize),
        ("icem_explore", icem.optimize_for_exploration),
    ):
        out[f"{name}_plan"], out[f"{name}_value"], _ = optimize(
            dynamics_params=params,
            obs=jnp.asarray(spec.PLAN_OBS[:1]),
            best_sequences=BestSequences(
                evaluation_sequences=warm[None], exploration_sequence=warm
            ),
            key=jax.random.split(key, 1),
            optimizer_key=jax.random.split(jax.random.PRNGKey(5), 1),
            model_props=props,
        )

    chain = BestSequences(
        evaluation_sequences=0 * warm[None], exploration_sequence=0 * warm
    )
    plans = []
    for i, obs in enumerate(spec.CHAIN_OBS):
        plan, _, chain = icem.optimize_for_exploration(
            dynamics_params=params,
            obs=jnp.asarray(obs[None]),
            best_sequences=chain,
            key=jax.random.split(jax.random.PRNGKey(100 + i), 1),
            optimizer_key=jax.random.split(jax.random.PRNGKey(200 + i), 1),
            model_props=props,
        )
        plans.append(plan[0])
    out["icem_consecutive_plans"] = np.stack(plans)

    untrained = agent.initialize_model(jax.random.key(0)).model_props
    out["untrained_props"] = np.concatenate(
        [np.ravel(getattr(untrained, k)) for k in sorted(spec.MODEL_PROPS)]
    )

    # The normalizer our agent computes itself; its buffer holds torques in [-2, 2].
    state, _ = agent._update_one(
        agent.initialize_model(jax.random.key(0)),
        jnp.asarray(spec.BUFFER_OBS),
        jnp.asarray(2 * spec.BUFFER_ACT),
        jnp.asarray(spec.BUFFER_NEXT),
        jnp.asarray(spec.N),
        jnp.asarray(2),
        jax.random.key(1),
    )
    for name in ("obs", "act", "out"):
        for stat in ("bias", "scale"):
            value = getattr(state.model_props, f"{stat}_{name}")
            out[f"normalizer_{stat}_{name}"] = value

    sac = SACOptimizer(
        action_dim=planning_dim,
        dynamics_model_list=[model],
        horizon=4,
        simulated_buffer_size=5000,
        use_bugged_rng=True,  # the original's behaviour
        **spec.SAC_OPTIMIZER,
    )
    sac_state = sac.init_state(jax.random.key(0))
    out["sac_init_actor"] = flat(sac_state.online.agent_train_state.actor_params)
    for i, reset in enumerate((True, False)):
        sac_state, _, _ = sac.train(
            sac_state,
            jax.random.PRNGKey(7 + i),
            true_obs=jnp.asarray(spec.BUFFER_OBS),
            obs_size=spec.N,
            dynamics_params=params,
            model_props=props,
            reset_agent=reset,
        )
        online = sac_state.online.agent_train_state
        target = sac_state.target.agent_train_state
        out[f"sac_train{i}_actor"] = flat(online.actor_params)
        out[f"sac_train{i}_critic"] = flat(online.critic_params)
        out[f"sac_train{i}_alpha"] = flat(online.alpha_params)
        out[f"sac_train{i}_target_actor"] = flat(target.actor_params)
    obs = jnp.asarray(spec.PLAN_OBS)
    out["sac_action_eval"] = sac.get_action_for_eval(sac_state, obs, key, 0)
    out["sac_action_explore"] = sac.get_action_for_exploration(sac_state, obs, key)
    return out


@pytest.mark.parametrize("name", COMPONENTS)
def test_component_matches_original(name, original, ours):
    expected = original[name].astype("f8")
    actual = np.asarray(ours[name], "f8").reshape(expected.shape)
    atol = COMPONENTS[name] * np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_original_model_reset(original):
    """The original behaviour that test_opax_model_reset.py holds our agent to."""
    # [starts at initial params, starts at last params, optimizer state cleared]
    np.testing.assert_array_equal(original["restart_True"], [True, False, True])
    np.testing.assert_array_equal(original["restart_False"], [False, True, True])


# --------------------------------------------------------------- closed loop


class HangingPendulum(Pendulum):
    """Starts every episode hanging still, as the original's CustomPendulumEnv."""

    def reset_env(self, key, params):
        zero = jnp.array(0.0)
        state = EnvState(theta=jnp.array(jnp.pi), theta_dot=zero, last_u=zero, time=0)
        return self.get_obs(state), state


def our_closed_loop(planner, monkeypatch):
    """main.run_online, all seeds at once -> (seeds, updates, metrics)."""
    sac = spec.LOOP_SAC["sac_kwargs"]
    config = OpaxConfig(
        planner=planner,
        num_ensembles=spec.MODEL["num_ensemble"],
        hidden_dim=spec.MODEL["hidden_dim"],
        model_lr=spec.MODEL["lr"],
        beta=spec.MODEL["beta"],
        model_epochs=spec.MODEL_EPOCHS,
        model_batch_size=spec.MODEL_BATCH,
        max_model_train_steps=spec.MAX_MODEL_STEPS,
        horizon=spec.LOOP_HORIZON,
        n_particles=spec.LOOP_PARTICLES,
        **spec.LOOP_ICEM,
        sac=OpaxSACConfig(
            use_bugged_rng=True,  # the original's behaviour
            horizon=spec.LOOP_SAC_HORIZON,
            reset_optimizer_params_for=spec.LOOP_SAC_RESETS,
            steps_per_model_update=spec.LOOP_SAC["train_steps_per_model_update"],
            initial_states_per_update=spec.LOOP_SAC["transitions_per_update"],
            reset_actor_params=spec.LOOP_SAC["reset_actor_params"],
            normalize=spec.LOOP_SAC["normalize"],
            **{k: tuple(v) if isinstance(v, list) else v for k, v in sac.items()},
        ),
    )
    agent, env, params = make_agent(config, HangingPendulum())
    plan = jnp.concatenate([spec.GRID_ACT, jnp.zeros_like(spec.GRID_OBS)], 1)

    @jax.jit
    @jax.vmap
    def predict(model_params, props):
        return jax.vmap(
            lambda o, a: agent.model.predict_with_uncertainty(
                model_params, o, a, None, model_props=props
            )
        )(spec.GRID_OBS, plan)

    curve, update = [], agent.update

    def recording_update(state, experience, key):
        state = update(state, experience, key)
        predicted = predict(state.model_params, state.model_props)
        visited = np.asarray(experience.buffer.obs[:, : experience.size])
        curve.append(
            [
                spec.loop_metrics(visited[s], *(x[s] for x in predicted))
                for s in range(spec.NUM_SEEDS)
            ]
        )
        return state

    agent.update = recording_update
    monkeypatch.setattr(main, "log_eval", lambda *args: None)
    steps = spec.UPDATES * spec.ROLLOUT_STEPS
    rollout = {
        "NUM_ENVS": 1,
        "NUM_STEPS": spec.ROLLOUT_STEPS,
        "DATASET_SIZE": steps,
        "NORMALIZE_OBS": False,
    }
    batch = (spec.NUM_SEEDS,)
    main.run_online(
        agent,
        main._wrap_env(env, discrete=False),
        jax.tree.map(lambda x: jnp.broadcast_to(x, (*batch, *jnp.shape(x))), params),
        rollout,
        rollout,
        [],
        jax.vmap(jax.random.key)(jnp.arange(spec.NUM_SEEDS)),
        spec.UPDATES,
        steps,
        eval_every=steps,
    )
    return np.array(curve).transpose(1, 0, 2)


def original_closed_loop(planner, folder, workers=4):
    chunks = np.array_split([str(s) for s in range(spec.NUM_SEEDS)], workers)
    with ThreadPoolExecutor(workers) as pool:
        parts = pool.map(
            lambda c: run_original(folder / f"{planner}_{c[0]}.npz", planner, *c),
            chunks,
        )
        runs = {k: v for part in parts for k, v in part.items()}
    return np.stack([runs[str(s)] for s in range(spec.NUM_SEEDS)])


@pytest.fixture(scope="module")
def random_actions(tmp_path_factory):
    return original_closed_loop("random", tmp_path_factory.mktemp("opax_random"))


@pytest.mark.slow
@pytest.mark.parametrize("planner", ["icem", "sac"])
def test_closed_loop_matches_original(planner, random_actions, tmp_path, monkeypatch):
    """Equivalence, not "no significant difference": the 90% confidence interval of
    ours - original must lie within half the original's lead over random actions."""
    theirs = original_closed_loop(planner, tmp_path)
    ours = our_closed_loop(planner, monkeypatch)
    if folder := os.environ.get("OPAX_PARITY_SAVE"):
        path = Path(folder) / f"{planner}.npz"
        np.savez(path, original=theirs, ours=ours, random=random_actions)

    failures = []
    for i, name in enumerate(("coverage", "dynamics_mae")):
        # One number per seed: the average over all updates.
        a, b, r = (x[..., i].mean(1) for x in (ours, theirs, random_actions))
        margin = abs(b.mean() - r.mean()) / 2
        ci = stats.ttest_ind(a, b, equal_var=False).confidence_interval(0.90)
        line = (
            f"{planner} {name}: ours {a.mean():.4f}, original {b.mean():.4f}, random "
            f"{r.mean():.4f}; difference in [{ci.low:.4f}, {ci.high:.4f}], "
            f"allowed +-{margin:.4f}"
        )
        print(line)
        if not (-margin < ci.low and ci.high < margin):
            failures.append(line)
    assert not failures, "\n".join(failures)
