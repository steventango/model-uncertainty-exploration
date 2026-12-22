import dataclasses
import json
import os
import time
from datetime import datetime

import gymnax
import jax
import jax.numpy as jnp
import tyro
from flax import nnx
from gymnax.environments import spaces

import evaluation
import plotting
import validation
from agents import Experience, ModelBasedAgent, ModelFreeAgent
from agents.mbpo import MBPOAgent
from agents.tdmpc2 import TDMPC2Agent
from batching import seed_slice, vsplit
from config import Args, model_config_dict, ppo_config_dict
from data import collate_rollout
from environments import (
    BRAX_BACKENDS,
    BRAX_ENVS,
    has_state_reconstruction_wrapper,
    make_state_reconstruction_wrapper,
)
from environments.bsuite.deep_sea import DeepSea
from environments.d4rl_remote import D4RL_ENVS, make_d4rl_env
from environments.gymnasium_mjx import GYMNASIUM_MJX_ENVS, make_gymnasium_mjx_env
from logger import ExperimentLogger, log_eval, log_time
from model_env import ModelEnvironment
from models.base import head_out_features
from offline_data import (
    AREA_INDEX,
    load_d4rl_transitions,
    load_minari_transitions,
    load_offline_transitions,
)
from plant_env import PlantEnv, PlantEnvParams
from ppo import make_rollout
from wrappers import (
    BraxGymnaxWrapper,
    ClipAction,
    LogWrapper,
    VecEnv,
)


def _wrap_env(env, discrete):
    wrapped = LogWrapper(env)
    if not discrete:
        wrapped = ClipAction(wrapped)
    return VecEnv(wrapped)


def run_online(
    agent,
    env,
    env_params,
    rollout_config,
    eval_config,
    loggers,
    seed_keys,
    num_rollouts,
    max_steps,
    eval_every,
    checkpoint_every=None,
    seed_dirs=(),
    offline=None,
    eval_first_episode=False,
):
    """Each iteration: act in the real env, add to the buffer, update the agent.

    ``offline`` (unbatched :class:`ppo.Transition`, ``(N, ...)``) jumpstarts the
    run: it fills the first N buffer rows of every seed and the agent updates on
    it before the first rollout, so the step-0 eval scores the jumpstarted policy.
    Online data is appended after it; logging steps count real-env steps only.
    """
    key, init_key, reset_key, runner_key = vsplit(seed_keys, 4)
    reset_rng = vsplit(reset_key, rollout_config["NUM_ENVS"]).T  # (B, NUM_ENVS)
    obsv, env_state = jax.vmap(env.reset)(reset_rng, env_params)
    agent_state = agent.init(init_key)

    if agent.on_policy and rollout_config["NORMALIZE_OBS"]:

        @nnx.jit
        @nnx.vmap
        def _init_obs_stats(train_state, obs):
            normalize_vec_obs = train_state[2]
            normalize_vec_obs.train()
            normalize_vec_obs(obs)
            normalize_vec_obs.eval()

        _init_obs_stats(agent.explore_policy(agent_state), obsv)

    def rollout(runner_state, params):
        return make_rollout(rollout_config, env, params, training=agent.on_policy)(
            runner_state
        )

    _rollout = nnx.jit(nnx.vmap(rollout))
    runner_state = (env_state, obsv, runner_key)

    sample = nnx.eval_shape(
        lambda policy: jax.vmap(collate_rollout)(
            _rollout((policy, *runner_state), env_params)[1]
        ),
        agent.explore_policy(agent_state),
    )
    buffer = jax.tree_util.tree_map(
        lambda x: jnp.zeros(
            (x.shape[0], rollout_config["DATASET_SIZE"]) + x.shape[2:], dtype=x.dtype
        ),
        sample,
    )
    size = 0  # real-env steps; buffer rows [offset, offset + size) are online data
    offset = 0 if offline is None else offline.obs.shape[0]

    @jax.jit
    def append(buffer, batch, ptr):
        def append_one(old, new):
            return jax.lax.dynamic_update_slice_in_dim(old, new, ptr, axis=0)

        return jax.tree_util.tree_map(jax.vmap(append_one), buffer, batch)

    if offline is not None:
        buffer = prefill(buffer, offline)
        key, update_key = vsplit(key)
        agent_state = agent.update(
            agent_state, Experience(buffer, offset, None, 0, 0), update_key
        )
    # With a jumpstart, update 0 was on the offline data alone.
    first_rollout_index = int(offline is not None)

    batched_eval = evaluation.make_batched_evaluate_policy(
        eval_config, env, first_episode=eval_first_episode
    )
    key, eval_keys = vsplit(key)
    log_eval(
        loggers, batched_eval, agent.eval_policy(agent_state), env_params, eval_keys, 0
    )
    eval_policy = agent.eval_policy(agent_state)

    for rollout in range(num_rollouts):
        t0 = time.perf_counter()
        (_, *runner_state), traj_batch = _rollout(
            (agent.explore_policy(agent_state), *runner_state), env_params
        )
        jax.block_until_ready(traj_batch)
        rollout_s = time.perf_counter() - t0

        collated = jax.vmap(collate_rollout)(traj_batch)  # (B, T*E, ...)
        buffer = append(buffer, collated, jnp.asarray(offset + size))
        for b, logger in enumerate(loggers):
            logger.log_dataset(seed_slice(collated, b), size)
        prev_size, size = size, size + collated.obs.shape[1]
        for logger in loggers:
            logger.log_scalar("time/rollout_s", rollout_s, size)
        # Eval points inside this rollout: the policy has not been updated yet.
        first = (prev_size // eval_every + 1) * eval_every
        for step in range(first, size, eval_every):
            key, eval_keys = vsplit(key)
            log_eval(loggers, batched_eval, eval_policy, env_params, eval_keys, step)

        key, update_key = vsplit(key)
        agent_state = agent.update(
            agent_state,
            Experience(
                buffer,
                offset + size,
                traj_batch,
                first_rollout_index + rollout,
                size,
            ),
            update_key,
        )
        eval_policy = agent.eval_policy(agent_state)

        if (
            checkpoint_every
            and size // checkpoint_every > prev_size // checkpoint_every
        ):
            for b, seed_dir in enumerate(seed_dirs):
                agent.save(agent_state, os.path.join(seed_dir, f"step_{size}"), b)

        if size % eval_every == 0 or rollout == num_rollouts - 1:
            key, eval_keys = vsplit(key)
            t0 = time.perf_counter()
            log_eval(loggers, batched_eval, eval_policy, env_params, eval_keys, size)
            log_time(loggers, "time/eval_s", t0, size)

    # Grid points past the last rollout: the policy has not changed since.
    first = (size // eval_every + 1) * eval_every
    for step in range(first, max_steps + 1, eval_every):
        key, eval_keys = vsplit(key)
        log_eval(loggers, batched_eval, eval_policy, env_params, eval_keys, step)

    return agent_state, size


def prefill(buffer, offline):
    """Write ``offline`` (N, ...) into rows [0, N) of every seed's buffer (B, M, ...).

    Fields an online rollout adds but a dataset lacks (values, log-probs, episode
    stats) stay zero; the model, RND and reset weights read only the ones set here.
    """
    fields = (
        "obs",
        "action",
        "reward",
        "terminated",
        "truncated",
        "raw_obs",
        "raw_action",
        "raw_reward",
    )
    n = offline.obs.shape[0]
    if n > buffer.obs.shape[1]:
        raise ValueError(
            f"offline dataset ({n}) exceeds buffer ({buffer.obs.shape[1]})"
        )

    def fill(buf, data):
        return buf.at[:, :n].set(data.astype(buf.dtype).reshape(n, *buf.shape[2:]))

    info = dict(buffer.info)
    info["final_observation"] = fill(
        info["final_observation"], offline.info["final_observation"]
    )
    return buffer._replace(
        info=info, **{f: fill(getattr(buffer, f), getattr(offline, f)) for f in fields}
    )


def run_offline(agent, buffer, loggers, seed_keys, env, env_params, seed_dir, args):
    """One update on the fixed dataset, then plot seed 0."""
    key, init_key = vsplit(seed_keys)
    agent_state = agent.init(init_key)
    size = buffer.obs.shape[1]
    key, update_key = vsplit(key)
    agent_state = agent.update(
        agent_state, Experience(buffer, size, None, 0, size), update_key
    )

    key, eval_keys = vsplit(key)
    single_env_params = seed_slice(env_params, 0)
    t0 = time.perf_counter()
    plotting.plot_offline_visualization(
        agent_state.models,
        agent_state.explore,
        agent_state.eval,
        agent.model_env,
        agent.ppo_config,
        single_env_params.max_steps_in_episode,
        rng=eval_keys[0],
        dataset=seed_slice(buffer, 0),
        env_params=single_env_params,
        j=0,
        run_dir=seed_dir,
        explore_bonus=args.explore_bonus,
        reward_fn=env.compute_reward,
    )
    log_time(loggers, "time/eval_s", t0, size)
    return agent_state, size


def make_oracle_step(env, env_name):
    """(key, ModelEnvState, action, env_params) -> the true next obs, for
    --oracle-dynamics."""
    import model_eval

    mujoco = model_eval.make_true_step(env, env_name, batched=False)
    if mujoco is not None:
        return lambda key, state, action, env_params: mujoco(state.obs, action)[0]

    def classic(key, state, action, env_params):
        s = env.get_state(state.obs, state.last_action, state.time, params=env_params)
        return env.step_env(key, s, action, env_params)[0]

    return classic


def main(args: Args):
    B = args.num_seeds
    seeds = args.seed + jnp.arange(B)
    seed_keys = jax.vmap(jax.random.key)(seeds)

    if args.offline:
        print(f"Loading offline dataset: {args.dataset}")
        all_transitions, action_space, observation_space, _ = load_offline_transitions(
            args.dataset
        )
        action_dim = action_space.shape[0]
        act_dim = None  # continuous action — no one-hot encoding
        N = all_transitions.obs.shape[0]
        print(f"  N={N} | action_dim={action_dim}")

        env = PlantEnv(action_dim)
        single_env_params = PlantEnvParams(
            area_min=float(observation_space.low[AREA_INDEX]),
            area_max=float(observation_space.high[AREA_INDEX]),
            act_low=jnp.asarray(action_space.low, dtype=jnp.float32),
            act_high=jnp.asarray(action_space.high, dtype=jnp.float32),
            max_steps_in_episode=14,
        )

        buffer = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x[None], (B,) + x.shape).copy(),
            all_transitions,
        )

        obs_dim = 1
        in_features = obs_dim + action_dim
        head = getattr(args.model, "head", "deterministic")
        out_features = head_out_features(head, obs_dim, False)
        predict_reward_terminated = False
        oracle_reward_terminated = True
        discrete = False

        model_minibatch_size = min(N, 256)
        # Single source of truth for the dataset buffer size; the RBF feature
        # bank places one center per stored datapoint, so NUM_FEATURES (rbf) is
        # derived from this same value (see model_config_dict).
        dataset_size = N
        log_prefix = f"plant_{args.dataset.replace('/', '_')}"
        hparams_run = {"num_rollouts": 1, "N_train": N, "action_dim": action_dim}
        val_data = None
        debug = False
        discrete_obs = False

    else:
        # Brax and Gymnasium-on-MJX envs share one path: physics state not
        # reconstructible from obs, validation data from rollout transitions.
        is_brax = (
            args.env in BRAX_ENVS
            or args.env in GYMNASIUM_MJX_ENVS
            or args.env in D4RL_ENVS
        )
        if args.env in BRAX_ENVS:
            backend = BRAX_BACKENDS.get(args.env, "positional")
            base_env = BraxGymnaxWrapper(args.env, backend=backend)
            single_env_params = base_env.default_params
        elif args.env in GYMNASIUM_MJX_ENVS or args.env in D4RL_ENVS:
            base_env = (
                make_gymnasium_mjx_env(args.env)
                if args.env in GYMNASIUM_MJX_ENVS
                else make_d4rl_env(args.env)
            )
            if args.oracle_dynamics and args.env in D4RL_ENVS:
                # MBPO's exact true dynamics branch from the recorded state
                base_env.record_sim = True
            single_env_params = base_env.default_params
            if has_state_reconstruction_wrapper(args.env):
                # Expose the oracle obs_to_reward_terminated to the model env.
                base_env = make_state_reconstruction_wrapper(base_env, args.env)
        elif args.env.startswith("DeepSea-"):
            base_env = DeepSea(int(args.env.split("-")[1]))
            single_env_params = base_env.default_params
        else:
            base_env, single_env_params = gymnax.make(args.env)

        if is_brax:
            predict_reward_terminated = args.predict_reward_terminated or not hasattr(
                base_env, "obs_to_reward_terminated"
            )
        else:
            predict_reward_terminated = args.predict_reward_terminated
        oracle_reward_terminated = not predict_reward_terminated
        # The state-reconstruction wrapper is only needed when the model env uses the
        # oracle for reward/termination (ModelEnvironment.get_state is its sole caller,
        # gated on oracle_reward_terminated). Skip it when --predict_reward_terminated is
        # set so envs without a registered wrapper don't hit the wrapper's ValueError.
        if (
            not predict_reward_terminated
            and not hasattr(base_env, "obs_to_reward_terminated")
            and not hasattr(base_env, "get_state")
        ):
            base_env = make_state_reconstruction_wrapper(base_env, args.env)
        action_space = base_env.action_space(single_env_params)
        discrete = isinstance(action_space, spaces.Discrete)
        action_dim = action_space.n if discrete else action_space.shape[0]
        act_dim = action_space.n if discrete else None
        obs_space = base_env.observation_space(single_env_params)
        discrete_obs = isinstance(obs_space, spaces.Discrete)
        head = getattr(args.model, "head", "deterministic")
        if not args.model_free:
            if discrete_obs and head != "categorical":
                raise ValueError(
                    f"{args.env} has Discrete observations; model-based agents "
                    "need --model.head categorical (or use --model-free)."
                )
            if head == "categorical" and not discrete_obs:
                raise ValueError(
                    "--model.head categorical needs a Discrete observation space"
                )
        env = _wrap_env(base_env, discrete)

        if is_brax:
            val_data = validation.generate_brax_validation_data(
                base_env, single_env_params
            )
        elif args.env.startswith("DeepSea-"):
            val_data = None
        else:
            val_data = validation.generate_validation_data(
                base_env, single_env_params, args.env
            )

        obs_dim = obs_space.n if discrete_obs else obs_space.shape[0]
        in_features = obs_dim + action_dim
        out_features = head_out_features(head, obs_dim, predict_reward_terminated)

        # Real-env steps between re-plans: one episode by default, 1 to re-plan
        # after every real step.
        rollout_steps = args.steps_per_rollout or single_env_params.max_steps_in_episode
        eval_every = args.eval_every or rollout_steps
        # Tied to episode length so plan-every-step does not shrink it to 1.
        model_minibatch_size = single_env_params.max_steps_in_episode
        max_steps = args.max_steps or (100_000 if is_brax else 1000)
        num_rollouts = max_steps // rollout_steps
        total_timesteps = num_rollouts * rollout_steps
        # Cap the rolling dataset buffer; the RBF feature bank places one center
        # per stored datapoint, so NUM_FEATURES (rbf) is derived from this same
        # value (see model_config_dict) to keep the two in lockstep.
        dataset_size = (
            min(10000, total_timesteps) if args.model.name == "blr" else total_timesteps
        )
        offline = None
        hparams_offline = {}
        if args.offline_dataset is not None:
            print(f"Loading offline dataset: {args.offline_dataset}")
            dataset = args.offline_dataset
            if dataset.startswith("coverage:"):
                # scripts/make_coverage_dataset.py output for this env.
                cov_dir = os.environ.get(
                    "MODEL_EVAL_COVERAGE_DIR", os.path.expanduser("~/data/coverage")
                )
                name = dataset.removeprefix("coverage:") or args.env
                dataset = os.path.join(cov_dir, f"{name}.hdf5")
            is_d4rl = dataset.startswith("d4rl:") or dataset.endswith(".hdf5")
            load = load_d4rl_transitions if is_d4rl else load_minari_transitions
            excl = (
                {"exclude_heldout": args.model_eval.heldout}
                if is_d4rl and args.model_eval.enabled
                else {}
            )
            offline, data_obs_space, data_act_space, behaviour_return = load(
                dataset, **excl
            )
            if (
                data_obs_space.shape != obs_space.shape
                or data_act_space.shape != action_space.shape
            ):
                raise ValueError(
                    f"{dataset} spaces (obs {data_obs_space.shape}, "
                    f"action {data_act_space.shape}) do not match {args.env} "
                    f"(obs {obs_space.shape}, action {action_space.shape})"
                )
            n_offline = offline.obs.shape[0]
            dataset_size += n_offline
            hparams_offline = {
                "offline_dataset": args.offline_dataset,
                "N_offline": n_offline,
                "behaviour_return": behaviour_return,
            }
            print(f"  N={n_offline} | behaviour return {behaviour_return:.1f}")
        log_prefix = args.env
        hparams_run = {
            **hparams_offline,
            "num_rollouts": num_rollouts,
            "discrete": discrete,
            "action_dim": action_dim,
        }
        debug = args.debug and not is_brax

    if not args.offline and args.env.startswith("DeepSea-"):
        env_params = jax.vmap(base_env.params_for_seed)(seeds)
    else:
        env_params = jax.tree.map(
            lambda x: jnp.broadcast_to(x, (B, *jnp.shape(x))), single_env_params
        )

    model_config = model_config_dict(
        args.model, max_data=dataset_size, minibatch_size=model_minibatch_size
    )
    config = ppo_config_dict(
        args.ppo,
        env_name=args.env,
        seed=args.seed,
        offline=args.offline,
        discrete_obs=discrete_obs,
    )

    if args.solver in ("mbpo", "tdmpc2"):
        # SAC / TD-MPC2 normalize obs inside their networks with buffer statistics.
        config["NORMALIZE_OBS"] = False
    hparams_extra = {}
    rnd_config = args.rnd if args.explore_bonus == "rnd" else None
    if not args.offline:
        rollout_config = {
            **config,
            "NUM_ENVS": 1,
            "NUM_STEPS": rollout_steps,
            "TOTAL_TIMESTEPS": total_timesteps,
            "DATASET_SIZE": dataset_size,
        }
        eval_config = {
            **rollout_config,
            "NUM_ENVS": args.eval_episodes,
            "NUM_STEPS": single_env_params.max_steps_in_episode,
        }
        hparams_extra = {"rollout": rollout_config, "eval": eval_config}

    dt = datetime.now()
    log_dir = (
        args.log_dir
        or f"runs/{dt.strftime('%Y%m%d')}/{log_prefix}/{dt.strftime('%H%M%S')}"
    )
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "config.json"), "w") as _f:
        json.dump({"env": args.env, "model": args.model.name, "label": args.label}, _f)

    seed_dirs, loggers = [], []
    for b in range(B):
        seed_dir = f"{log_dir}/seed_{int(seeds[b])}"
        logger = ExperimentLogger(seed_dir, discrete_obs=discrete_obs)
        args_flat = {
            k: v
            for k, v in dataclasses.asdict(args).items()
            if k not in ("ppo", "model", "rnd", "sac", "tdmpc2", "model_eval")
        }
        args_flat["model"] = args.model.name
        args_flat["seed"] = int(seeds[b])
        logger.log_hparams(
            args=args_flat,
            **({args.solver: config} if args.solver != "tdmpc2" else {}),
            model=model_config,
            run=hparams_run,
            **({"rnd": dataclasses.asdict(rnd_config)} if rnd_config else {}),
            **({"sac": dataclasses.asdict(args.sac)} if args.solver == "mbpo" else {}),
            **(
                {"tdmpc2": dataclasses.asdict(args.tdmpc2)}
                if args.solver == "tdmpc2"
                else {}
            ),
            **hparams_extra,
        )
        seed_dirs.append(seed_dir)
        loggers.append(logger)

    if args.solver == "mbpo":
        agent = MBPOAgent(
            model_name=args.model.name,
            model_config=model_config,
            model_dims=(in_features, obs_dim, out_features, act_dim),
            predict_reward_terminated=predict_reward_terminated,
            head=head,
            sac_config=args.sac,
            env=env,
            env_params=env_params,
            model_env=ModelEnvironment(
                env,
                env_params,
                prediction_mode=args.model_env_mode,
                explore_bonus=args.explore_bonus,
                # D4RL: step the real engine from each buffer row's recorded
                # state (exact); rebuilding it from obs drops the contact warm start
                true_sim=args.oracle_dynamics and args.env in D4RL_ENVS,
                true_step=make_oracle_step(env, args.env)
                if args.oracle_dynamics and args.env not in D4RL_ENVS
                else None,
            ),
            alpha=args.alpha,
            beta=args.beta,
            eval_beta=args.eval_beta,
            loggers=loggers,
            clip_obs_to_data=args.clip_obs_to_data,
            val_data=val_data,
            n_offline=0 if offline is None else offline.obs.shape[0],
            env_name=args.env,
            model_eval_cfg=args.model_eval,
        )
    elif args.solver == "tdmpc2":
        agent = TDMPC2Agent(
            model_name=args.model.name,
            model_config=model_config,
            model_dims=(in_features, obs_dim, out_features, act_dim),
            predict_reward_terminated=predict_reward_terminated,
            head=head,
            cfg=args.tdmpc2,
            env=env,
            env_params=env_params,
            model_env=ModelEnvironment(
                env,
                env_params,
                prediction_mode=args.model_env_mode,
                explore_bonus=args.explore_bonus,
                oracle_reward_terminated=oracle_reward_terminated,
                true_step=make_oracle_step(env, args.env)
                if args.oracle_dynamics
                else None,
            ),
            alpha=args.alpha,
            beta=args.beta,
            eval_beta=args.eval_beta,
            loggers=loggers,
            rollout_envs=rollout_config["NUM_ENVS"],
            eval_envs=eval_config["NUM_ENVS"],
            clip_obs_to_data=args.clip_obs_to_data,
            val_data=val_data,
            env_name=args.env,
            model_eval_cfg=args.model_eval,
        )
    elif args.model_free:
        agent = ModelFreeAgent(rollout_config, env, env_params, loggers, args.solver)
    else:
        # Offline has no real env to reset; "env" falls back to the dataset's
        # initial-state distribution ("init").
        reset_source = (
            "init" if args.offline and args.reset_source == "env" else args.reset_source
        )
        model_env = ModelEnvironment(
            env,
            env_params,
            prediction_mode=args.model_env_mode,
            explore_bonus=args.explore_bonus,
            oracle_reward_terminated=oracle_reward_terminated,
            reset_source=reset_source,
            max_steps_in_episode=args.rollout_length,
            uncertainty_threshold=args.uncertainty_threshold,
            halt_reward=args.halt_reward,
            true_step=make_oracle_step(env, args.env) if args.oracle_dynamics else None,
        )
        agent = ModelBasedAgent(
            model_name=args.model.name,
            model_config=model_config,
            model_dims=(in_features, obs_dim, out_features, act_dim),
            predict_reward_terminated=predict_reward_terminated,
            head=head,
            ppo_config=config,
            env=env,
            env_params=env_params,
            model_env=_wrap_env(model_env, discrete),
            reset_source=reset_source,
            alpha=args.alpha,
            beta=args.beta,
            eval_beta=args.eval_beta,
            eval_bc_coef=args.eval_bc_coef,
            loggers=loggers,
            solver=args.solver,
            rnd_config=rnd_config,
            clip_obs_to_data=args.clip_obs_to_data,
            val_data=val_data,
            debug=(base_env, args.env, seed_dirs[0]) if debug else None,
            env_name=args.env,
            model_eval_cfg=args.model_eval,
        )

    if (args.diag_every or args.probe_every) and hasattr(agent, "diag"):
        from planning_diag import PlanningDiagnostics

        me = agent.model_env
        wrapped = me if isinstance(me, VecEnv) else _wrap_env(me, discrete)
        real_eval = evaluation.make_batched_evaluate_policy(eval_config, env)
        agent.diag = PlanningDiagnostics(
            wrapped,
            eval_config,
            lambda policy, keys: real_eval(policy, keys, env_params),
            loggers,
            args.diag_every,
            args.probe_every,
            args.probe_rounds,
        )

    if args.offline:
        agent_state, size = run_offline(
            agent, buffer, loggers, seed_keys, env, env_params, seed_dirs[0], args
        )
    else:
        agent_state, size = run_online(
            agent,
            env,
            env_params,
            rollout_config,
            eval_config,
            loggers,
            seed_keys,
            num_rollouts,
            max_steps,
            eval_every,
            args.checkpoint_every,
            seed_dirs,
            offline,
            eval_first_episode=args.eval_first_episode,
        )

    if args.offline or num_rollouts > 0:
        t0 = time.perf_counter()
        for b in range(B):
            agent.save(agent_state, seed_dirs[b], b)
        log_time(loggers, "time/checkpoint_s", t0, size)

    for logger in loggers:
        logger.close()

    open(os.path.join(log_dir, "COMPLETE"), "w").close()


if __name__ == "__main__":
    main(tyro.cli(Args))
