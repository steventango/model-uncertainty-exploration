import dataclasses
from itertools import product

from slurm.grid import CLASSIC_ENVS, Experiment, RunConfig, sweep

MODES = ("mean", "sample")
REWARD_WEIGHTS = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))

classic_grid = Experiment(
    name="classic_grid",
    configs=tuple(
        RunConfig(env=env, alpha=alpha, beta=beta, mode=mode)
        for env, (alpha, beta), mode in product(CLASSIC_ENVS, REWARD_WEIGHTS, MODES)
    ),
    description="std bonus; exploit / explore / both x mean / sample",
)


eig_a0b1 = Experiment(
    name="eig_a0b1",
    configs=tuple(
        RunConfig(env=env, alpha=0.0, beta=1.0, mode=mode, bonus="eig")
        for env, mode in product(CLASSIC_ENVS, MODES)
    ),
    description="explore-only (alpha=0 beta=1) with EIG bonus",
)

ORACLE_POLICIES = ((0.0, 1.0, "eig"), (1.0, 0.0, "std"))

oracle_eig = Experiment(
    name="oracle_eig",
    configs=tuple(
        RunConfig(env=env, alpha=alpha, beta=beta, mode=mode, bonus=bonus)
        for env, (alpha, beta, bonus), mode in product(
            CLASSIC_ENVS, ORACLE_POLICIES, MODES
        )
    ),
    description="oracle reward; explore/eig vs exploit (no intrinsic bonus)",
)

blr_enn = Experiment(
    name="blr_enn",
    configs=(
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            model="blr",
            label="blr",
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            model="enn",
            label="enn",
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            model="blr",
            label="blr_rff",
            model__feature_type="rff",
        ),
    ),
    description="blr vs enn vs blr_rff; explore-only (alpha=0 beta=1) eig bonus, sample mode",
)

classic_ln = Experiment(
    name="classic_ln",
    configs=(
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="ln_off",
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="ln_on",
            ppo__use_layer_norm=True,
        ),
    ),
    description="LayerNorm ablation on the PPO ActorCritic; explore-only (alpha=0 beta=1) eig bonus, sample mode",
)

classic_plan_every = Experiment(
    name="classic_plan_every",
    configs=tuple(
        sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            steps_per_rollout=1,
            max_steps=100,
        )
    ),
    description=(
        "plan every real step (steps_per_rollout=1), 100 real steps; "
        "explore-only (alpha=0 beta=1) eig bonus, sample mode"
    ),
)

classic_plan_every_fast = Experiment(
    name="classic_plan_every_fast",
    configs=tuple(
        sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
            ppo__total_timesteps=1e6,
        )
    ),
    description=(
        "plan every step, 1000 real steps; ENN update_steps//10, "
        "PPO total_timesteps//10; explore-only eig, sample mode"
    ),
)

classic_plan_every_fast_ln = Experiment(
    name="classic_plan_every_fast_ln",
    configs=tuple(
        sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="ln_on",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
            ppo__total_timesteps=1e6,
            ppo__use_layer_norm=True,
        )
    ),
    description=(
        "classic_plan_every_fast + PPO ActorCritic LayerNorm; "
        "plan every step, 1000 real steps"
    ),
)

classic_plan_every_budget = Experiment(
    name="classic_plan_every_budget",
    configs=(
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="full_model_cheap_ppo",
            steps_per_rollout=1,
            max_steps=100,
            ppo__total_timesteps=1e6,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="cheap_model_full_ppo",
            steps_per_rollout=1,
            max_steps=100,
            model__update_steps=1000,
        ),
    ),
    description=(
        "plan every step, 100 real steps; asymmetric budget ablation — "
        "full ENN (10k) + PPO//10 (1e6) vs ENN//10 (1k) + full PPO (1e7)"
    ),
)

classic_plan_every_enn_ln = Experiment(
    name="classic_plan_every_enn_ln",
    configs=(
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="cheap_model_ln_full_ppo",
            steps_per_rollout=1,
            max_steps=100,
            model__update_steps=1000,
            model__use_layer_norm=True,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="cheap_model_ln_cheap_ppo",
            steps_per_rollout=1,
            max_steps=100,
            model__update_steps=1000,
            ppo__total_timesteps=1e6,
            model__use_layer_norm=True,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="full_model_ln_full_ppo",
            steps_per_rollout=1,
            max_steps=100,
            model__use_layer_norm=True,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="full_model_ln_cheap_ppo",
            steps_per_rollout=1,
            max_steps=100,
            ppo__total_timesteps=1e6,
            model__use_layer_norm=True,
        ),
    ),
    description=(
        "plan every step, 100 real steps; ENN base LayerNorm ablation — "
        "all (model, PPO) budget pairs with LN on"
    ),
)

_CHEAP_PPO_LRS = (
    (3e-4, "3e-4"),
    (1e-3, "1e-3"),
    (3e-3, "3e-3"),
)

classic_plan_every_cheap_ppo_lr = Experiment(
    name="classic_plan_every_cheap_ppo_lr",
    configs=tuple(
        cfg
        for use_ln, ln_tag in ((False, "ln_off"), (True, "ln_on"))
        for lr, lr_tag in _CHEAP_PPO_LRS
        for cfg in sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label=f"{ln_tag}_lr_{lr_tag}",
            steps_per_rollout=1,
            max_steps=100,
            ppo__total_timesteps=1e6,
            ppo__lr=lr,
            ppo__use_layer_norm=use_ln,
        )
    ),
    description=(
        "plan every step, 100 real steps; full ENN + cheap PPO (1e6); "
        "PPO LayerNorm x {3e-4, 1e-3, 3e-3} learning-rate sweep"
    ),
)

_CHEAP_PPO_ENTS = (
    (0.0, "0"),
    (0.01, "0p01"),
    (0.1, "0p1"),
)

classic_plan_every_cheap_ppo_ent = Experiment(
    name="classic_plan_every_cheap_ppo_ent",
    configs=tuple(
        cfg
        for ent, ent_tag in _CHEAP_PPO_ENTS
        for cfg in sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label=f"ent_{ent_tag}",
            steps_per_rollout=1,
            max_steps=100,
            model__update_steps=1000,
            ppo__total_timesteps=1e6,
            ppo__ent_coef=ent,
        )
    ),
    description=(
        "plan every step, 100 real steps; ENN update_steps//10 + cheap PPO (1e6); "
        "PPO ent_coef sweep {0, 0.01, 0.1}"
    ),
)

classic_plan_every_cheap_model_long = Experiment(
    name="classic_plan_every_cheap_model_long",
    configs=tuple(
        sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="cheap_model_full_ppo",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
        )
    ),
    time_limit="6:00:00",
    memory_gb=128,
    description=(
        "plan every step, up to 1000 real steps (or 6h timeout); "
        "ENN update_steps//10 + full PPO; stress-test post-100 stability"
    ),
)

classic_plan_every_cheap_model_long_variants = Experiment(
    name="classic_plan_every_cheap_model_long_variants",
    configs=(
        *sweep(
            env=CLASSIC_ENVS,
            alpha=1.0,
            beta=0.0,
            mode="mean",
            bonus="eig",
            label="exploit_mean_eig",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=1.0,
            beta=0.0,
            mode="sample",
            bonus="eig",
            label="exploit_sample_eig",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="explore_sample_eig",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
        ),
        *sweep(
            env=CLASSIC_ENVS,
            alpha=0.0,
            beta=1.0,
            mode="mean",
            bonus="eig",
            label="explore_mean_eig",
            steps_per_rollout=1,
            max_steps=1000,
            model__update_steps=1000,
        ),
    ),
    time_limit="30:00:00",
    memory_gb=128,
    description=(
        "plan every step, up to 1000 real steps (30h wall budget); cheap ENN "
        "(update_steps//10) + full PPO; exploit/explore x mean/sample, eig "
        "bonus throughout — exploit_mean_eig, exploit_sample_eig, "
        "explore_sample_eig, explore_mean_eig"
    ),
)

# EIG sufficiency (2026-12-15): is an EIG exploration bonus by itself enough for
# model-based RL to learn, once the other reasons it might not are ruled out?
#   solvers: MBPO (--solver mbpo, SAC on branched model rollouts) and model-based
#            PPO (PPO re-trained in the model every real rollout)
#   reward of the data-collecting (explore) learner: R (alpha 1, beta 0),
#            R+EIG (alpha 1, beta 1), EIG (alpha 0, beta 1); the evaluated learner
#            always plans on R in the same model
#   data:    scratch, or D4RL medium-replay jumpstart (D4RL envs only)
#   baseline "cov": R-only planner whose model starts from 1M uniform-coverage
#            transitions with true next states (scripts/make_coverage_dataset.py)
# Every run logs eval/mean_return, model_return/* (return inside the model),
# probe/* (frozen-model planning probe) and model_eval/* (model error on held-out
# D4RL rows, the coverage set, rollout states re-simulated in the engine, and the
# newest online data).
EIG_REWARDS = {"R": (1.0, 0.0), "REIG": (1.0, 1.0), "EIG": (0.0, 1.0)}
_EIG_D4RL_DATA = {
    "D4RL-HalfCheetah": "d4rl:halfcheetah-medium-replay-v2",
    "D4RL-Walker2d": "d4rl:walker2d-medium-replay-v2",
}
_EIG_COMMON = (
    ("eval_every", 5000),
    ("eval_episodes", 10),
    ("model_eval.enabled", True),
    ("clip_obs_to_data", True),
)
_EIG_D4RL_MODEL = (("model.epinet.learnable_hidden_dim", 128),)
_EIG_MBPO = (
    ("solver", "mbpo"),
    ("steps_per_rollout", 250),
    ("sac.rollout_chunk", 10000),  # memory only: same rollouts, chunked
)


def _eig_run(solver, env, reward, data, max_steps, extra=()):
    alpha, beta = EIG_REWARDS[reward]
    d4rl = env.startswith("D4RL-")
    diag = max_steps // 20
    ov = _EIG_COMMON + (
        ("max_steps", max_steps),
        ("diag_every", diag),
        ("probe_every", max_steps // 4),
        ("probe_rounds", 3),
        ("model_eval.every", diag),
    )
    if solver == "mbpo":
        ov += _EIG_MBPO
        if data is not None:
            ov += (("sac.jumpstart", "full"),)
    else:
        ov += PPO_BUDGET[env]
    if data is not None:
        ov += (("offline_dataset", data),)
    if d4rl:
        ov += _EIG_D4RL_MODEL
    tag = {None: "scratch"}.get(
        data, "cov" if data and data.startswith("coverage") else "mr"
    )
    return RunConfig(
        env=env,
        alpha=alpha,
        beta=beta,
        mode="sample",
        bonus="eig",
        label=f"{solver}_{reward}_{tag}",
        overrides=ov + tuple(extra),
    )


# Model-based PPO budget per real rollout (steps_per_rollout real steps, then PPO
# re-trained in the model for total_timesteps). Filled in from local timing.
PPO_BUDGET = {
    "D4RL-HalfCheetah": (("steps_per_rollout", 1000),),
    "D4RL-Walker2d": (("steps_per_rollout", 1000),),
    "Pendulum-v1": (("steps_per_rollout", 200),),
    "MountainCarContinuous-v0": (("steps_per_rollout", 999),),
}
EIG_CLASSIC_STEPS = {"Pendulum-v1": 20_000, "MountainCarContinuous-v0": 50_000}


def _eig_grid(solver, envs, steps_of, d4rl):
    runs = []
    for env in envs:
        datas = [None] + ([_EIG_D4RL_DATA[env]] if d4rl else [])
        for data in datas:
            for reward in EIG_REWARDS:
                runs.append(_eig_run(solver, env, reward, data, steps_of(env)))
        runs.append(_eig_run(solver, env, "R", f"coverage:{env}", steps_of(env)))
    return tuple(runs)


_D4RL_ENVS = tuple(_EIG_D4RL_DATA)
eigsuff_d4rl_mbpo = Experiment(
    name="eigsuff_d4rl_mbpo",
    configs=_eig_grid("mbpo", _D4RL_ENVS, lambda e: 100_000, d4rl=True),
    num_seeds=5,
    time_limit="3:00:00",
    memory_gb=64,
    vram_gb=20,
    description="EIG sufficiency, MBPO x {R,R+EIG,EIG} x {HalfCheetah,Walker2d} x {scratch,medium-replay} + coverage",
)
eigsuff_d4rl_ppo = Experiment(
    name="eigsuff_d4rl_ppo",
    configs=_eig_grid("ppo", _D4RL_ENVS, lambda e: 100_000, d4rl=True),
    num_seeds=5,
    time_limit="3:00:00",
    memory_gb=64,
    vram_gb=20,
    description="EIG sufficiency, model-based PPO x {R,R+EIG,EIG} x {HalfCheetah,Walker2d} x {scratch,medium-replay} + coverage",
)
eigsuff_classic = Experiment(
    name="eigsuff_classic",
    configs=(
        *_eig_grid("mbpo", tuple(EIG_CLASSIC_STEPS), EIG_CLASSIC_STEPS.get, d4rl=False),
        *_eig_grid("ppo", tuple(EIG_CLASSIC_STEPS), EIG_CLASSIC_STEPS.get, d4rl=False),
    ),
    num_seeds=10,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=10,
    description="EIG sufficiency on Pendulum / MountainCarContinuous: {MBPO, MB-PPO} x {R,R+EIG,EIG} + coverage",
)


def _eig_o2o(algo, env, data):
    ov = (("env", env), ("algo", algo), ("online_steps", 100_000))
    if data is not None:
        ov += (("dataset", data),)
        if algo != "sac":
            ov += (("tau", 0.5),)  # InAC README, medrep (HalfCheetah and Walker2d)
    return RunConfig(
        env=env,
        alpha=0.0,
        beta=0.0,
        mode="-",
        model="-",
        script="offline_to_online.py",
        overrides=ov,
    )


eigsuff_o2o = Experiment(
    name="eigsuff_o2o",
    configs=tuple(
        _eig_o2o(algo, env, data)
        for env in _D4RL_ENVS
        for algo, data in (
            ("sac", None),
            ("sac", _EIG_D4RL_DATA[env]),
            ("inac", _EIG_D4RL_DATA[env]),
            ("sac_from_inac", _EIG_D4RL_DATA[env]),
        )
    ),
    num_seeds=5,
    time_limit="3:00:00",
    memory_gb=64,
    vram_gb=20,
    description="EIG sufficiency baselines: SAC (scratch, prefilled), InAC, SAC-from-InAC on medium-replay",
)

# SAC on real data for the classic envs: the model-free reference for the
# classic MBPO/PPO arms (same step budgets, 10 seeds like eigsuff_classic).
eigsuff_sac_classic = Experiment(
    name="eigsuff_sac_classic",
    configs=tuple(
        dataclasses.replace(
            _eig_o2o("sac", env, None),
            overrides=(
                ("env", env),
                ("algo", "sac"),
                ("online_steps", steps),
                ("random_steps", 1000),
                ("eval_every", 1000),
            ),
        )
        for env, steps in EIG_CLASSIC_STEPS.items()
    ),
    num_seeds=10,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=10,
    description="EIG sufficiency baseline: SAC from scratch on Pendulum and MountainCarContinuous",
)

# D4RL HalfCheetah (exact MuJoCo 2.1.0 physics, environments/d4rl_remote.py):
# offline-dataset warm start on the 5 standard v2 datasets + scratch, 100k real
# steps, 5 seeds vmapped per task, eval every 5k steps x 10 episodes (mean action).
#   ours:    --solver mbpo (SAC on ENN model rollouts, alpha 1 beta 1 EIG),
#            model-only jumpstart (dataset trains the model; SAC buffer online-only)
#   sac:     SAC, auto temperature, buffer prefilled with the dataset (no pretraining)
#   sacinac: SAC fine-tuning 1M-update offline InAC (arXiv 2505.00913's SAC baseline)
#   inac:    1M-update offline InAC, then InAC fine-tuning (2505.00913 without AJS)
# InAC tau: official inac_pytorch HalfCheetah commands (expert 0.01, medexp 0.1,
# medium 0.33, medrep 0.5); random is not listed there: 0.5, our choice.
D4RL_HC_DATASETS = ("random", "medium", "medium-replay", "medium-expert", "expert")
D4RL_HC_INAC_TAU = {
    "random": 0.5,
    "medium": 0.33,
    "medium-replay": 0.5,
    "medium-expert": 0.1,
    "expert": 0.01,
    # full-replay: not in the official commands either; 0.5 (as medium-replay,
    # the closest dataset: a SAC run's whole replay buffer), our choice.
    "full-replay": 0.5,
}
_D4RL_OURS = (
    ("solver", "mbpo"),
    ("steps_per_rollout", 250),
    # MBPO default G=20, not 40: the Vulcan probe took 71s per 250-step rollout
    # at G=40 with 5 seeds (61s SAC), about 8h per 100k steps.
    ("sac.updates_per_step", 20),
    ("sac.target_entropy", -3),
    ("clip_obs_to_data", True),
    ("max_steps", 100_000),
    ("eval_every", 5000),
    ("eval_episodes", 10),
    ("model.epinet.learnable_hidden_dim", 128),
)


def _d4rl_ours(ds):
    data = (
        ()
        if ds is None
        else (
            ("offline_dataset", f"d4rl:halfcheetah-{ds}-v2"),
            ("sac.jumpstart", "model"),
        )
    )
    return RunConfig(
        env="D4RL-HalfCheetah",
        alpha=1.0,
        beta=1.0,
        mode="sample",
        bonus="eig",
        label=f"ours_{ds or 'scratch'}",
        overrides=_D4RL_OURS + data,
    )


def _d4rl_baseline(algo, ds):
    data = () if ds is None else (("dataset", f"d4rl:halfcheetah-{ds}-v2"),)
    if ds is not None and algo != "sac":  # InAC's tau; plain SAC: one initial alpha
        data += (("tau", D4RL_HC_INAC_TAU[ds]),)
    name = {"sac": "sac", "sac_from_inac": "sacinac", "inac": "inac"}[algo]
    return RunConfig(
        env="D4RL-HalfCheetah",
        alpha=0.0,
        beta=0.0,
        mode="-",
        model="-",
        label=f"{name}_{ds or 'scratch'}",
        script="offline_to_online.py",
        overrides=(("algo", algo), ("online_steps", 100_000)) + data,
    )


d4rl_halfcheetah_o2o = Experiment(
    name="d4rl_halfcheetah_o2o",
    configs=(
        *(_d4rl_ours(ds) for ds in (*D4RL_HC_DATASETS, None)),
        *(_d4rl_baseline("sac", ds) for ds in (*D4RL_HC_DATASETS, None)),
        *(_d4rl_baseline("sac_from_inac", ds) for ds in D4RL_HC_DATASETS),
        *(_d4rl_baseline("inac", ds) for ds in D4RL_HC_DATASETS),
    ),
    num_seeds=5,
    time_limit="8:00:00",  # ours ~4.5h at G=20; baselines submitted at 1h/2h
    memory_gb=64,
    vram_gb=48,
    description=(
        "D4RL HalfCheetah v2 (MuJoCo 2.1.0) 100k steps: ours / SAC prefilled / "
        "SAC from InAC / InAC x 5 datasets (+ scratch for ours, SAC)"
    ),
)


def _d4rl_full(variant, ds):
    """Full jumpstart (offline data trains the model and both SAC learners).
    Explore learner reward alpha*r + beta*EIG."""
    weights = {"ours": (1.0, 1.0), "mbpo": (1.0, 0.0), "eigonly": (0.0, 1.0)}
    alpha, beta = weights[variant]
    data = (
        ()
        if ds is None
        else (
            ("offline_dataset", f"d4rl:halfcheetah-{ds}-v2"),
            ("sac.jumpstart", "full"),
        )
    )
    return RunConfig(
        env="D4RL-HalfCheetah",
        alpha=alpha,
        beta=beta,
        mode="sample",
        bonus="eig",
        label=f"{variant}full_{ds or 'scratch'}",
        overrides=_D4RL_OURS + data,
    )


# Full-jumpstart agent (ours) and its baselines: MBPO without EIG, and an
# explore learner that maximises EIG only. Non-deterministic XLA: ~1h/task.
# The 24 GB local 4090 runs out of memory with 5 seeds on the 1M-2M-row datasets.
d4rl_halfcheetah_full = Experiment(
    name="d4rl_halfcheetah_full",
    configs=(
        # ours (alpha 1, beta 1) medium-replay ran locally (4090, 5 seeds)
        *(
            _d4rl_full("ours", ds)
            for ds in (None, *D4RL_HC_DATASETS)
            if ds != "medium-replay"
        ),
        *(
            _d4rl_full(v, ds)
            for v in ("mbpo", "eigonly")
            for ds in (None, *D4RL_HC_DATASETS)
        ),
    ),
    num_seeds=5,
    time_limit="3:00:00",
    memory_gb=64,
    vram_gb=48,
    description=(
        "D4RL HalfCheetah v2 100k steps, full jumpstart: ours (alpha 1, beta 1), MBPO "
        "(1, 0) and EIG-only explore (0, 1) x scratch + 5 datasets"
    ),
)


def _d4rl_inacjs(ds):
    """InAC+MBPO (R+EIG): InAC pretrains both SAC learners (tau per dataset) and
    SAC keeps the InAC policy's entropy as its target. Rollouts chunked as in
    the local 4090 runs (equal up to float rounding)."""
    return RunConfig(
        env="D4RL-HalfCheetah",
        alpha=1.0,
        beta=1.0,
        mode="sample",
        bonus="eig",
        label=f"inacjsent_{ds}",
        overrides=_D4RL_OURS
        + (
            ("offline_dataset", f"d4rl:halfcheetah-{ds}-v2"),
            ("sac.jumpstart", "inac"),
            ("sac.inac_tau", D4RL_HC_INAC_TAU[ds]),
            ("sac.keep_inac_entropy", True),
            ("sac.rollout_chunk", 10_000),
        ),
    )


# halfcheetah-full-replay-v2 (1M transitions, a SAC run's replay buffer,
# returns -638 to 8291): ours and every baseline, 5 seeds.
d4rl_halfcheetah_fullreplay = Experiment(
    name="d4rl_halfcheetah_fullreplay",
    configs=(
        _d4rl_inacjs("full-replay"),
        *(_d4rl_full(v, "full-replay") for v in ("ours", "mbpo", "eigonly")),
        _d4rl_baseline("inac", "full-replay"),
        _d4rl_baseline("sac_from_inac", "full-replay"),
        _d4rl_baseline("sac", "full-replay"),
    ),
    num_seeds=5,
    time_limit="3:00:00",
    memory_gb=64,
    vram_gb=48,
    description=(
        "D4RL HalfCheetah full-replay-v2 100k steps: InAC+MBPO (R+EIG), MBPO (R+EIG), "
        "MBPO (R), MBPO (EIG), InAC, InAC+SAC, SAC"
    ),
)


# test experiment for launcher equivalence
small_experiment = Experiment(
    name="small_experiment",
    configs=(
        *sweep(
            env=("Pendulum-v1", "CartPole-v1"),
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="ln_off",
            steps_per_rollout=1,
            max_steps=10,
            model__update_steps=100,
            ppo__total_timesteps=2e5,
        ),
        *sweep(
            env=("Pendulum-v1", "CartPole-v1"),
            alpha=0.0,
            beta=1.0,
            mode="sample",
            bonus="eig",
            label="ln_on",
            steps_per_rollout=1,
            max_steps=10,
            model__update_steps=100,
            ppo__total_timesteps=2e5,
            ppo__use_layer_norm=True,
        ),
    ),
    num_seeds=3,
    time_limit="0:15:00",
    description=(
        "launcher check; plan every step, 10 real steps, ENN 100 updates, "
        "PPO 2e5 timesteps; continuous + discrete env, 2 label groups"
    ),
)

EXPERIMENTS: dict[str, Experiment] = {
    exp.name: exp
    for exp in (
        classic_grid,
        eig_a0b1,
        oracle_eig,
        blr_enn,
        classic_ln,
        classic_plan_every,
        classic_plan_every_fast,
        classic_plan_every_fast_ln,
        classic_plan_every_budget,
        classic_plan_every_enn_ln,
        classic_plan_every_cheap_ppo_lr,
        classic_plan_every_cheap_ppo_ent,
        classic_plan_every_cheap_model_long,
        classic_plan_every_cheap_model_long_variants,
        small_experiment,
        eigsuff_d4rl_mbpo,
        eigsuff_d4rl_ppo,
        eigsuff_classic,
        eigsuff_o2o,
        eigsuff_sac_classic,
        d4rl_halfcheetah_o2o,
        d4rl_halfcheetah_full,
        d4rl_halfcheetah_fullreplay,
    )
}
