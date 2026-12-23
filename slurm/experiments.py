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
    description="EIG sufficiency, MBPO x {R,R+EIG,EIG} x {HC-SinCos,Walker2d} x {scratch,medium-replay} + coverage",
)
eigsuff_d4rl_ppo = Experiment(
    name="eigsuff_d4rl_ppo",
    configs=_eig_grid("ppo", _D4RL_ENVS, lambda e: 100_000, d4rl=True),
    num_seeds=5,
    time_limit="3:00:00",
    memory_gb=64,
    vram_gb=20,
    description="EIG sufficiency, model-based PPO x {R,R+EIG,EIG} x {HC-SinCos,Walker2d} x {scratch,medium-replay} + coverage",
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


# Reruns without GPU determinism (run.sbatch used to force it: SAC ran ~16x
# slower and every MBPO task above hit its time limit).
eigsuff_d4rl_mbpo_nd = dataclasses.replace(
    eigsuff_d4rl_mbpo, name="eigsuff_d4rl_mbpo_nd"
)
eigsuff_classic_mbpo_nd = dataclasses.replace(
    eigsuff_classic,
    name="eigsuff_classic_mbpo_nd",
    configs=[c for c in eigsuff_classic.configs if ("solver", "mbpo") in c.overrides],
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

# Pendulum column of eigsuff_plots/grid.png at twice the length (40k real steps) and
# 30 seeds (3 shards of 10, each under the 3 h tier). Local probe (4090, 10 seeds):
# MBPO 17 min per shard, ~5.6 GB; SAC 23 s; PPO 20-23 s per 200-step loop (200 loops),
# 2.3-3.2 GB, and saturating the GPU (loop time ~ seeds), so PPO shards get a GPU each.
_PENDULUM_LONG_STEPS = 2 * EIG_CLASSIC_STEPS["Pendulum-v1"]
_pendulum_long = Experiment(
    name="eigsuff_pendulum_long",
    configs=(
        *_eig_grid(
            "mbpo", ("Pendulum-v1",), lambda e: _PENDULUM_LONG_STEPS, d4rl=False
        ),
        dataclasses.replace(
            _eig_o2o("sac", "Pendulum-v1", None),
            label="sac_R_scratch",
            overrides=(
                ("env", "Pendulum-v1"),
                ("algo", "sac"),
                ("online_steps", _PENDULUM_LONG_STEPS),
                ("random_steps", 1000),
                ("eval_every", 1000),
            ),
        ),
    ),
    num_seeds=10,
    seed_shards=3,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=8,
    description="EIG sufficiency, Pendulum 40k steps: MBPO x {R,R+EIG,EIG} + coverage, SAC",
)
eigsuff_pendulum_long = _pendulum_long
eigsuff_pendulum_long_ppo = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_long_ppo",
    configs=_eig_grid(
        "ppo", ("Pendulum-v1",), lambda e: _PENDULUM_LONG_STEPS, d4rl=False
    ),
    pack=False,
    description="EIG sufficiency, Pendulum 40k steps: MB-PPO x {R,R+EIG,EIG} + coverage",
)
eigsuff_pendulum_oracle = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_oracle",
    configs=tuple(
        dataclasses.replace(
            _eig_run(
                solver,
                "Pendulum-v1",
                "R",
                None,
                _PENDULUM_LONG_STEPS,
                extra=(("oracle_dynamics", True),),
            ),
            label=f"{solver}_R_oracle",
        )
        for solver in ("mbpo", "ppo")
    ),
    description="Pendulum 40k steps: MBPO and MB-PPO planning on the true dynamics (solver ceiling vs SAC)",
)
# Why MBPO's SAC trails standalone SAC on Pendulum even on the true dynamics:
# standalone uses target entropy -3 (MBPO: -action_dim = -1) and real data only.
_SAC_GAP_ABLATIONS = {
    "ent3": (("sac.target_entropy", -3.0),),
    "real": (("sac.real_ratio", 1.0),),
    "both": (("sac.target_entropy", -3.0), ("sac.real_ratio", 1.0)),
    # Dyna-style SAC: standalone SAC's entropy, half real data, true-dynamics
    # rollouts 10 long (no compounding error), same simulated steps (40 x 10).
    "dyna": (
        ("sac.target_entropy", -3.0),
        ("sac.real_ratio", 0.5),
        ("sac.rollout_length", 10),
        ("sac.rollouts_per_step", 40),
    ),
}
eigsuff_pendulum_sacgap = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_sacgap",
    configs=tuple(
        dataclasses.replace(
            _eig_run(
                "mbpo",
                "Pendulum-v1",
                "R",
                None,
                _PENDULUM_LONG_STEPS,
                extra=(("oracle_dynamics", True), *extra),
            ),
            label=f"mbpo_R_oracle{name}",
        )
        for name, extra in _SAC_GAP_ABLATIONS.items()
    ),
    description="Pendulum 40k, MBPO on true dynamics: SAC target entropy -3 / real data only / both / dyna",
)
# Rerun after the SAC action-scaling fix (MBPO's SAC acted in [-1, 1], half of
# Pendulum's torque range): MBPO x {R, R+EIG, EIG} + coverage, and on true dynamics.
eigsuff_pendulum_fixed = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_fixed",
    configs=(
        *_eig_grid("mbpo", ("Pendulum-v1",), lambda e: _PENDULUM_LONG_STEPS, d4rl=False),
        eigsuff_pendulum_oracle.configs[0],
    ),
    description="Pendulum 40k after the SAC action-scaling fix: MBPO grid + true dynamics",
)
# Standalone SAC (offline_to_online.py) gathering all its experience inside a
# model (sac_model_env.py), evaluated in the real env: true dynamics vs a frozen
# ENN trained on the env's coverage data (as many model rounds as MBPO trains).
def _sac_in_model(env, steps, train_env, rounds, extra=()):
    return dataclasses.replace(
        _eig_o2o("sac", env, None),
        label=f"sac_{train_env}",
        overrides=(
            ("env", env),
            ("algo", "sac"),
            ("online_steps", steps),
            # as the real-env SAC baselines: eigsuff_pendulum_long, eigsuff_o2o
            ("random_steps", 1000 if steps <= 40_000 else 5000),
            ("eval_every", 1000 if steps <= 40_000 else 5000),
            ("train_env", train_env),
            ("model_rounds", rounds),
            *extra,
        ),
    )


eigsuff_pendulum_sac_in_model = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_sac_in_model",
    configs=tuple(
        _sac_in_model("Pendulum-v1", _PENDULUM_LONG_STEPS, te, 160)
        for te in ("true_model", "learned_model")
    ),
    description="Pendulum 40k: standalone SAC trained inside the true / a learned (coverage) model",
)
eigsuff_walker_sac_in_model = Experiment(
    name="eigsuff_walker_sac_in_model",
    num_seeds=1,
    seed_shards=5,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=8,
    configs=tuple(
        _sac_in_model(
            "D4RL-Walker2d", 100_000, te, 400,
            (("model.epinet.learnable_hidden_dim", 128),),
        )
        for te in ("true_model", "learned_model")
    ),
    description="Walker2d 100k: standalone SAC trained inside the true / a learned (coverage) model",
)
# Dyna-style: SAC acts in the real env, its data trains the model, and SAC
# trains only inside the model (20 model steps + updates per real step).
eigsuff_pendulum_sac_dyna = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_sac_dyna",
    configs=(_sac_in_model("Pendulum-v1", _PENDULUM_LONG_STEPS, "learned_online", 0),),
    description="Pendulum 40k: SAC trained only in a model learned from its own real data",
)
eigsuff_walker_sac_dyna = dataclasses.replace(
    eigsuff_walker_sac_in_model,
    name="eigsuff_walker_sac_dyna",
    configs=(
        _sac_in_model(
            "D4RL-Walker2d", 100_000, "learned_online", 0,
            (("model.epinet.learnable_hidden_dim", 128),),
        ),
    ),
    description="Walker2d 100k: SAC trained only in a model learned from its own real data",
)
# true_model now carries the real env's full state (ModelEnvironment.true_sim);
# the first true_model runs rebuilt it from each obs and lost MuJoCo's warm start.
eigsuff_sac_in_true_sim = Experiment(
    name="eigsuff_sac_in_true_sim",
    configs=(
        eigsuff_walker_sac_in_model.configs[0],
        _sac_in_model("Pendulum-v1", _PENDULUM_LONG_STEPS, "true_model", 0),
    ),
    num_seeds=5,
    seed_shards=1,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=8,
    description="Standalone SAC inside the exact true dynamics (full state carried): Walker2d, Pendulum",
)

# Walker: MBPO's SAC on real data only scores 52 vs standalone SAC's 968. Which
# planner setting? Standalone takes 1 update/step at target entropy -3 (MBPO: 20
# and -action_dim = -6). No model data, so no oracle needed.
_WALKER_SAC_ARMS = {
    "realutd1": (("sac.real_ratio", 1.0), ("sac.updates_per_step", 1)),
    "realent3": (("sac.real_ratio", 1.0), ("sac.target_entropy", -3.0)),
    "realutd1ent3": (
        ("sac.real_ratio", 1.0),
        ("sac.updates_per_step", 1),
        ("sac.target_entropy", -3.0),
    ),
}
eigsuff_walker_sacknobs = Experiment(
    name="eigsuff_walker_sacknobs",
    configs=tuple(
        dataclasses.replace(
            _eig_run("mbpo", "D4RL-Walker2d", "R", None, 100_000, extra=extra),
            label=f"mbpo_R_{name}",
        )
        for name, extra in _WALKER_SAC_ARMS.items()
    ),
    num_seeds=1,
    seed_shards=5,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=8,
    description="Walker2d 100k, MBPO SAC on real data only: 1 update/step, entropy -3, both",
)
# MBPO's SAC on real data only still trails standalone SAC (-257 vs -148): match
# its update ratio (standalone: 1 gradient step per env step; MBPO: 20).
_SAC_UTD_ARMS = {
    "realutd1": (("sac.real_ratio", 1.0), ("sac.updates_per_step", 1)),
    "realutd1ent3": (
        ("sac.real_ratio", 1.0),
        ("sac.updates_per_step", 1),
        ("sac.target_entropy", -3.0),
    ),
    "realutd5": (("sac.real_ratio", 1.0), ("sac.updates_per_step", 5)),
}
eigsuff_pendulum_sacutd = dataclasses.replace(
    _pendulum_long,
    name="eigsuff_pendulum_sacutd",
    configs=tuple(
        dataclasses.replace(
            _eig_run(
                "mbpo", "Pendulum-v1", "R", None, _PENDULUM_LONG_STEPS, extra=extra
            ),
            label=f"mbpo_R_{name}",
        )
        for name, extra in _SAC_UTD_ARMS.items()
    ),
    description="Pendulum 40k, MBPO SAC on real data only: 1 / 5 updates per step",
)
# Walker2d (scratch, 100k): is MBPO's gap to SAC (968) the model or the planner?
# The D4RL engine steps on one CPU core, so one seed per task; "real" never uses
# model rollouts, so it needs no oracle.
_WALKER_ARMS = {
    "oracle": (("oracle_dynamics", True),),
    "oracleent3": (("oracle_dynamics", True), ("sac.target_entropy", -3.0)),
    "real": (("sac.real_ratio", 1.0),),
    "oracledyna": (("oracle_dynamics", True), *_SAC_GAP_ABLATIONS["dyna"]),
}
eigsuff_walker_planner = Experiment(
    name="eigsuff_walker_planner",
    configs=tuple(
        dataclasses.replace(
            _eig_run("mbpo", "D4RL-Walker2d", "R", None, 100_000, extra=extra),
            label=f"mbpo_R_{name}",
        )
        for name, extra in _WALKER_ARMS.items()
    ),
    num_seeds=1,
    seed_shards=5,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=8,
    description="Walker2d 100k, MBPO R: true dynamics / +entropy -3 / real data only / dyna",
)

# Model or planner? Every arm 20k real steps, eval every 1k (2026-12-18 matrix).
# SAC = offline_to_online.py, MBPO = main.py --solver mbpo. "1it": one
# iteration on the env's offline coverage data, 0 real steps (step-0 eval),
# 200k SAC updates (MBPO's jumpstart: 10k virtual steps x 20).
_MATRIX_STEPS = 20_000
_MATRIX_MODEL = {
    "Pendulum-v1": (),
    "D4RL-Walker2d": (("model.epinet.learnable_hidden_dim", 128),),
}


def _with(overrides, **kv):
    """overrides with these keys replaced (or added)."""
    out = [(k, v) for k, v in overrides if k not in kv]
    return tuple(out) + tuple(kv.items())


def _matrix_sac(env, label, **kv):
    ov = (("env", env), ("algo", "sac"), ("eval_every", 1000), ("random_steps", 1000),
          ("online_steps", _MATRIX_STEPS))
    model = _MATRIX_MODEL[env] if kv.get("train_env", "real") != "real" else ()
    return RunConfig(
        env=env, alpha=0.0, beta=0.0, mode="-", model="-",
        script="offline_to_online.py", label=label,
        overrides=_with(ov, **kv) + model,
    )


def _matrix_sac_arms(env):
    return (
        _matrix_sac(env, "sac_real"),
        _matrix_sac(env, "sac_trueonline", train_env="true_online", random_steps=0),
        _matrix_sac(env, "sac_learnedonline", train_env="learned_online"),
        _matrix_sac(env, "sac_learnedonlineEIG", train_env="learned_online", beta=1.0),
        _matrix_sac(env, "sac_1itdata", dataset="coverage", online_steps=0,
                    offline_updates=200_000, offline_chunk=50_000),
        _matrix_sac(env, "sac_1itmodel", train_env="learned_model",
                    online_steps=200_000, model_rounds=160),
    )


def _matrix_mbpo(env, reward, data, label, steps=_MATRIX_STEPS, **kv):
    cfg = _eig_run("mbpo", env, reward, data, steps)
    if steps < _MATRIX_STEPS:  # 1 iteration: only the step-0 eval matters
        kv = {"diag_every": 1000, "probe_every": 0, "model_eval.every": 1000, **kv}
    ov = _with(cfg.overrides, eval_every=1000, **kv)
    return dataclasses.replace(cfg, label=label, overrides=ov)


def _matrix_mbpo_arms(env):
    arms = (
        _matrix_mbpo(env, "R", None, "mbpo_R_scratch"),
        _matrix_mbpo(env, "REIG", None, "mbpo_REIG_scratch"),
        _matrix_mbpo(env, "R", f"coverage:{env}", "mbpo_R_1itmodel", steps=1000),
        _matrix_mbpo(env, "R", f"coverage:{env}", "mbpo_R_1itdata", steps=1000,
                     **{"sac.real_ratio": 1.0}),
    )
    # D4RL: exact, branching from each buffer row's recorded engine state
    arms += (_matrix_mbpo(env, "R", None, "mbpo_R_true", oracle_dynamics=True),)
    return arms


def _matrix_dual_arms(env):
    """SAC Dyna with MBPO's two learners (appended: task ids stay stable)."""
    return (
        _matrix_sac(env, "sac_learnedonlineDual", train_env="learned_online", dual=True),
        _matrix_sac(env, "sac_learnedonlineEIGDual", train_env="learned_online",
                    beta=1.0, dual=True),
    )


def _matrix_eigonly_arms(env):
    """EIG-only exploration: the acting learner sees beta * EIG alone, the
    evaluated learner r (appended: task ids stay stable)."""
    return (
        _matrix_sac(env, "sac_learnedonlineEIGonlyDual", train_env="learned_online",
                    alpha=0.0, beta=1.0, dual=True),
        _matrix_mbpo(env, "EIG", None, "mbpo_EIG_scratch"),
    )


eigsuff_matrix_pendulum = Experiment(
    name="eigsuff_matrix_pendulum",
    configs=_matrix_sac_arms("Pendulum-v1") + _matrix_mbpo_arms("Pendulum-v1")
    + _matrix_dual_arms("Pendulum-v1"),
    num_seeds=10,
    seed_shards=3,
    time_limit="3:00:00",
    memory_gb=32,
    vram_gb=8,
    description="Model vs planner matrix, Pendulum 20k: SAC/MBPO x real/true/learned(+EIG)/1-iteration",
)
eigsuff_matrix_walker = dataclasses.replace(
    eigsuff_matrix_pendulum,
    name="eigsuff_matrix_walker",
    configs=_matrix_sac_arms("D4RL-Walker2d") + _matrix_mbpo_arms("D4RL-Walker2d")
    + _matrix_dual_arms("D4RL-Walker2d"),
    num_seeds=5,
    seed_shards=2,
    description="Model vs planner matrix, Walker2d 20k: SAC/MBPO x real/true/learned(+EIG)/1-iteration",
)

# EIG-only arms of the matrix, separate so the matrix's finished tasks are not
# resubmitted (the launcher's completion check misses them).
eigsuff_matrix_eigonly_pendulum = dataclasses.replace(
    eigsuff_matrix_pendulum,
    name="eigsuff_matrix_eigonly_pendulum",
    configs=_matrix_eigonly_arms("Pendulum-v1"),
)
eigsuff_matrix_eigonly_walker = dataclasses.replace(
    eigsuff_matrix_walker,
    name="eigsuff_matrix_eigonly_walker",
    configs=_matrix_eigonly_arms("D4RL-Walker2d"),
)

# The matrix arms first queued on vulcan (cancelled there, never started), on
# their own so the matrix's finished tasks are not resubmitted.
eigsuff_matrix_extra_pendulum = dataclasses.replace(
    eigsuff_matrix_pendulum,
    name="eigsuff_matrix_extra_pendulum",
    configs=_matrix_dual_arms("Pendulum-v1"),
)
eigsuff_matrix_extra_walker = dataclasses.replace(
    eigsuff_matrix_walker,
    name="eigsuff_matrix_extra_walker",
    configs=(_matrix_mbpo("D4RL-Walker2d", "R", None, "mbpo_R_true", oracle_dynamics=True),)
    + _matrix_dual_arms("D4RL-Walker2d"),
)

# MBPO faithfulness on Walker, 100k real steps. F = the critic-divergence fixes
# (official MBPO: no SAC obs normalisation, 5000 uniform-random steps, target
# entropy -3); single = the evaluated learner acts (official: one learner).
# Rollout length k at a fixed number of simulated transitions (M * k = 400 per
# real step). Diagnostics thinned for speed.
_FAITH_STEPS = 100_000
_F = {"sac.normalize_obs": False, "sac.random_steps": 5000, "sac.target_entropy": -3.0,
      "diag_every": 10_000, "probe_every": 0, "model_eval.every": 10_000}
_SINGLE = {"sac.explore_every": 1_000_000}


def _faith(label, reward="R", true=False, single=True, k=1, **kv):
    kv = {**_F, **(_SINGLE if single else {}), **kv}
    if k != 1:
        kv.update({"sac.rollout_length": k, "sac.rollouts_per_step": 400 // k})
    if true:
        kv["oracle_dynamics"] = True
    return _matrix_mbpo("D4RL-Walker2d", reward, None, label, steps=_FAITH_STEPS, **kv)


eigsuff_mbpo_faithful_walker = dataclasses.replace(
    eigsuff_matrix_walker,
    name="eigsuff_mbpo_faithful_walker",
    configs=(
        _faith("mbpoF_true_k1", true=True),
        _faith("mbpoF_true_k5", true=True, k=5),
        _faith("mbpoF_true_k20", true=True, k=20),
        _faith("mbpoF_true_k1_dual", true=True, single=False),
        _faith("mbpoF_R_k1"),
        _faith("mbpoF_R_k5", k=5),
        _faith("mbpoF_REIG_k1_dual", reward="REIG", single=False),
        dataclasses.replace(
            _matrix_sac("D4RL-Walker2d", "sac_real_100k"),
            overrides=_with(_matrix_sac("D4RL-Walker2d", "x").overrides,
                            online_steps=_FAITH_STEPS),
        ),
    ),
    time_limit="12:00:00",
    description="MBPO faithfulness, Walker2d 100k: divergence fixes x true/learned x k x single/dual learner",
)

# Official MBPO interleaving: 1 real step, then 400 one-step model rollouts and 20 SAC
# updates, the model retrained every 250 steps (block mode does all 250 steps' worth at once).
_STEP = {"steps_per_rollout": 1, "sac.rollout_freq": 1, "sac.model_train_freq": 250}
# Epinet elites: 7 index draws ranked on held-out rows, rollouts sample among the best 5.
_E7 = {"model.elite_samples": 7, "model.num_elites": 5}


def _faith_pe(label, **kv):
    """MBPO's probabilistic ensemble (model:pe, official defaults) in place of the ENN."""
    cfg = _faith(label, **kv)
    ov = tuple((k, v) for k, v in cfg.overrides if not k.startswith("model."))
    return dataclasses.replace(cfg, model="pe", overrides=ov)


eigsuff_mbpo_faithful2_walker = dataclasses.replace(
    eigsuff_mbpo_faithful_walker,
    name="eigsuff_mbpo_faithful2_walker",
    configs=(
        _faith("mbpoF_true_k1_step", true=True, **_STEP),
        _faith("mbpoF_R_k1_step", **_STEP),
        _faith_pe("mbpoF_R_k1_pe"),
        _faith_pe("mbpoF_R_k1_pe_step", **_STEP),
        _faith("mbpoF_R_k1_e7", **_E7),
        _faith("mbpoF_R_k1_e7_step", **_E7, **_STEP),
    ),
    description="MBPO faithfulness 2, Walker2d 100k: per-step interleaving x model "
    "(ENN, MBPO's 7/5 probabilistic ensemble, epinet with 7 samples / 5 elites)",
)

# Faithfulness 3: every fix stacked. Code fixes since faithful2 (apply to any new run):
# U[-1, 1] random phase (was tanh(+-1)), Walker obs-oracle reward from the mean of the
# endpoint x-velocities, eval/episode_return (official first-episode eval). Here also:
# no clipping of model next obs to the data range (official fake_env does none), and
# 105k steps = the paper's 100k after its 5k initial exploration steps.
_F3 = {"clip_obs_to_data": False, "max_steps": 105_000, "eval_first_episode": True}


eigsuff_mbpo_faithful3_walker = dataclasses.replace(
    eigsuff_mbpo_faithful_walker,
    name="eigsuff_mbpo_faithful3_walker",
    configs=(
        _faith_pe("mbpoF3_pe_step", **_STEP, **_F3),
        _faith_pe("mbpoF3_pe", **_F3),
        _faith("mbpoF3_e7_step", **_E7, **_STEP, **_F3),
        _faith("mbpoF3_true_k1_step", true=True, **_STEP, **_F3),
    ),
    description="MBPO faithfulness 3, Walker2d 105k: all fixes (per-step, PE or epinet "
    "elites, no obs clip, U[-1,1] warm-up, 2-point reward oracle, first-episode eval)",
)

# Faithfulness 4: the epinet trained like MBPO's ensemble members (offline Walker test:
# held-out D4RL medium/expert delta-obs MSE 0.50/0.75 -> 0.16/0.29; PE 0.10/0.11).
# Gaussian head with pure NLL (beta 0) and PETS logvar bounds, half-size init, batch
# 256, MBPO's early stopping (epochs until no >1% holdout gain for 5 epochs, restore
# the best weights) on a fixed 20% holdout, no elites.
_ENN_FIX = {"model.head": "gaussian", "model.beta_nll": 0.0, "model.logvar_bounds": True,
            "model.init_scale": 0.5, "model.minibatch_size": 256,
            "model.early_stop_patience": 5}

_ENN_V2 = {**_ENN_FIX, "model.epinet_loc_only": True, "model.decouple_base": True,
           "model.nll_scale": 2.0}

eigsuff_mbpo_faithful4_walker = dataclasses.replace(
    eigsuff_mbpo_faithful_walker,
    name="eigsuff_mbpo_faithful4_walker",
    configs=(
        _faith("mbpoF4_ennfix_p1", **_ENN_FIX, **_F3),
        _faith("mbpoF4_ennfix_p03", **_ENN_FIX, **{"model.prior_scale": 0.3}, **_F3),
        _faith("mbpoF4_e7", **_E7, **_F3),
        # v2 (appended: task ids stay stable). Offline Walker study: the base net
        # trained on its own NLL (decouple_base), the epinet perturbing only the mean
        # (epinet_loc_only), PETS NLL scale (nll_scale 2) -> one-sample expert error at
        # 80k rows 0.082-0.095 vs PE 0.086; a small prior keeps samples accurate.
        _faith("mbpoF4_ennv2_p01", **_ENN_V2, **{"model.prior_scale": 0.1}, **_F3),
        _faith("mbpoF4_ennv2_p03", **_ENN_V2, **{"model.prior_scale": 0.3}, **_F3),
    ),
    description="MBPO faithfulness 4, Walker2d 105k, block updates, all fixes: epinet "
    "trained like PE members (NLL, half init, MBPO early stopping; prior 1 / 0.3) vs the "
    "old epinet with elites; compare mbpoF3_pe",
)

# Recipe suite: the epinet v2 recipe (prior 0.3; Walker 100k 2543 vs PE 2463) against
# the previous epinet (7 index samples, 5 elites; Walker 1192) and MBPO's ensemble,
# MBPO with R only, k = 1, block updates. Classic control at the eigsuff budgets and
# settings; D4RL bodies at the faithful-3 settings with the official per-env target
# entropy, from scratch (105k steps, 5000 random) and jumpstarted from medium-replay
# (100k online steps, no random phase).
_SUITE_MODELS = ("ennv2", "e7", "pe")
_SUITE_TARGET_ENTROPY = {  # official MBPO examples/config/<env>/0.py
    "D4RL-HalfCheetah": -3.0,
    "D4RL-Hopper": -1.0,
    "D4RL-Walker2d": -3.0,
    "D4RL-Ant": -4.0,
}
_SUITE_MR = {
    "D4RL-HalfCheetah": "d4rl:halfcheetah-medium-replay-v2",
    "D4RL-Hopper": "d4rl:hopper-medium-replay-v2",
    "D4RL-Walker2d": "d4rl:walker2d-medium-replay-v2",
    "D4RL-Ant": "d4rl:ant-medium-replay-v2",
}


def _suite_arm(env, model, data=None):
    label = f"suite_{model}_{'mr' if data else 'scratch'}"
    if env in _SUITE_TARGET_ENTROPY:
        kv = {**_F, **_SINGLE, **_F3, "sac.target_entropy": _SUITE_TARGET_ENTROPY[env]}
        if data:
            kv.update({"sac.random_steps": 0, "max_steps": 100_000})
        cfg = _matrix_mbpo(env, "R", data, label, steps=_FAITH_STEPS, **kv)
    else:
        cfg = _matrix_mbpo(env, "R", None, label, steps=EIG_CLASSIC_STEPS[env])
    if model == "pe":
        ov = tuple((k, v) for k, v in cfg.overrides if not k.startswith("model."))
        return dataclasses.replace(cfg, model="pe", overrides=ov)
    extra = {**_ENN_V2, "model.prior_scale": 0.3} if model == "ennv2" else _E7
    return dataclasses.replace(cfg, overrides=_with(cfg.overrides, **extra))


eigsuff_recipe_suite = Experiment(
    name="eigsuff_recipe_suite",
    configs=tuple(
        _suite_arm(env, model, data)
        for env, datas in (
            ("Pendulum-v1", (None,)),
            ("MountainCarContinuous-v0", (None,)),
            *((e, (None, _SUITE_MR[e])) for e in _SUITE_TARGET_ENTROPY),
        )
        for data in datas
        for model in _SUITE_MODELS
    ),
    num_seeds=10,
    seed_shards=2,
    time_limit="12:00:00",
    memory_gb=32,
    vram_gb=8,
    description="Epinet v2 recipe vs previous epinet vs PE, MBPO R: Pendulum, "
    "MountainCarContinuous, D4RL HalfCheetah/Hopper/Walker2d/Ant x {scratch, medium-replay}",
)

_FREEZE_FIXES = {  # three ways out of the v2 frozen-model failure (2026-12-22)
    "delay": {"sac.model_after_random": True},  # official MBPO: first fit at 5000 rows
    "beta05": {"model.beta_nll": 0.5},  # temper the 1/sigma^2 NLL gradient
    "reinit": {"sac.model_reinit": True},  # no warm start: fit from init each retrain
    "both": {"sac.model_after_random": True, "model.beta_nll": 0.5},  # delay + beta05
    # round 2 (2026-12-23): delayed first fit as the base
    "delay_b025": {"sac.model_after_random": True, "model.beta_nll": 0.25},
    "delay_reinit": {"sac.model_after_random": True, "sac.model_reinit": True},
    "delay_ln": {"sac.model_after_random": True, "model.use_layer_norm": True},
    # round 3: on delay_ln
    "delay_ln_b025": {"sac.model_after_random": True, "model.use_layer_norm": True,
                      "model.beta_nll": 0.25},
    "delay_ln_b05": {"sac.model_after_random": True, "model.use_layer_norm": True,
                     "model.beta_nll": 0.5},
    # reinit with no random phase: model fits, rollouts and SAC from step 0
    "reinit_now": {"sac.model_reinit": True, "sac.random_steps": 0},
}


def _freeze_fix_arm(env, fix):
    cfg = _suite_arm(env, "ennv2")
    return dataclasses.replace(
        cfg,
        label=f"fix_ennv2_{fix}_scratch",
        overrides=_with(cfg.overrides, **_FREEZE_FIXES[fix]),
    )


# config i -> tasks 2i, 2i+1; variant-major: delay 0-7, beta05 8-15, reinit 16-23,
# both 24-31, delay_b025 32-39, delay_reinit 40-47, delay_ln 48-55, delay_ln_b025 56-63,
# delay_ln_b05 64-71, reinit_now 72-79;
# Ant (tasks 6-7, 14-15, ... every 8th pair) OOMs packed at 8 GB.
eigsuff_freeze_fix = Experiment(
    name="eigsuff_freeze_fix",
    configs=tuple(
        _freeze_fix_arm(env, fix) for fix in _FREEZE_FIXES for env in _SUITE_TARGET_ENTROPY
    ),
    num_seeds=10,
    seed_shards=2,
    time_limit="12:00:00",
    memory_gb=32,
    vram_gb=8,
    description="v2 epinet (prior 0.3) MBPO from scratch on D4RL HalfCheetah/Hopper/"
    "Walker2d/Ant with each frozen-model fix: delayed first fit, beta-NLL 0.5, reinit",
)


def _fix_eig_arm(env, beta, fix="both"):
    """A frozen-model fix with R + beta * EIG as the SAC reward; one learner, so the
    evaluated policy is the optimistic one."""
    cfg = _freeze_fix_arm(env, fix)
    return dataclasses.replace(cfg, beta=beta, label=f"fix_ennv2_{fix}_REIG{beta:g}_scratch")


# config i -> tasks 2i, 2i+1: beta 0.1 tasks 0-7, beta 1 tasks 8-15; Ant = 6-7, 14-15
eigsuff_fix_eig = dataclasses.replace(
    eigsuff_freeze_fix,
    name="eigsuff_fix_eig",
    configs=tuple(_fix_eig_arm(env, b) for b in (0.1, 1.0) for env in _SUITE_TARGET_ENTROPY),
    description="Does EIG help the fixed v2 epinet? MBPO R + beta*EIG, beta 0.1 / 1, "
    "D4RL HalfCheetah/Hopper/Walker2d/Ant from scratch",
)


# EIG on the delayed fit + layer norm model: beta 0.1 tasks 0-7, beta 1 tasks 8-15
eigsuff_fix_eig_ln = dataclasses.replace(
    eigsuff_fix_eig,
    name="eigsuff_fix_eig_ln",
    configs=tuple(
        _fix_eig_arm(env, b, "delay_ln") for b in (0.1, 1.0) for env in _SUITE_TARGET_ENTROPY
    ),
    description="Does EIG help the delayed fit + layer norm epinet? MBPO R + beta*EIG",
)

def _fix_eig_dual_arm(env, beta, fix="delay_ln_b025"):
    """EIG that acts: the explore learner (R + beta * EIG) collects every episode
    (explore_every 1); the eval learner (R) trains on the same data and is evaluated.
    The _SINGLE suite setting made the eval learner collect, so EIG never acted."""
    cfg = _fix_eig_arm(env, beta, fix)
    return dataclasses.replace(
        cfg, label=cfg.label.replace("_scratch", "_dual_scratch"),
        overrides=_with(cfg.overrides, **{"sac.explore_every": 1}),
    )


# beta 0.1 tasks 0-7, beta 1 tasks 8-15; Ant 6-7, 14-15
eigsuff_eig_dual = dataclasses.replace(
    eigsuff_fix_eig,
    name="eigsuff_eig_dual",
    configs=tuple(_fix_eig_dual_arm(env, b) for b in (0.1, 1.0) for env in _SUITE_TARGET_ENTROPY),
    description="EIG that collects the data: explore learner R + beta*EIG, eval learner R, "
    "on delayed fit + layer norm + beta-NLL 0.25",
)

# Fresh seeds (100-119) for the arm picked after looking at results; tasks 0-7, Ant 6-7
eigsuff_confirm_ln = dataclasses.replace(
    eigsuff_freeze_fix,
    name="eigsuff_confirm_ln",
    base_seed=100,
    configs=tuple(_freeze_fix_arm(env, "delay_ln") for env in _SUITE_TARGET_ENTROPY),
    description="Confirmation on fresh seeds: v2 epinet + delayed first fit + layer norm",
)
eigsuff_confirm_ln_b025 = dataclasses.replace(
    eigsuff_confirm_ln,
    name="eigsuff_confirm_ln_b025",
    configs=tuple(_freeze_fix_arm(env, "delay_ln_b025") for env in _SUITE_TARGET_ENTROPY),
    description="Confirmation on fresh seeds: delayed first fit + layer norm + beta-NLL 0.25",
)


def _pe_raw_arm(env):
    """The suite's MBPO ensemble with raw delta-obs targets, as the official bnn.py."""
    cfg = _suite_arm(env, "pe")
    return dataclasses.replace(cfg, label="suite_pe_raw_scratch",
                               overrides=_with(cfg.overrides, **{"model.raw_targets": True}))


# Why is our MBPO below the paper's on Walker2d/Hopper? Walker 0-1, Hopper 2-3
eigsuff_mbpo_gap = dataclasses.replace(
    eigsuff_freeze_fix,
    name="eigsuff_mbpo_gap",
    configs=tuple(_pe_raw_arm(env) for env in ("D4RL-Walker2d", "D4RL-Hopper")),
    description="MBPO ensemble with raw delta-obs targets (official), Walker2d/Hopper scratch",
)


def _pe_k_arm(env, k):
    """Suite ensemble with a fixed rollout length k; 400 rollout starts per step as
    official (rollout_batch_size 100k per 250 steps), so the model buffer grows with k."""
    cfg = _suite_arm(env, "pe")
    return dataclasses.replace(cfg, label=f"suite_pe_k{k}_scratch",
                               overrides=_with(cfg.overrides, **{"sac.rollout_length": k}))


# Official rollout_schedule: Hopper k 1->15 (epochs 20-150), Ant 1->25 (20-100), Walker 1.
# Fixed-k stand-ins; tasks: Hopper k3 0-1, k10 2-3, Ant k5 4-5, k15 6-7, Walker k3 8-9
eigsuff_mbpo_k = dataclasses.replace(
    eigsuff_freeze_fix,
    name="eigsuff_mbpo_k",
    configs=(_pe_k_arm("D4RL-Hopper", 3), _pe_k_arm("D4RL-Hopper", 10),
             _pe_k_arm("D4RL-Ant", 5), _pe_k_arm("D4RL-Ant", 15),
             _pe_k_arm("D4RL-Walker2d", 3)),
    description="MBPO ensemble, fixed rollout length k (official uses a k schedule on Hopper/Ant)",
)


_ROLLOUT_SCHEDULE = {"D4RL-Hopper": (20, 150, 1, 15), "D4RL-Ant": (20, 100, 1, 25)}


def _k_schedule_arm(env, model):
    """Official MBPO rollout_schedule (examples/config/<env>/0.py) on a suite arm."""
    cfg = _suite_arm(env, "pe") if model == "pe" else _freeze_fix_arm(env, "delay_ln_b025")
    return dataclasses.replace(
        cfg, label=cfg.label.replace("_scratch", "_ksched_scratch"),
        overrides=_with(cfg.overrides, **{"sac.rollout_schedule": _ROLLOUT_SCHEDULE[env]}),
    )


# tasks (4 shards of 5 seeds): PE Hopper 0-3, PE Ant 4-7, epinet Hopper 8-11, Ant 12-15
eigsuff_mbpo_ksched = dataclasses.replace(
    eigsuff_freeze_fix,
    name="eigsuff_mbpo_ksched",
    configs=tuple(_k_schedule_arm(env, m) for m in ("pe", "epinet") for env in _ROLLOUT_SCHEDULE),
    num_seeds=5,  # the model buffer holds up to M * 25 * 1000 rows (Ant): 5 seeds/process
    seed_shards=4,
    description="Official MBPO rollout-length schedule on Hopper/Ant: ensemble and our epinet",
)


# Ant's k=25 model buffer: 5 seeds/process OOM'd at 40 GB (51 GB in/out args); 2 seeds.
# tasks (10 shards of 2 seeds): PE Ant 0-9, epinet Ant 10-19
eigsuff_mbpo_ksched_ant = dataclasses.replace(
    eigsuff_mbpo_ksched,
    name="eigsuff_mbpo_ksched_ant",
    configs=tuple(_k_schedule_arm("D4RL-Ant", m) for m in ("pe", "epinet")),
    num_seeds=2,
    seed_shards=10,
)


def _sac_suite_arm(env):
    """Model-free SAC on the real env, the suite's budget (5000 random, 105k steps) and
    target entropy; standard 1 update per env step."""
    return _matrix_sac(
        env, "sac_real", random_steps=5000, online_steps=105_000,  # random steps count
        sac_target_entropy=_SUITE_TARGET_ENTROPY[env],
    )


eigsuff_sac_baseline = dataclasses.replace(
    eigsuff_freeze_fix,
    name="eigsuff_sac_baseline",
    configs=tuple(_sac_suite_arm(env) for env in _SUITE_TARGET_ENTROPY),
    description="Model-free SAC baseline for the suite, D4RL HalfCheetah/Hopper/Walker2d/Ant",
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
        eigsuff_d4rl_mbpo_nd,
        eigsuff_classic_mbpo_nd,
        eigsuff_sac_classic,
        eigsuff_pendulum_long,
        eigsuff_pendulum_long_ppo,
        eigsuff_pendulum_oracle,
        eigsuff_pendulum_sacgap,
        eigsuff_walker_planner,
        eigsuff_pendulum_sacutd,
        eigsuff_pendulum_fixed,
        eigsuff_pendulum_sac_in_model,
        eigsuff_walker_sac_in_model,
        eigsuff_walker_sacknobs,
        eigsuff_sac_in_true_sim,
        eigsuff_pendulum_sac_dyna,
        eigsuff_walker_sac_dyna,
        eigsuff_matrix_pendulum,
        eigsuff_matrix_walker,
        eigsuff_matrix_eigonly_pendulum,
        eigsuff_matrix_eigonly_walker,
        eigsuff_matrix_extra_pendulum,
        eigsuff_matrix_extra_walker,
        eigsuff_mbpo_faithful_walker,
        eigsuff_mbpo_faithful2_walker,
        eigsuff_mbpo_faithful3_walker,
        eigsuff_mbpo_faithful4_walker,
        eigsuff_recipe_suite,
        eigsuff_freeze_fix,
        eigsuff_fix_eig,
        eigsuff_fix_eig_ln,
        eigsuff_eig_dual,
        eigsuff_mbpo_gap,
        eigsuff_mbpo_k,
        eigsuff_mbpo_ksched,
        eigsuff_mbpo_ksched_ant,
        eigsuff_confirm_ln,
        eigsuff_confirm_ln_b025,
        eigsuff_sac_baseline,
    )
}
