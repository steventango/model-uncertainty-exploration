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

DEVOTE_FIG5_ENVS = {
    "DeepSea-50": {"max_steps": 500_000, "steps_per_rollout": 8},
    "PointMaze-largespiral": {
        "max_steps": 2_500_000,
        "steps_per_rollout": 1,
        "num_envs": 32,
        "buffer_size": 1_000_000,
        # The length scale of Fig. 5; the released args have 2.5.
        "devote__length_scale": 1.0,
    },
    "cheetah-run": {
        "max_steps": 2_500_000,
        "steps_per_rollout": 1,
        "num_envs": 32,
        "buffer_size": 1_000_000,
    },
}


def _devote_fig5(methods, **seeds) -> tuple[RunConfig, ...]:
    return tuple(
        config
        for method in methods
        for env, settings in DEVOTE_FIG5_ENVS.items()
        for config in sweep(
            env=env,
            label=method,
            solver="devote",
            model_free=True,
            log_coverage=True,
            eval_every=settings["max_steps"],
            devote__method=method,
            **settings,
            **seeds,
        )
    )


devote_fig5 = Experiment(
    name="devote_fig5",
    configs=_devote_fig5(("devote", "ts"), seed=tuple(range(5))),
    num_seeds=1,
    time_limit="8:00:00",
    vram_gb=40,
    description="DEVOTE Fig. 5 coverage; 8-head methods, one seed per task",
)

devote_fig5_baselines = Experiment(
    name="devote_fig5_baselines",
    configs=_devote_fig5(("sac", "sombrl", "rnd")),
    num_seeds=5,
    time_limit="8:00:00",
    vram_gb=40,
    description="DEVOTE Fig. 5 coverage; single-head methods",
)

RND_FREEZE = {
    "released": "boot_prob=0.5",
    "prior50": "critic_prior.units=50",
    "prior1024": "critic_prior.units=1024",
    "actor192": "actor.units=192",
    "polyak005": "slow_critic_fraction=0.005",
    "entropy1": "sac.target_entropy_scale_cont=1.0",
}
rnd_freeze = Experiment(
    name="rnd_freeze",
    configs=tuple(
        config
        for env in ("PointMaze-largespiral", "cheetah-run")
        for label, overrides in RND_FREEZE.items()
        for config in sweep(
            env=env,
            label=label,
            solver="devote",
            model_free=True,
            log_coverage=True,
            devote__method="rnd",
            devote__overrides=overrides,
            **DEVOTE_FIG5_ENVS[env] | {"max_steps": 500_000, "eval_every": 500_000},
        )
    ),
    num_seeds=5,
    time_limit="2:00:00",
    vram_gb=40,
    description="Which setting freezes RND's exploration as in the paper",
)


def _prior1024(method, envs, **seeds) -> tuple[RunConfig, ...]:
    return tuple(
        config
        for env in envs
        for config in sweep(
            env=env,
            label=method,
            solver="devote",
            model_free=True,
            log_coverage=True,
            devote__method=method,
            devote__overrides="critic_prior.units=1024",
            eval_every=DEVOTE_FIG5_ENVS[env]["max_steps"],
            **DEVOTE_FIG5_ENVS[env],
            **seeds,
        )
    )


devote_rnd_prior1024 = Experiment(
    name="devote_rnd_prior1024",
    configs=_prior1024("rnd", tuple(DEVOTE_FIG5_ENVS)),
    num_seeds=5,
    time_limit="8:00:00",
    vram_gb=40,
    description="Fig. 5 RND with the prior width of the paper's table",
)
devote_ts_prior1024 = Experiment(
    name="devote_ts_prior1024",
    configs=_prior1024("ts", ("PointMaze-largespiral",), seed=tuple(range(5))),
    num_seeds=1,
    time_limit="8:00:00",
    vram_gb=40,
    description="Fig. 5 TS with the prior width of the paper's table",
)

# Every setting of the paper's hyperparameter table that the released args change.
PAPER_TABLE = (
    "critic_prior.units=1024,actor.units=192,slow_critic_fraction=0.005,discount=0.998"
)


def _fig5_variant(method, env, label, overrides, **seeds) -> tuple[RunConfig, ...]:
    return sweep(
        env=env,
        label=label,
        solver="devote",
        model_free=True,
        log_coverage=True,
        devote__method=method,
        devote__overrides=overrides,
        eval_every=DEVOTE_FIG5_ENVS[env]["max_steps"],
        **DEVOTE_FIG5_ENVS[env],
        **seeds,
    )


devote_table = Experiment(
    name="devote_table",
    configs=tuple(
        config
        for env in ("PointMaze-largespiral", "cheetah-run")
        for args in (
            ("rnd", env, "rnd_table", PAPER_TABLE),
            ("sac", env, "sac_table", PAPER_TABLE),
            ("rnd", env, "rnd_192_more", "critic_prior.units=192", 5),
            ("rnd", env, "rnd_1024_more", "critic_prior.units=1024", 5),
        )
        for config in _fig5_variant(*args[:4], seed=args[4] if len(args) > 4 else 0)
    ),
    num_seeds=5,
    time_limit="8:00:00",
    vram_gb=40,
    description="Fig. 5 with the paper's hyperparameter table, and more RND seeds",
)
devote_table_ts = Experiment(
    name="devote_table_ts",
    configs=_fig5_variant(
        "ts", "PointMaze-largespiral", "ts_table", PAPER_TABLE, seed=tuple(range(5))
    ),
    num_seeds=1,
    time_limit="8:00:00",
    vram_gb=40,
    description="Fig. 5 TS on PointMaze with the paper's hyperparameter table",
)
devote_ts_more = Experiment(
    name="devote_ts_more",
    configs=_fig5_variant(
        "ts",
        "PointMaze-largespiral",
        "ts_192_more",
        "critic_prior.units=192",
        seed=tuple(range(5, 10)),
    ),
    num_seeds=1,
    time_limit="8:00:00",
    vram_gb=40,
    description="Fig. 5 TS on PointMaze with released settings, more seeds",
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
        devote_fig5,
        devote_fig5_baselines,
        rnd_freeze,
        devote_table,
        devote_table_ts,
        devote_ts_more,
        devote_rnd_prior1024,
        devote_ts_prior1024,
    )
}
