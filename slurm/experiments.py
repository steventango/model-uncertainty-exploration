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
    mem_per_cpu="128G",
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
    mem_per_cpu="128G",
    description=(
        "plan every step, up to 1000 real steps (30h wall budget); cheap ENN "
        "(update_steps//10) + full PPO; exploit/explore x mean/sample, eig "
        "bonus throughout — exploit_mean_eig, exploit_sample_eig, "
        "explore_sample_eig, explore_mean_eig"
    ),
)

# Jumpstart (Minari offline data prefills the buffer, update before step 0) vs
# from scratch on HalfCheetah-v5 (MJX), x sample/mean model env. 5 seeds per
# task (fits the 3h queue), two seed shards per arm -> 10 seeds per arm.
minari_jumpstart = Experiment(
    name="minari_jumpstart",
    configs=tuple(
        RunConfig(
            env="HalfCheetah-v5",
            alpha=0.0,
            beta=1.0,
            mode=mode,
            bonus="eig",
            label=f"{arm}_{mode}",
            overrides=(
                ("seed", seed),
                ("max_steps", 100_000),
                ("clip_obs_to_data", True),
                *(
                    (("offline_dataset", "mujoco/halfcheetah/medium-v0"),)
                    if arm == "jumpstart"
                    else ()
                ),
            ),
        )
        for arm, mode, seed in product(
            ("jumpstart", "scratch"), ("sample", "mean"), (0, 5)
        )
    ),
    num_seeds=5,
    time_limit="3:00:00",
    mem_per_cpu="64G",
    description=(
        "HalfCheetah-v5 100k steps: Minari medium-v0 jumpstart vs scratch x "
        "sample/mean model env; eig explore-only; 2 shards x 5 seeds"
    ),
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
    mem_per_cpu="64G",
    description=(
        "D4RL HalfCheetah v2 (MuJoCo 2.1.0) 100k steps: ours / SAC prefilled / "
        "SAC from InAC / InAC x 5 datasets (+ scratch for ours, SAC)"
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
        minari_jumpstart,
        d4rl_halfcheetah_o2o,
    )
}
