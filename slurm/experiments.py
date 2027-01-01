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

# compare OPAX and MUE on experiments where OPAX uses iCem
# plus cartpole and acrobot where OPAX did not run originally
classic_opaxicem_mue_comparison = Experiment(
    name="classic_opaxicem_mue_comparison",
    configs=(
        *sweep(
            env=("CartPole-v1", "Pendulum-v1", "Acrobot-v1"),
            label="opax_icem",
            agent="opax",
            opax__eval_envs=1,
            max_steps=5000,
        ),
        *sweep(
            env=("CartPole-v1", "Pendulum-v1", "Acrobot-v1"),
            label="mue",
            bonus="eig",
            agent="model-based",
            max_steps=5000,
        ),
    ),
    time_limit="23:59:59",
    vram_gb=40,
    description="Comparison of OPAX and MUE on OPAX' iCEM classic environments. No hyper sweep",
)

# compare OPAX and MUE on experiments where OPAX uses SAC (continuous mountain car)
# plus discrete MC, cartpole and acrobot where OPAX did not run originally
classic_opaxsac_mue_comparison = Experiment(
    name="classic_opaxsac_mue_comparison",
    configs=(
        *sweep(
            env=("MountainCar-v0", "MountainCarContinuous-v0"),
            label="opax_sac",
            agent="opax",
            opax__planner="sac",
            opax__num_ensembles=5,
            opax__hidden_dim=128,
            steps_per_rollout=200,  # plan every 200 steps like the original
            max_steps=5000,
        ),
        *sweep(
            env=("CartPole-v1", "Acrobot-v1"),
            label="opax_sac",
            agent="opax",
            opax__planner="sac",
            max_steps=5000,
        ),
        *sweep(
            env=("MountainCar-v0", "MountainCarContinuous-v0"),
            label="mue",
            bonus="eig",
            agent="model-based",
            steps_per_rollout=200,
            max_steps=5000,
        ),
        *sweep(
            env=(
                "CartPole-v1",
                "Acrobot-v1",
            ),
            label="mue",
            bonus="eig",
            agent="model-based",
            max_steps=5000,
        ),
    ),
    time_limit="2:59:59",
    description="Comparison of OPAX and MUE on OPAX' SAC classic environments. No hyper sweep",
)

classic_opax = Experiment(
    name="classic_opax",
    configs=sweep(
        env=CLASSIC_ENVS,
        label="opax_h20",
        agent="opax",
        opax__horizon=20,
    ),
    description=(
        "OPAX baseline (iCEM MPC, optimistic active exploration), horizon 20; "
        "alpha/beta/mode/bonus do not apply to OPAX"
    ),
)

# OPAX settings are the original's reacher ones (reacher_exp/hyperparams.yaml and
# active_exploration_reacher.py); only the run is shorter (original: 100k steps).
# SAC trains only once the buffer exceeds initial_states_per_update, so the policy
# is untrained for the first 3 of the 10 rollouts.
brax_reacher_opax_mue_comparison = Experiment(
    name="brax_reacher_opax_mue_comparison",
    configs=(
        *sweep(
            env="reacher",
            label="opax_sac",
            agent="opax",
            episode_length=50,
            steps_per_rollout=1000,
            max_steps=10_000,
            opax__planner="sac",
            opax__num_ensembles=5,
            opax__hidden_dim=256,
            opax__num_layers=2,
            opax__model_lr=1e-3,
            opax__model_batch_size=64,
            opax__model_epochs=50,
            opax__max_model_train_steps=6000,
            opax__reset_model=False,
            # sweep() only expands the first "__", so nested fields keep their dot;
            # network sizes are wrapped in a tuple so they are not swept over.
            **{
                "opax__sac.horizon": 10,
                "opax__sac.steps_per_model_update": 350,
                "opax__sac.train_steps": 500,
                "opax__sac.batch_size": 64,
                "opax__sac.initial_states_per_update": 2000,
                "opax__sac.actor_features": ((250, 250),),
                "opax__sac.critic_features": ((250, 250),),
                "opax__sac.reset_actor_params": True,
                "opax__sac.reset_optimizer_params_for": 5,
            },
        ),
        *sweep(
            env="reacher",
            label="mue",
            bonus="eig",
            agent="model-based",
            oracle_reward=True,
            episode_length=50,
            steps_per_rollout=1000,
            max_steps=10_000,
            # Same total model gradient steps over the run as OPAX (~40k).
            model__update_steps=4000,
        ),
    ),
    time_limit="23:59:59",
    vram_gb=40,
    description="Comparison of OPAX (SAC) and MUE on Brax reacher, 10k steps. No hyper sweep",
)

# OPAX settings the original shares between its half_cheetah_exp and swimmer_exp.
_OPAX_ICEM_BRAX = {
    "label": "opax_icem",
    "agent": "opax",
    "steps_per_rollout": 100,
    "max_steps": 5000,
    "eval_every": 500,
    "opax__planner": "icem",
    "opax__num_steps": 5,
    "opax__n_particles": 10,
    "opax__num_ensembles": 5,
    "opax__hidden_dim": 256,
    "opax__num_layers": 4,
    "opax__model_lr": 5e-5,
    "opax__model_batch_size": 64,
    "opax__model_epochs": 50,
    "opax__max_model_train_steps": 7500,
    "opax__reset_model": False,
    "opax__eval_envs": 1,
}

# opax defaults for (dm_control) halfcheetah.
# good starting points for the other envs
_OPAX_ICEM_HALFCHEETAH = {
    "opax__num_samples": 200,
    "opax__num_elites": 20,
    "opax__horizon": 10,
}

# Schedule of mujoco_h160 (plan every 100 steps of the 1000-step episode, 5 episodes).
# eval_every keeps OPAX, which plans at every eval step, from evaluating 50 times.
# The original OPAX has no inverted pendulums; they use its halfcheetah settings.
brax_opax_mue_comparison = Experiment(
    name="brax_opax_mue_comparison",
    configs=(
        *sweep(
            env="swimmer",
            **_OPAX_ICEM_BRAX,
            opax__num_samples=250,
            opax__num_elites=25,
            opax__horizon=15,
            opax__deterministic_env=False,
        ),
        *sweep(
            env=("inverted_pendulum", "inverted_double_pendulum", "halfcheetah"),
            **_OPAX_ICEM_BRAX,
            **_OPAX_ICEM_HALFCHEETAH,
        ),
        *sweep(
            env=(
                "halfcheetah",
                "swimmer",
                "inverted_pendulum",
                "inverted_double_pendulum",
            ),
            label="mue",
            bonus="eig",
            agent="model-based",
            oracle_reward=True,
            steps_per_rollout=100,
            max_steps=5000,
            eval_every=500,
            # Same total model gradient steps over the run as OPAX (~100k).
            model__update_steps=2000,
        ),
    ),
    time_limit="11:59:59",
    vram_gb=40,
    description=(
        "Comparison of OPAX (iCEM) and MUE on Brax; plan every 100 steps of the "
        "1000-step episode, 5 episodes. No hyper sweep"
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
        classic_opax,
        classic_opaxicem_mue_comparison,
        classic_opaxsac_mue_comparison,
        brax_reacher_opax_mue_comparison,
        brax_opax_mue_comparison,
        small_experiment,
    )
}
