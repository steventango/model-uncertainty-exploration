import dataclasses
from dataclasses import dataclass, field
from itertools import product
from typing import Annotated, ClassVar, Literal

import tyro


@dataclass(frozen=True)
class EpinetConfig:
    learnable_hidden_dim: int | tuple[int, ...] = 15
    prior_hidden_dim: int | tuple[int, ...] = 5
    index_dim: int | tuple[int, ...] = 8
    num_layers: int | tuple[int, ...] = 2
    activation: str = "silu"
    prior: Literal["mlp", "rfn"] = "mlp"
    """Fixed prior: "mlp" (Osband et al.) or "rfn", a Randomized Fourier Network
    (DEVOTE, arXiv 2609.35525): an RBF-kernel GP draw per index, tanh output."""
    rfn_lengthscale: float = 1.0
    """RFN RBF lengthscale, in normalized-input units."""
    rfn_features: int = 1024
    """RFN random Fourier features per index and output."""
    input: Literal["raw", "features"] = "raw"
    """Epinet input: "raw" = learnable part sees [x, sg(base features)], prior sees x;
    "features" = both see only sg(base features) (the base net's last hidden layer)."""


@dataclass(frozen=True)
class ENNConfig:
    """Epistemic Neural Network"""

    name: ClassVar[str] = "enn"
    lr: float | tuple[float, ...] = 1e-3
    hidden_dim: int | tuple[int, ...] = 200
    activation: str = "silu"
    num_layers: int | tuple[int, ...] = 4
    l2: float | tuple[float, ...] = 0.0
    weight_decay: float | None = 1e-2
    label_smoothing: float = 0.01
    update_steps: int | tuple[int, ...] = 10000
    use_layer_norm: bool = False
    head: Literal["deterministic", "gaussian", "categorical"] = "deterministic"
    prior_scale: float = 1.0
    min_scale: float = 1e-3
    # Gaussian head: treat the scale output as a log-variance soft-clamped to
    # learned per-dim [min_logvar, max_logvar] (PETS/MBPO), instead of softplus.
    logvar_bounds: bool = False
    beta_nll: float = 0.5
    bootstrap: Literal["none", "bernoulli", "gaussian"] = "none"
    bootstrap_noise: float = 1.0
    # >0: MBPO-style elites for the epinet. Each retrain holds out min(20%, 5000)
    # random rows, then draws elite_samples indices z and keeps the num_elites with
    # the lowest held-out delta-obs MSE; sample_index draws only among those.
    elite_samples: int = 0
    num_elites: int = 5
    # Scales the base network's initial kernels (0.5 = MBPO's std 1/(2 sqrt(fan_in))).
    init_scale: float = 1.0
    # >0: MBPO's training (bnn.py) in place of update_steps: epochs over 80% of the
    # rows until none improves a fixed 20% holdout by > 1% for more than this many
    # epochs (MBPO: 5), then restore the last weights that did. Cap: max_epochs.
    early_stop_patience: int = 0
    max_epochs: int = 1000
    min_epoch_steps: int = 50  # an epoch is at least this many minibatches
    # Gaussian head: the epinet (prior + learnable) perturbs only the mean outputs.
    epinet_loc_only: bool = False
    # Gaussian head: train the base net on its own NLL and the epinet on the NLL of
    # stop_gradient(base) + epinet, so index noise never reaches the base's gradients.
    decouple_base: bool = False
    # Multiplies the Gaussian NLL. 2.0 = PETS/MBPO's (mu-y)^2 e^-logvar + logvar, the
    # scale their 0.01 logvar-bound penalty (logvar_bounds) is weighed against.
    nll_scale: float = 1.0
    # >0: model minibatch size, in place of the run's default (episode length).
    minibatch_size: int = 0
    epinet: EpinetConfig = field(default_factory=EpinetConfig)


@dataclass(frozen=True)
class PEConfig:
    """MBPO's probabilistic ensemble (models/pe.py), jannerm/mbpo defaults."""

    name: ClassVar[str] = "pe"
    num_nets: int = 7
    num_elites: int = 5
    hidden_dim: int = 200
    num_layers: int = 4
    lr: float = 1e-3
    weight_decays: tuple[float, ...] = (2.5e-5, 5e-5, 7.5e-5, 7.5e-5, 1e-4)
    batch_size: int = 256
    holdout_ratio: float = 0.2
    max_holdout: int = 5000
    max_epochs_since_update: int = 5
    max_epochs: int = 1000  # official: none (early stopping only)
    head: str = "gaussian"
    update_steps: int = 0  # unused (early stopping)
    # Ablations (official: True / False): per-member bootstrap of the training rows;
    # each member stops on its own patience instead of all stopping together.
    bootstrap: bool = True
    independent_stop: bool = False


@dataclass(frozen=True)
class BLRConfig:
    """Bayesian Linear Regression with RBF/RFF features."""

    name: ClassVar[str] = "blr"
    feature_type: Literal["rbf", "rff"] = "rbf"
    num_features: int | tuple[int, ...] = 256
    length_scale: float | tuple[float, ...] = 1.0
    num_samples: int | tuple[int, ...] = 10
    lam: float | tuple[float, ...] = 0.01
    a0: float | tuple[float, ...] = 1.0
    b0: float | tuple[float, ...] = 1.0
    update_steps: int | tuple[int, ...] = 1


@dataclass(frozen=True)
class PPOConfig:
    """PPO hyperparameters."""

    lr: float = 3e-4
    num_envs: int = 2048
    num_steps: int = 10
    total_timesteps: float = 1e7
    update_epochs: int = 4
    num_minibatches: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dim: int = 64
    num_layers: int = 2
    activation: str = "tanh"
    use_layer_norm: bool = False
    anneal_lr: bool = False
    normalize_obs: bool = True
    normalize_reward: bool = True
    clip_obs: float | None = 10.0
    clip_reward: float | None = 10.0
    debug: bool = False


@dataclass(frozen=True)
class ModelEvalConfig:
    """Cross-run model evaluation (model_eval.py): accuracy, marginal/joint NLL and
    EIG-error ranking on held-out D4RL rows (excluded from any jumpstart data), the
    uniform-coverage set, model-rollout states re-simulated in the true engine
    (MBPO), and the newest online transitions; every ``every`` env steps."""

    enabled: bool = False
    every: int = 1000
    heldout: int = 2000  # rows per held-out set
    rollouts: int = 1000  # rollout states per learner (MBPO)
    samples: int = 100  # epistemic indices M
    sigma: float = 0.1  # observation-noise std, in units of the fixed scale


@dataclass(frozen=True)
class SACConfig:
    """SAC on MBPO-style branched model rollouts (--solver mbpo).

    Defaults follow MBPO's HalfCheetah settings (k=1, M=400, real_ratio 0.05,
    rollouts every 250 env steps) except updates_per_step (G), 40 there.
    """

    lr: float = 3e-4
    hidden_dim: int = 256
    num_layers: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    init_alpha: float = 1.0
    target_entropy: float | None = None  # None: -action_dim
    rollout_length: int = 1  # k
    rollouts_per_step: int = 400  # M, model rollouts per real-env step
    rollout_freq: int = 250  # real-env steps between model-rollout batches
    # Rollouts computed per chunk (0: all rollouts_per_step * rollout_freq at
    # once). Same rollout keys, so equal up to float rounding; lower peak GPU memory.
    rollout_chunk: int = 0
    updates_per_step: int = 20  # G, SAC gradient steps per real-env step
    real_ratio: float = 0.05
    model_retain_steps: int = 1000  # model buffer = M * k * this
    # Virtual real-env steps of training for the jumpstart (offline) update.
    offline_env_steps: int = 10000
    # "full": the offline data trains the model and SAC (rollout starts, real
    # batches). "model": it only trains the model; SAC starts untrained at the
    # first online update and samples online rows only. "inac": the offline
    # data trains the model, and InAC (Xiao et al. 2023) pretrains the actor
    # and critic for inac_updates steps (temperature inac_tau, which also
    # initialises SAC's alpha); online, SAC samples all rows as in "full".
    jumpstart: Literal["full", "model", "inac"] = "full"
    inac_updates: int = 1_000_000
    inac_tau: float = 0.5  # official InAC HalfCheetah medium-replay value
    # inac jumpstart: set SAC's target entropy to the pretrained policy's mean
    # entropy on the offline data, instead of target_entropy.
    keep_inac_entropy: bool = False
    # Online updates (each rollout_freq env steps) that train the critics only,
    # actor and alpha frozen. 0: none.
    critic_warmup: int = 0
    # Online SAC actor step size relative to lr (InAC pretraining unaffected).
    actor_lr_scale: float = 1.0
    # >0: TD3+BC term on real-buffer actions, weight mean|Q| / bc_alpha (TD3+BC: 2.5).
    bc_alpha: float = 0.0
    # DEVOTE-style (2609.35525 App.): scale the explore learner's task reward by 1/S,
    # S = max(1, p95 - p5) of the eval learner's Q on buffer states (cheap one-critic variant).
    explore_value_norm: bool = False
    # Hard reset of the explore learner (actor, critics, temperature, optimizers) at
    # the start of every online SAC round, as the PPO solver re-solves each round.
    explore_reset: bool = False
    # Diagnostic (HalfCheetah obs): log the online data's root angle / forward velocity.
    log_pose: bool = False
    # Linear decay of the explore learner's beta to 0 over this many online env
    # steps (0: constant beta). Strong EIG early, task reward later.
    beta_decay_steps: int = 0
    # The explore learner collects one episode in every explore_every; the eval
    # learner (sampled actions) collects the others. Episodes = explore_block rounds.
    explore_every: int = 1
    explore_block: int = 4
    # Restrict the bonus to these next-state dims (empty: all). HalfCheetah x-velocity: 8.
    bonus_dims: tuple[int, ...] = ()
    # Anchor the explore actor to the eval learner's mean action: TD3+BC-style
    # weight stop_grad(mean|Q|) * explore_anchor on ||tanh(mu) - a_eval||^2 (0: off).
    explore_anchor: float = 0.0
    # SAC entropy target of the explore learner only (None: the shared target_entropy).
    explore_target_entropy: float | None = None
    # Soft resets (DEVOTE eq. 5, Nikishin et al. 2022): every soft_reset_every online
    # env steps, actor/critic/target <- (1 - soft_reset) * theta + soft_reset * theta_0
    # with a fresh theta_0 (optimizers and temperature kept). 0: off. Scope: the explore
    # learner only, or both learners.
    soft_reset: float = 0.0
    soft_reset_every: int = 12_500
    soft_reset_scope: Literal["explore", "both"] = "explore"
    # Value-gated bonus: beta * w(s) with w = clip((Q_eval(s, pi_eval(s)) - q_lo) /
    # (q_hi - q_lo), 0, 1), q_lo / q_hi the eval critic's gate_lo_pct / 95th percentiles
    # over buffer states: information gain only where the task value is high.
    eig_value_gate: bool = False
    gate_lo_pct: float = 50.0
    # Reward-scaled bonus: the explore learner's beta is multiplied by max(0, mean task
    # reward of the latest real rollout) per seed, so --beta acts as kappa, the bonus
    # as a fraction of the reward the agent already earns (near 0 early).
    beta_reward_scale: bool = False
    deterministic_eval: bool = True
    # Official MBPO: n_initial_exploration_steps uniform-random real steps (5000)
    # before any SAC training. 0: SAC acts and trains from the first step.
    random_steps: int = 0
    # Normalise SAC's obs by the real buffer's mean/std (official MBPO: off).
    normalize_obs: bool = True
    # >0: retrain the model only every this many online env steps, not every
    # update. With --steps-per-rollout 1 and --sac.rollout-freq 1 this is official
    # MBPO's per-step interleaving: 1 real step, M*k model steps, G SAC updates,
    # the model retrained every 250 steps (SAC metrics are logged then too).
    model_train_freq: int = 0


@dataclass(frozen=True)
class RNDConfig:
    """Random Network Distillation bonus (--explore-bonus rnd)."""

    lr: float = 1e-3
    hidden_dim: int = 64
    out_dim: int = 32
    batch_size: int = 256
    update_steps: int = 100


@dataclass(frozen=True)
class TDMPC2Config:
    """TD-MPC2 planning (--solver tdmpc2): MPPI with a policy prior and a terminal Q.

    ``latent``: plan in TD-MPC2's own implicit latent model (encoder, latent
    dynamics, reward, termination) trained jointly with Q; otherwise plan in our
    world model in observation space. Defaults: the TD-MPC2 hyperparameter table
    (arXiv 2310.16828) and the official config.yaml (5M model), except gamma and
    the seed steps, which match the repo's other solvers (see below).
    """

    latent: bool = False
    # Planning (MPPI)
    horizon: int = 3
    iterations: int = 6
    num_samples: int = 512
    num_pi_trajs: int = 24
    num_elites: int = 64
    min_std: float = 0.05
    max_std: float = 2.0
    temperature: float = 0.5
    # "cem": PETS's planner (Chua et al. 2018, official handful-of-trials code):
    # truncated-normal CEM over [-1, 1] actions, mean/var smoothed by cem_alpha,
    # initial std cem_init_std (range/4), executes the final mean's first action.
    # PETS: horizon 30, num_samples 500, num_elites 50, iterations 5,
    # num_pi_trajs 0, no terminal value, num_particles 20.
    planner: Literal["mppi", "cem"] = "mppi"
    cem_alpha: float = 0.1
    cem_init_std: float = 0.5
    # Model samples (epistemic indices) per candidate, each fixed over the
    # horizon (PETS's TS-inf); the candidate's value is their mean.
    num_particles: int = 1
    # Bootstrap the plan with the learned Q (TD-MPC2). False: the undiscounted
    # sum of model rewards over the horizon (PETS); Q and pi still train.
    terminal_value: bool = True
    # Policy prior
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    entropy_coef: float = 1e-4
    # Q ensemble, discrete regression in symlog space
    num_q: int = 5
    dropout: float = 0.01
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    mlp_dim: int = 512
    # Latent model (latent=True)
    latent_dim: int = 512
    enc_dim: int = 256
    num_enc_layers: int = 2
    simnorm_dim: int = 8
    enc_lr_scale: float = 0.3
    rho: float = 0.5  # temporal weight of the H-step losses
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    termination_coef: float = 1.0
    # Optimisation
    lr: float = 3e-4
    grad_clip_norm: float = 20.0
    tau: float = 0.01  # EMA of the target Qs and of the policy loss's Q scale
    value_coef: float = 0.1
    batch_size: int = 256
    updates_per_step: float = 1.0  # update-to-data ratio
    # The paper sets gamma = clip((T/5 - 1) / (T/5), 0.95, 0.995) (0.995 for
    # T = 1000) and max(5T, 1000) uniform-random seed steps followed by that
    # many updates at once; here gamma matches SAC/MBPO/PPO and acting plans
    # from the first step (seed_steps > 0 restores a uniform-random phase).
    gamma: float = 0.99
    seed_steps: int = 0
    # Gradient steps of the jumpstart (offline) update; the model always trains.
    offline_updates: int = 0


ModelConfig = (
    Annotated[ENNConfig, tyro.conf.subcommand("enn", default=ENNConfig())]
    | Annotated[BLRConfig, tyro.conf.subcommand("blr")]
    | Annotated[PEConfig, tyro.conf.subcommand("pe")]
)


@dataclass(frozen=True)
class Args:
    env: str = "Pendulum-v1"
    seed: int = 0
    num_seeds: int = 1
    alpha: float = 0.0
    beta: float = 1.0
    # Uncertainty weight in the eval policy's model reward (explore uses --beta).
    # Negative is MOPO-style pessimism: r - |eval_beta| * u(s, a).
    eval_beta: float = 0.0
    # Behaviour cloning weight in the eval policy's PPO loss (TD3+BC-style):
    # + eval_bc_coef * -log pi(a | s) over buffer (s, a). 0 disables.
    eval_bc_coef: float = 0.0
    solver: Literal["ppo", "mbpo", "tdmpc2"] = "ppo"
    model_free: bool = False
    model_env_mode: Literal["mean", "sample"] = "sample"
    explore_bonus: Literal["std", "eig", "rnd"] = "eig"
    predict_reward_terminated: bool = False
    # Solver check: model rollouts step the true simulator instead of the learned
    # model (same starts, horizon, reward and solver); the model still trains and
    # supplies the exploration bonus.
    oracle_dynamics: bool = False
    reset_source: Literal["env", "buffer", "init"] = "env"
    rollout_length: int | None = None
    steps_per_rollout: int | None = None
    eval_every: int | None = None
    # Episodes per evaluation (run in parallel). Lower it for the D4RL envs,
    # whose physics runs on CPU (environments/d4rl_remote.py).
    eval_episodes: int = 100
    # Also log eval/episode_return: each eval env's first episode from reset only
    # (official MBPO/softlearning; eval/mean_return averages every episode completed
    # in the window, over-weighting envs that fall early).
    eval_first_episode: bool = False
    checkpoint_every: int | None = None
    uncertainty_threshold: float | None = None
    # MOReL-style HALT: crossing --uncertainty-threshold terminates the imagined
    # episode with this reward instead of truncating it (truncation bootstraps
    # through, so it does not penalize leaving the data).
    halt_reward: float | None = None
    # Clip imagined observations to the per-dim range of the replay buffer.
    clip_obs_to_data: bool = False
    max_steps: int | None = None
    offline: bool = False
    dataset: str = "plant-data/visu-v27"
    # Dataset collected in --env that prefills the replay buffer: the agent
    # updates on it before the first real-env rollout, then keeps it alongside
    # the online data. A Minari id (mujoco/halfcheetah/medium-v0, for
    # HalfCheetah-v5) or a raw D4RL file, d4rl:halfcheetah-medium-v2 or a .hdf5
    # path (for D4RL-HalfCheetah; files in $D4RL_DATA_DIR, default ~/data/d4rl_raw).
    offline_dataset: str | None = None
    # Planning-loop diagnostics (planning_diag.py): the learners' return inside the
    # learned model every diag_every real steps (0 = off), and every probe_every
    # steps (0 = off) a frozen-model probe of probe_rounds extra planning budgets.
    diag_every: int = 0
    probe_every: int = 0
    probe_rounds: int = 4
    debug: bool = False
    log_dir: str | None = None
    label: str = ""
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    tdmpc2: TDMPC2Config = field(default_factory=TDMPC2Config)
    model_eval: ModelEvalConfig = field(default_factory=ModelEvalConfig)
    rnd: RNDConfig = field(default_factory=RNDConfig)
    model: ModelConfig = field(default_factory=ENNConfig)

    def __post_init__(self):
        if self.model_free and self.offline:
            raise ValueError("--model-free needs an online env")
        if self.offline_dataset is not None:
            if self.offline:
                raise ValueError("--offline-dataset jumpstarts an online run")
            if self.model_free:
                raise ValueError("--offline-dataset needs a model-based agent")
            if self.model.name not in ("enn", "pe"):
                raise ValueError(
                    "--offline-dataset needs --model enn or pe (BLR places one RBF "
                    "center per stored datapoint)"
                )
        if self.solver == "mbpo" and (
            self.model_free or self.offline or self.explore_bonus == "rnd"
        ):
            raise ValueError(
                "--solver mbpo needs an online model-based run without RND"
            )
        if self.solver == "tdmpc2" and (
            self.model_free
            or self.offline
            or self.explore_bonus == "rnd"
            or self.reset_source != "env"
            or self.uncertainty_threshold is not None
            or self.eval_bc_coef
        ):
            raise ValueError(
                "--solver tdmpc2 needs an online model-based run without RND, "
                "dataset resets, uncertainty truncation or eval BC"
            )
        if self.halt_reward is not None and self.uncertainty_threshold is None:
            raise ValueError("--halt-reward needs --uncertainty-threshold")
        if self.model_free and self.explore_bonus == "rnd":
            raise ValueError("--explore-bonus rnd is a model-env bonus")
        if getattr(self.model, "head", None) == "categorical":
            if self.offline:
                raise ValueError(
                    "--model.head categorical needs an online Discrete env"
                )
            if self.explore_bonus == "rnd":
                raise ValueError("--explore-bonus rnd does not support Discrete obs")


def candidate_configs(m):
    """Expand tuple fields into all scalar candidate configs (Cartesian product).

    Returns a tuple of configs where every field is a single committed value.
    If no field is a tuple, returns a 1-tuple containing the original config unchanged.

    Example:
        candidate_configs(BLRConfig(length_scale=(0.5, 1.0, 3.0), num_features=64))
        # → (BLRConfig(length_scale=0.5, num_features=64),
        #    BLRConfig(length_scale=1.0, num_features=64),
        #    BLRConfig(length_scale=3.0, num_features=64))
    """
    axes = {
        f.name: getattr(m, f.name)
        if isinstance(getattr(m, f.name), tuple)
        else (getattr(m, f.name),)
        for f in dataclasses.fields(m)
    }
    return tuple(
        dataclasses.replace(m, **dict(zip(axes.keys(), combo)))
        for combo in product(*axes.values())
    )


def model_config_dict(
    m: ENNConfig | BLRConfig | PEConfig,
    *,
    max_data: int,
    minibatch_size: int,
) -> dict:
    """Convert a committed (scalar) model config to the UPPERCASE dict the registry expects.

    Injects the runtime-derived key MINIBATCH_SIZE. For BLR with RBF features,
    NUM_FEATURES is overridden to max_data (the dataset buffer size) because the
    RBF bank places one center per stored datapoint.
    """
    d: dict = {k.upper(): v for k, v in dataclasses.asdict(m).items()}
    d["MINIBATCH_SIZE"] = getattr(m, "minibatch_size", 0) or minibatch_size
    if isinstance(m, BLRConfig) and m.feature_type == "rbf":
        d["NUM_FEATURES"] = max_data
    return d


def ppo_config_dict(
    p: PPOConfig,
    *,
    env_name: str,
    seed: int,
    offline: bool,
    discrete_obs: bool = False,
) -> dict:
    """Convert PPO config to the UPPERCASE dict ppo.py expects.

    Computes derived keys NUM_UPDATES and MINIBATCH_SIZE from the tunable base
    keys so that overriding e.g. --ppo.num-envs automatically re-derives them.
    Observation normalization is disabled for Discrete (index) observations.
    """
    d: dict = {k.upper(): v for k, v in dataclasses.asdict(p).items()}
    if not offline:
        d["ENV_NAME"] = env_name
    d["SEED"] = seed
    d["NUM_UPDATES"] = int(d["TOTAL_TIMESTEPS"]) // d["NUM_STEPS"] // d["NUM_ENVS"]
    d["MINIBATCH_SIZE"] = d["NUM_ENVS"] * d["NUM_STEPS"] // d["NUM_MINIBATCHES"]
    d["NORMALIZE_OBS"] = d["NORMALIZE_OBS"] and not discrete_obs
    return d
