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
    beta_nll: float = 0.5
    bootstrap: Literal["none", "bernoulli", "gaussian"] = "none"
    bootstrap_noise: float = 1.0
    epinet: EpinetConfig = field(default_factory=EpinetConfig)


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
class SACConfig:
    """Soft Actor-Critic learner (sac.py), and MBPO's model rollouts (--solver mbpo).

    SAC defaults follow Haarnoja et al. 2018; MBPO defaults follow its official
    HalfCheetah config (k=1, M=400, real_ratio 0.05, rollouts every 250 env
    steps, model buffer of 1000 env steps' rollouts) except updates_per_step
    (G), 40 there.
    """

    lr: float = 3e-4
    hidden_dim: int = 256
    num_layers: int = 2
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    init_alpha: float = 1.0
    target_entropy: float | None = None  # None: -action_dim
    rollout_length: int = 1  # k, model steps per rollout
    rollouts_per_step: int = 400  # M, model rollouts per real-env step
    rollout_freq: int = 250  # real-env steps between model-rollout batches
    # Rollouts computed at once (0: all rollouts_per_step * rollout_freq). The
    # same rollouts in sequential chunks, for lower peak memory.
    rollout_chunk: int = 0
    updates_per_step: int = 20  # G, SAC gradient steps per real-env step
    real_ratio: float = 0.05  # share of each SAC batch from real data
    model_retain_steps: int = 1000  # model buffer: M * k * this transitions
    # --offline-dataset: "full" adds the offline rows to SAC's real data (rollout
    # starts and real batches); "model" fits only the world model to them, and SAC
    # samples online rows only; "inac" pretrains SAC's actor and critics on them
    # with offline InAC (inac.py, Xiao et al. 2023), then samples them as "full".
    jumpstart: Literal["full", "model", "inac"] = "full"
    # "full": SAC trains this many real-env steps' worth (rollouts and gradient
    # steps) on the offline data before the first real-env step. 0: none.
    offline_env_steps: int = 10_000
    # "inac": InAC updates, and InAC's temperature, which also starts SAC's alpha
    # (0.5: the official InAC HalfCheetah medium-replay value).
    inac_updates: int = 1_000_000
    inac_tau: float = 0.5
    # "inac": SAC tunes alpha toward the InAC policy's entropy on the offline
    # states instead of target_entropy.
    keep_inac_entropy: bool = False
    # Shrink and perturb: every soft_reset_every real-env steps, the scoped
    # learners' actor, critics and target critics move soft_reset of the way to
    # a fresh init; temperature and optimizer states are kept. 0: off.
    soft_reset: float = 0.0
    soft_reset_every: int = 12_500
    soft_reset_scope: Literal["explore", "both"] = "explore"


@dataclass(frozen=True)
class ModelEvalConfig:
    """World-model evaluation that compares across runs (model_eval.py), for
    --solver mbpo and model-based PPO: accuracy, marginal and joint NLL, and EIG-error
    ranking on held-out D4RL rows (left out of --offline-dataset), held-out rows of
    the env's uniform-coverage file, MBPO's rollout states re-simulated in the true
    engine, and the newest online transitions. Runs whenever the env step crosses a
    multiple of ``every``, and on the jumpstart update."""

    enabled: bool = False
    every: int = 1000
    heldout: int = 2000  # rows per held-out file
    rollouts: int = 1000  # rollout start states per learner (MBPO)
    samples: int = 100  # epistemic indices M
    sigma: float = 0.1  # observation-noise std, in units of the fixed scale


@dataclass(frozen=True)
class RNDConfig:
    """Random Network Distillation bonus (--explore-bonus rnd)."""

    lr: float = 1e-3
    hidden_dim: int = 64
    out_dim: int = 32
    batch_size: int = 256
    update_steps: int = 100


ModelConfig = (
    Annotated[ENNConfig, tyro.conf.subcommand("enn", default=ENNConfig())]
    | Annotated[BLRConfig, tyro.conf.subcommand("blr")]
)


@dataclass(frozen=True)
class Args:
    env: str = "Pendulum-v1"
    seed: int = 0
    num_seeds: int = 1
    alpha: float = 0.0
    beta: float = 1.0
    solver: Literal["ppo", "mbpo"] = "ppo"
    model_free: bool = False
    model_env_mode: Literal["mean", "sample"] = "sample"
    explore_bonus: Literal["std", "eig", "rnd"] = "eig"
    predict_reward_terminated: bool = False
    reset_source: Literal["env", "buffer", "init"] = "env"
    rollout_length: int | None = None
    steps_per_rollout: int | None = None
    eval_every: int | None = None
    # Parallel episodes per evaluation (None: 100). Lower it for the D4RL envs,
    # whose physics runs on CPU (environments/d4rl_remote.py).
    eval_episodes: int | None = None
    checkpoint_every: int | None = None
    uncertainty_threshold: float | None = None
    # Clip imagined observations to the per-dim range of the replay buffer.
    clip_obs_to_data: bool = False
    max_steps: int | None = None
    offline: bool = False
    dataset: str = "plant-data/visu-v27"
    # Transitions collected in --env that prefill the replay buffer: a Minari id
    # (mujoco/halfcheetah/medium-v0), d4rl:<name> (halfcheetah-medium-v2, read from
    # $D4RL_DATA_DIR) or an .hdf5 path. The agent updates on them before the first
    # real-env rollout, then keeps them alongside the online data.
    offline_dataset: str | None = None
    # Planning diagnostics (planning_diag.py) for the model-based agents: each
    # learner's return inside the learned model every diag_every real steps
    # (0 = off), and every probe_every steps (0 = off) a frozen-model probe of
    # probe_rounds extra planning budgets.
    diag_every: int = 0
    probe_every: int = 0
    probe_rounds: int = 4
    debug: bool = False
    log_dir: str | None = None
    label: str = ""
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    model_eval: ModelEvalConfig = field(default_factory=ModelEvalConfig)
    rnd: RNDConfig = field(default_factory=RNDConfig)
    model: ModelConfig = field(default_factory=ENNConfig)

    def __post_init__(self):
        if self.model_free and self.offline:
            raise ValueError("--model-free needs an online env")
        if self.model_free and self.explore_bonus == "rnd":
            raise ValueError("--explore-bonus rnd is a model-env bonus")
        if getattr(self.model, "head", None) == "categorical":
            if self.offline:
                raise ValueError(
                    "--model.head categorical needs an online Discrete env"
                )
            if self.explore_bonus == "rnd":
                raise ValueError("--explore-bonus rnd does not support Discrete obs")
        if self.solver == "mbpo":
            if self.offline or self.explore_bonus == "rnd":
                raise ValueError("--solver mbpo needs an online env and no RND")
            if self.sac.model_retain_steps < self.sac.rollout_freq:
                raise ValueError(
                    "--sac.model-retain-steps must hold one --sac.rollout-freq batch"
                )
            if not 0 <= self.sac.soft_reset <= 1:
                raise ValueError("--sac.soft-reset is a fraction in [0, 1]")
            if self.sac.jumpstart == "inac" and self.sac.inac_updates < 1:
                raise ValueError("--sac.jumpstart inac needs --sac.inac-updates >= 1")
        if self.offline_dataset is not None:
            if self.offline:
                raise ValueError("--offline-dataset jumpstarts an online run")
            if self.model.name != "enn":
                raise ValueError(
                    "--offline-dataset needs --model enn (BLR places one RBF "
                    "center per stored datapoint)"
                )
        if self.model_eval.enabled and self.offline:
            raise ValueError("--model-eval.enabled needs an online env")
        if self.diag_every or self.probe_every:
            if self.offline:
                raise ValueError("--diag-every and --probe-every need an online env")
            if self.solver == "mbpo" and self.reset_source != "env":
                # MBPO's model env params carry no buffer to reset from.
                raise ValueError(
                    "--diag-every and --probe-every with --solver mbpo need "
                    "--reset-source env"
                )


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
    m: ENNConfig | BLRConfig,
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
    d["MINIBATCH_SIZE"] = minibatch_size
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
