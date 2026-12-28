from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

from batching import seed_slice
from models import WorldModel
from rnd import RND

ResetSource = Literal["env", "buffer", "init"]


def reset_weights(
    terminated: jnp.ndarray,
    truncated: jnp.ndarray,
    count: jnp.ndarray | int,
    source: ResetSource,
) -> jnp.ndarray:
    """Sampling weights over replay-buffer rows for a dataset-driven reset.

    ``terminated``/``truncated`` have shape ``(..., N)`` (any leading batch dims).
    ``count`` is the number of valid (filled) buffer entries. Returns weights of
    the same shape, normalized along the last axis:

    - ``"buffer"``: uniform over all valid rows (MBPO branching from any state).
    - ``"init"``: uniform over episode-start rows — row 0 and any row whose
      predecessor was ``done`` — i.e. the dataset's initial-state distribution.
    """
    n = terminated.shape[-1]
    valid = jnp.arange(n) < count
    if source == "buffer":
        w = jnp.broadcast_to(valid, terminated.shape).astype(jnp.float32)
    elif source == "init":
        done = terminated | truncated
        first = jnp.ones_like(done[..., :1])
        prev_done = jnp.concatenate([first, done[..., :-1]], axis=-1)
        w = (prev_done & valid).astype(jnp.float32)
    else:
        raise ValueError(f"source must be 'buffer' or 'init', got {source!r}")
    return w / w.sum(axis=-1, keepdims=True)


def data_obs_bounds(obs: jnp.ndarray, count: jnp.ndarray | int, start=0):
    """Per-dim min/max over rows ``[start, count)`` of ``obs`` ``(..., N, obs_dim)``."""
    i = jnp.arange(obs.shape[-2])
    valid = ((i >= start) & (i < count))[:, None]
    low = jnp.min(obs, axis=-2, where=valid, initial=jnp.inf)
    high = jnp.max(obs, axis=-2, where=valid, initial=-jnp.inf)
    return low, high


@struct.dataclass
class ModelEnvState(environment.EnvState):
    obs: jnp.ndarray
    terminated: jnp.ndarray
    time: int
    z: jnp.ndarray
    last_action: jnp.ndarray
    # true_sim: the real env's full state (e.g. MuJoCo's contact-solver warm
    # start, which the obs lacks), carried through the episode.
    sim: Any = None


@struct.dataclass
class ModelEnvParams:
    env_params: environment.EnvParams
    max_steps_in_episode: int = struct.field(pytree_node=False)
    model: WorldModel | None = None
    rnd: RND | None = None  # per-seed RND bonus (explore_bonus="rnd")
    alpha: float = 1.0
    beta: float = 0.0
    init_obs: jnp.ndarray | None = None  # per-seed replay buffer obs, (N, obs_dim)
    init_weights: jnp.ndarray | None = None  # per-seed reset sampling weights, (N,)
    # per-seed observed obs range, (obs_dim,) each; clips imagined obs when set
    obs_low: jnp.ndarray | None = None
    obs_high: jnp.ndarray | None = None
    # Behaviour regularization: PPO adds bc_coef * -log pi(bc_action | bc_obs)
    # over the first bc_count buffer rows (per seed); bc_coef is per config.
    bc_obs: jnp.ndarray | None = None
    bc_action: jnp.ndarray | None = None
    bc_count: jnp.ndarray | None = None
    bc_coef: float = 0.0

    def unbatched(self) -> "ModelEnvParams":
        return self.replace(env_params=seed_slice(self.env_params, 0))

    def seed_vmap_axes(self) -> "ModelEnvParams":
        """vmap ``in_axes`` prefix that maps the per-seed ``env_params``, ``model``
        subtree and ``init_obs``/``init_weights`` buffers on axis 0; every other
        dynamic field is broadcast (None)."""
        return self.replace(
            env_params=0,
            model=0,
            rnd=0,
            alpha=None,
            beta=None,
            init_obs=0,
            init_weights=0,
            obs_low=0,
            obs_high=0,
            bc_obs=0,
            bc_action=0,
            bc_count=0,
            bc_coef=None,
        )

    def config_vmap_axes(self) -> "ModelEnvParams":
        """vmap ``in_axes`` prefix that maps the per-config ``alpha``/``beta``
        reward weights on axis 0; every other dynamic field is broadcast (None)."""
        return self.replace(
            env_params=None,
            model=None,
            rnd=None,
            alpha=0,
            beta=0,
            init_obs=None,
            init_weights=None,
            obs_low=None,
            obs_high=None,
            bc_obs=None,
            bc_action=None,
            bc_count=None,
            bc_coef=0,
        )


class ModelEnvironment(environment.Environment[ModelEnvState, ModelEnvParams]):
    # False: every learner's beta is 0, so step_env skips the bonus's model forwards
    # (their product with beta is 0) and reports an uncertainty of 0.
    bonus_active = True

    def __init__(
        self,
        env: environment.Environment,
        env_params: environment.EnvParams,
        samples: int = 10,
        prediction_mode: Literal["mean", "sample"] = "mean",
        explore_bonus: Literal["std", "eig", "rnd"] = "std",
        oracle_reward_terminated: bool = True,
        reset_source: ResetSource = "env",
        max_steps_in_episode: int | None = None,
        uncertainty_threshold: float | None = None,
        halt_reward: float | None = None,
        true_step: Callable[..., jax.Array] | None = None,
        true_sim: bool = False,
    ):
        """``true_step(key, state, action, env_params) -> next obs``: plan on the true dynamics
        (the solver check); the model still supplies the exploration bonus.

        ``true_sim``: step the real env itself, its full state carried in
        ``ModelEnvState.sim`` from an env reset (reset_source "env"), with its own
        reward and termination: exactly the real env. ``true_step`` instead rebuilds
        the state from each obs, which drops state the obs lacks (MuJoCo's contact
        warm start: D4RL Walker2d's next obs differs by up to ~9 during contact)."""
        if prediction_mode not in ("mean", "sample"):
            raise ValueError(
                f"prediction_mode must be 'mean' or 'sample', got {prediction_mode!r}"
            )
        if explore_bonus not in ("std", "eig", "rnd"):
            raise ValueError(
                f"explore_bonus must be 'std', 'eig' or 'rnd', got {explore_bonus!r}"
            )
        if reset_source not in ("env", "buffer", "init"):
            raise ValueError(
                f"reset_source must be 'env', 'buffer' or 'init', got {reset_source!r}"
            )
        self._real_env = env
        self.env_params = env_params
        single_env_params = seed_slice(env_params, 0)
        self.samples = samples
        self.prediction_mode = prediction_mode
        self.explore_bonus = explore_bonus
        self.oracle_reward_terminated = oracle_reward_terminated
        self.reset_source = reset_source
        self._max_steps_override = max_steps_in_episode
        self.uncertainty_threshold = uncertainty_threshold
        self.halt_reward = halt_reward
        self.true_step = true_step
        if true_sim and reset_source != "env":
            raise ValueError("true_sim needs reset_source 'env' (a real env state)")
        self.true_sim = true_sim
        self._zero_action = jnp.zeros_like(
            env.action_space(single_env_params).sample(jax.random.key(0))
        )

    @property
    def default_params(self) -> ModelEnvParams:
        return ModelEnvParams(
            env_params=self.env_params,
            max_steps_in_episode=(
                self._max_steps_override
                if self._max_steps_override is not None
                else int(seed_slice(self.env_params, 0).max_steps_in_episode)
            ),
        )

    def step(
        self,
        key: jax.Array,
        state: ModelEnvState,
        action: float | jax.Array,
        params: ModelEnvParams | None = None,
    ) -> tuple[
        jax.Array, ModelEnvState, jax.Array, jax.Array, jax.Array, dict[Any, Any]
    ]:
        """Performs step transitions in the environment."""
        if params is None:
            params = self.default_params

        # Step
        key_step, key_reset = jax.random.split(key)
        obs_st, state_st, reward, terminated, info = self.step_env(
            key_step, state, action, params
        )
        truncated = state_st.time >= params.max_steps_in_episode
        if self.uncertainty_threshold is not None:
            # End the rollout early once the model's per-step epistemic
            # uncertainty exceeds the threshold: truncate (bootstrap through),
            # or with halt_reward, MOReL's absorbing HALT state (terminate).
            unknown = info["uncertainty"] > self.uncertainty_threshold
            if self.halt_reward is None:
                truncated = truncated | unknown
            else:
                terminated = terminated | unknown
                reward = jnp.where(unknown, self.halt_reward, reward)
        done = terminated | truncated
        obs_re, state_re = self.reset_env(key_reset, params)

        # Auto-reset environment based on termination
        state = jax.tree.map(
            lambda x, y: jax.lax.select(done, x, y), state_re, state_st
        )
        obs = jax.lax.select(done, obs_re, obs_st)

        info = {**info, "final_observation": obs_st}

        return obs, state, reward, terminated, truncated, info

    def reset(
        self, key: jax.Array, params: ModelEnvParams | None = None
    ) -> tuple[jax.Array, ModelEnvState]:
        """Performs resetting of environment."""
        if params is None:
            params = self.default_params

        # Reset
        obs, state = self.reset_env(key, params)

        return obs, state

    def step_env(
        self,
        key: jax.Array,
        state: ModelEnvState,
        action: float | jax.Array,
        params: ModelEnvParams,
    ) -> tuple[jax.Array, ModelEnvState, jax.Array, jax.Array, dict[Any, Any]]:
        model = params.model
        x = model.single_input(state.obs, action)
        mean = self.prediction_mode == "mean"
        # Epistemic index fixed per episode; distributional models also draw
        # aleatoric noise from their predictive distribution here.
        key_sample = key
        if not mean:
            key, key_sample = jax.random.split(key)
        y = model.predict_mean(x) if mean else model.predict_sample(x, state.z[0])
        sim = state.sim
        if self.true_sim:
            obs, sim, r_sim, term_sim, _ = self._real_env.step_env(
                key_sample, state.sim, action, params.env_params
            )
        elif self.true_step is None:
            obs = model.predict_next_obs(x, state.obs, state.z[0], key_sample, mean)
        else:
            obs = self.true_step(key_sample, state, action, params.env_params)
        # NOTE: the "eig" and "std" bonuses are on different scales and are NOT
        # magnitude-matched. "std" is the posterior standard deviation (linear,
        # in normalized output units) while "eig" is ½ log(1 + σ²_ep) nats
        # (logarithmic in variance). Consequently --beta is not directly
        # comparable across the two bonus types and must be retuned when
        # switching between them.
        if not self.bonus_active:
            r_intrinsic = jnp.zeros(())
        elif self.explore_bonus != "rnd":
            dims = getattr(self, "bonus_dims", ())
            if dims:  # only these next-state dims (e.g. HalfCheetah x-velocity: 8)
                r_intrinsic = model.uncertainty(
                    x, state.z, self.explore_bonus, reduce_output=False
                )[..., jnp.array(dims)].sum(-1)
            else:
                r_intrinsic = model.uncertainty(x, state.z, self.explore_bonus)

        obs_space = self._real_env.observation_space(params.env_params)
        if isinstance(obs_space, spaces.Box):
            obs = jnp.clip(obs, obs_space.low, obs_space.high)
        if params.obs_low is not None and self.true_step is None and not self.true_sim:
            # Keep imagined states inside the observed data range: sampled
            # models extrapolate unboundedly off-data and feed it back as input.
            obs = jnp.clip(obs, params.obs_low, params.obs_high)
        if self.bonus_active and self.explore_bonus == "rnd":
            # Novelty of the predicted next observation.
            r_intrinsic = params.rnd(obs)
        if self.true_sim:
            r_exploit, terminated = r_sim, term_sim
        elif self.oracle_reward_terminated:
            if hasattr(self._real_env, "obs_to_reward_terminated"):
                r_exploit, terminated = self._real_env.obs_to_reward_terminated(
                    state.obs, action, obs, params.env_params
                )
            else:
                reconstructed = self._real_env.get_state(
                    state.obs,
                    state.last_action,
                    state.time,
                    next_obs=obs,
                    params=params.env_params,
                )
                _, _, r_exploit, terminated, _ = self._real_env.step_env(
                    key, reconstructed, action, params.env_params
                )
        else:
            r_exploit = model.denormalize_reward(y[..., -2])
            terminated = jax.nn.sigmoid(y[..., -1]) > 0.5
        r = params.alpha * r_exploit + params.beta * r_intrinsic
        state = ModelEnvState(
            obs=obs,
            terminated=terminated,
            time=state.time + 1,
            z=state.z,
            last_action=jnp.asarray(action),
            sim=sim,
        )
        return obs, state, r, terminated, {"uncertainty": r_intrinsic}

    def reset_env(
        self, key: jax.Array, params: ModelEnvParams
    ) -> tuple[jax.Array, ModelEnvState]:
        model = params.model
        key, key_reset, key_z, key_idx = jax.random.split(key, 4)
        if self.reset_source == "env":
            obs, sim = self._real_env.reset_env(key_reset, params.env_params)
            sim = sim if self.true_sim else None
        else:
            # "buffer" or "init": sample a buffer row by the supplied weights.
            idx = jax.random.choice(
                key_idx, params.init_obs.shape[0], p=params.init_weights
            )
            obs = params.init_obs[idx]
            sim = None
        z = model.sample_index(key_z, self.samples)
        state = ModelEnvState(
            obs=obs,
            terminated=jnp.bool_(False),
            time=0,
            z=z,
            last_action=self._zero_action,
            sim=sim,
        )
        return obs, state

    def get_obs(self, state: ModelEnvState, params=None, key=None) -> jax.Array:
        """Applies observation function to state."""
        return state.obs

    def is_terminal(self, state: ModelEnvState, params: ModelEnvParams) -> jax.Array:
        """Check whether state transition is terminal."""
        return state.terminated

    def discount(self, state: ModelEnvState, params: ModelEnvParams) -> jax.Array:
        """Return a discount of zero if the episode has terminated."""
        return jax.lax.select(self.is_terminal(state, params), 0.0, 1.0)

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return self._real_env.num_actions

    def action_space(self, params: ModelEnvParams):
        """Action space of the environment."""
        return self._real_env.action_space(params.env_params)

    def observation_space(self, params: ModelEnvParams):
        """Observation space of the environment."""
        return self._real_env.observation_space(params.env_params)

    def state_space(self, params: ModelEnvParams):
        """State space of the environment."""
        return spaces.Dict(
            {
                "obs": self._real_env.observation_space(params.env_params),
                "terminated": spaces.Box(
                    low=False, high=True, shape=(), dtype=jnp.bool
                ),
                "time": spaces.Discrete(params.max_steps_in_episode),
            }
        )
