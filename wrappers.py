import chex
import jax
import jax.numpy as jnp
from flax import struct
from gymnax.environments import environment, spaces

from compat import patch_brax_fluid

patch_brax_fluid()

# Imported after patch_brax_fluid() so brax sees the patched clip.
from brax import envs
from brax.envs.wrappers.training import EpisodeWrapper


class GymnaxWrapper:
    """Base class for Gymnax wrappers."""

    def __init__(self, env):
        self._env = env

    # provide proxy access to regular attributes of wrapped object
    def __getattr__(self, name):
        return getattr(self._env, name)


class StateReconstructionWrapper(GymnaxWrapper):
    """Base class for env-specific invert get_obs wrappers."""

    def get_state(self, obs, last_action, time, next_obs=None, params=None):
        raise NotImplementedError

    def get_reward(self, state, action, next_state, terminated, params):
        raise NotImplementedError

    def obs_to_reward_terminated(self, obs, action, next_obs, params):
        state = self.get_state(obs, action, 0)
        next_state = self.get_state(next_obs, action, 0)
        terminated = self._env.is_terminal(next_state, params)
        reward = self.get_reward(state, action, next_state, terminated, params)
        return reward, terminated


@struct.dataclass
class LogEnvState:
    env_state: environment.EnvState
    episode_returns: float
    episode_lengths: int
    returned_episode_returns: float
    returned_episode_lengths: int
    timestep: int


class LogWrapper(GymnaxWrapper):
    """Log the episode returns and lengths."""

    def __init__(self, env: environment.Environment):
        super().__init__(env)

    def reset(
        self, key: chex.PRNGKey, params: environment.EnvParams | None = None
    ) -> tuple[chex.Array, environment.EnvState]:
        obs, env_state = self._env.reset(key, params)
        state = LogEnvState(env_state, 0, 0, 0, 0, 0)
        return obs, state

    def step(
        self,
        key: chex.PRNGKey,
        state: environment.EnvState,
        action: float,
        params: environment.EnvParams | None = None,
    ) -> tuple[chex.Array, environment.EnvState, float, bool, bool, dict]:
        obs, env_state, reward, terminated, truncated, info = self._env.step(
            key, state.env_state, action, params
        )
        done = terminated | truncated
        new_episode_return = state.episode_returns + reward
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - done),
            episode_lengths=new_episode_length * (1 - done),
            returned_episode_returns=state.returned_episode_returns * (1 - done)
            + new_episode_return * done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - done)
            + new_episode_length * done,
            timestep=state.timestep + 1,
        )
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["timestep"] = state.timestep
        info["returned_episode"] = done
        return obs, state, reward, terminated, truncated, info


class BraxGymnaxWrapper:
    def __init__(self, env_name, backend="positional", episode_length=1000):
        env = envs.get_environment(env_name=env_name, backend=backend)
        env = EpisodeWrapper(env, episode_length=episode_length, action_repeat=1)
        self._env = env
        self._episode_length = episode_length

    @property
    def default_params(self):
        return environment.EnvParams(max_steps_in_episode=self._episode_length)

    def reset(self, key, params=None):
        state = self._env.reset(key)
        return state.obs, state

    def reset_env(self, key, params=None):
        state = self._env.reset(key)
        return state.obs, state

    def step(self, key, state, action, params=None):
        key, key_reset = jax.random.split(key)
        next_state = self._env.step(state, action)
        truncated = next_state.info["truncation"] > 0.5
        terminated = (next_state.done > 0.5) & ~truncated
        done = terminated | truncated
        info = {"final_observation": next_state.obs}
        reset_state = self._env.reset(key_reset)
        state_out = jax.tree_util.tree_map(
            lambda r, s: jax.lax.select(done, r, s), reset_state, next_state
        )
        obs_out = jax.lax.select(done, reset_state.obs, next_state.obs)
        return obs_out, state_out, next_state.reward, terminated, truncated, info

    def step_env(self, key, state, action, params=None):
        next_state = self._env.step(state, action)
        truncated = next_state.info["truncation"] > 0.5
        terminated = (next_state.done > 0.5) & ~truncated
        return next_state.obs, next_state, next_state.reward, terminated, {}

    def observation_space(self, params):
        return spaces.Box(
            low=-jnp.inf,
            high=jnp.inf,
            shape=(self._env.observation_size,),
        )

    def action_space(self, params):
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._env.action_size,),
        )


class ClipAction(GymnaxWrapper):
    def step(self, key, state, action, params=None):
        action = jnp.clip(
            action,
            self._env.action_space(params).low,
            self._env.action_space(params).high,
        )
        return self._env.step(key, state, action, params)


class VecEnv(GymnaxWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.reset = jax.vmap(self._env.reset, in_axes=(0, None))
        self.step = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))
