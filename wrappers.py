from functools import partial

import chex
import jax
import jax.numpy as jnp
import numpy as np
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


class FlattenObservationWrapper(GymnaxWrapper):
    """Flatten the observations of the environment."""

    def __init__(self, env: environment.Environment):
        super().__init__(env)

    def observation_space(self, params) -> spaces.Box:
        assert isinstance(self._env.observation_space(params), spaces.Box), (
            "Only Box spaces are supported for now."
        )
        return spaces.Box(
            low=self._env.observation_space(params).low,
            high=self._env.observation_space(params).high,
            shape=(np.prod(self._env.observation_space(params).shape),),
            dtype=self._env.observation_space(params).dtype,
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey, params: environment.EnvParams | None = None
    ) -> tuple[chex.Array, environment.EnvState]:
        obs, state = self._env.reset(key, params)
        obs = jnp.reshape(obs, (-1,))
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: environment.EnvState,
        action: float,
        params: environment.EnvParams | None = None,
    ) -> tuple[chex.Array, environment.EnvState, float, bool, bool, dict]:
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        obs = jnp.reshape(obs, (-1,))
        info["final_observation"] = jnp.reshape(info["final_observation"], (-1,))
        return obs, state, reward, terminated, truncated, info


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


@struct.dataclass
class EpisodeRecordState:
    env_state: environment.EnvState
    next_obs: chex.Array  # the first observation of the next episode, if done
    done: bool
    episode_index: float


class EpisodeRecordWrapper(GymnaxWrapper):
    """Observe every state of an episode, spending one step on each reset.

    Observations carry episode boundary flags and `episode_index`, a uniform draw
    that is fixed within an episode.
    """

    def _observe(self, obs, index, is_first, is_last, is_terminal):
        return {
            "obs": obs,
            "episode_index": index,
            "is_first": jnp.asarray(is_first),
            "is_last": jnp.asarray(is_last),
            "is_terminal": jnp.asarray(is_terminal),
        }

    def reset(self, key, params=None):
        key, index_key = jax.random.split(key)
        obs, env_state = self._env.reset(key, params)
        index = jax.random.uniform(index_key)
        state = EpisodeRecordState(env_state, obs, jnp.asarray(False), index)
        return self._observe(obs, index, True, False, False), state

    def step(self, key, state, action, params=None):
        key, index_key = jax.random.split(key)
        next_obs, env_state, reward, terminated, truncated, info = self._env.step(
            key, state.env_state, action, params
        )
        resetting = state.done
        env_state, obs = jax.tree.map(
            partial(jnp.where, resetting),
            (state.env_state, state.next_obs),
            (env_state, info["final_observation"]),
        )
        terminated, truncated = terminated & ~resetting, truncated & ~resetting
        done = terminated | truncated
        index = jnp.where(resetting, jax.random.uniform(index_key), state.episode_index)
        obs = self._observe(obs, index, resetting, done, terminated)
        state = EpisodeRecordState(env_state, next_obs, done, index)
        info = {**info, "final_observation": obs}
        reward = jnp.where(resetting, 0.0, reward)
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
    def __init__(self, env, low=-1.0, high=1.0):
        super().__init__(env)
        self.low = low
        self.high = high

    def step(self, key, state, action, params=None):
        action = jnp.clip(
            action,
            self._env.action_space(params).low,
            self._env.action_space(params).high,
        )
        return self._env.step(key, state, action, params)


class TransformObservation(GymnaxWrapper):
    def __init__(self, env, transform_obs):
        super().__init__(env)
        self.transform_obs = transform_obs

    def reset(self, key, params=None):
        obs, state = self._env.reset(key, params)
        return self.transform_obs(obs), state

    def step(self, key, state, action, params=None):
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        info["final_observation"] = self.transform_obs(info["final_observation"])
        return self.transform_obs(obs), state, reward, terminated, truncated, info


class TransformReward(GymnaxWrapper):
    def __init__(self, env, transform_reward):
        super().__init__(env)
        self.transform_reward = transform_reward

    def step(self, key, state, action, params=None):
        obs, state, reward, terminated, truncated, info = self._env.step(
            key, state, action, params
        )
        return obs, state, self.transform_reward(reward), terminated, truncated, info


class VecEnv(GymnaxWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.reset = jax.vmap(self._env.reset, in_axes=(0, None))
        self.step = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))


@struct.dataclass
class NormalizeVecObsEnvState:
    mean: jnp.ndarray
    var: jnp.ndarray
    count: float
    env_state: environment.EnvState


class NormalizeVecObservation(GymnaxWrapper):
    def __init__(self, env):
        super().__init__(env)

    def reset(self, key, params=None):
        obs, state = self._env.reset(key, params)
        state = NormalizeVecObsEnvState(
            mean=jnp.zeros_like(obs),
            var=jnp.ones_like(obs),
            count=1e-4,
            env_state=state,
        )
        batch_mean = jnp.mean(obs, axis=0)
        batch_var = jnp.var(obs, axis=0)
        batch_count = obs.shape[0]

        delta = batch_mean - state.mean
        tot_count = state.count + batch_count

        new_mean = state.mean + delta * batch_count / tot_count
        m_a = state.var * state.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + jnp.square(delta) * state.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        state = NormalizeVecObsEnvState(
            mean=new_mean,
            var=new_var,
            count=new_count,
            env_state=state.env_state,
        )

        return (obs - state.mean) / jnp.sqrt(state.var + 1e-8), state

    def step(self, key, state, action, params=None):
        obs, env_state, reward, terminated, truncated, info = self._env.step(
            key, state.env_state, action, params
        )

        batch_mean = jnp.mean(obs, axis=0)
        batch_var = jnp.var(obs, axis=0)
        batch_count = obs.shape[0]

        delta = batch_mean - state.mean
        tot_count = state.count + batch_count

        new_mean = state.mean + delta * batch_count / tot_count
        m_a = state.var * state.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + jnp.square(delta) * state.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        state = NormalizeVecObsEnvState(
            mean=new_mean,
            var=new_var,
            count=new_count,
            env_state=env_state,
        )
        info["final_observation"] = (info["final_observation"] - state.mean) / jnp.sqrt(
            state.var + 1e-8
        )
        return (
            (obs - state.mean) / jnp.sqrt(state.var + 1e-8),
            state,
            reward,
            terminated,
            truncated,
            info,
        )


@struct.dataclass
class NormalizeVecRewEnvState:
    mean: jnp.ndarray
    var: jnp.ndarray
    count: float
    return_val: float
    env_state: environment.EnvState


class NormalizeVecReward(GymnaxWrapper):
    def __init__(self, env, gamma):
        super().__init__(env)
        self.gamma = gamma

    def reset(self, key, params=None):
        obs, state = self._env.reset(key, params)
        batch_count = obs.shape[0]
        state = NormalizeVecRewEnvState(
            mean=0.0,
            var=1.0,
            count=1e-4,
            return_val=jnp.zeros((batch_count,)),
            env_state=state,
        )
        return obs, state

    def step(self, key, state, action, params=None):
        obs, env_state, reward, terminated, truncated, info = self._env.step(
            key, state.env_state, action, params
        )
        done = terminated | truncated
        return_val = state.return_val * self.gamma * (1 - done) + reward

        batch_mean = jnp.mean(return_val, axis=0)
        batch_var = jnp.var(return_val, axis=0)
        batch_count = obs.shape[0]

        delta = batch_mean - state.mean
        tot_count = state.count + batch_count

        new_mean = state.mean + delta * batch_count / tot_count
        m_a = state.var * state.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + jnp.square(delta) * state.count * batch_count / tot_count
        new_var = M2 / tot_count
        new_count = tot_count

        state = NormalizeVecRewEnvState(
            mean=new_mean,
            var=new_var,
            count=new_count,
            return_val=return_val,
            env_state=env_state,
        )
        return (
            obs,
            state,
            reward / jnp.sqrt(state.var + 1e-8),
            terminated,
            truncated,
            info,
        )
