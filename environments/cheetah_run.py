import os

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from gymnax.environments import environment, spaces
from mujoco import rollout

ACTION_REPEAT = 2
RESET_STEPS = 200
RUN_SPEED = 10.0
COVERAGE_BOUNDS = np.array([[-5.0, 10.0], [-2.0, 4.0]])  # forward, vertical velocity


@struct.dataclass
class EnvParams(environment.EnvParams):
    max_steps_in_episode: int = 1000 // ACTION_REPEAT


@struct.dataclass
class EnvState(environment.EnvState):
    qpos: jax.Array
    qvel: jax.Array


class CheetahRun:
    """dm_control's cheetah-run with action repeat 2, simulated on the CPU by MuJoCo.

    `step` resets finished episodes inside the simulator callback, so that the 200
    settling steps of a reset are only simulated when an episode ends.
    """

    def __init__(self):
        from dm_control.suite import cheetah

        self.model = mujoco.MjModel.from_xml_string(*cheetah.get_model_and_assets())
        self.limited = self.model.jnt_limited.astype(bool)
        self.speed_sensor = self.model.sensor("torso_subtreelinvel").adr[0]
        threads = len(os.sched_getaffinity(0))
        self.pool = rollout.Rollout(nthread=threads if threads > 1 else 0)
        self.data = [mujoco.MjData(self.model) for _ in range(threads)]
        self.coverage_mask = np.ones((25, 25), dtype=bool)

    @property
    def default_params(self) -> EnvParams:
        return EnvParams()

    def _simulate(self, qpos, qvel, ctrl):
        """Integrate from (N, nq), (N, nv) under (N, T, nu); every T-step's state."""
        model = self.model
        start = np.concatenate([np.zeros((len(qpos), 1)), qpos, qvel], axis=1)
        states, sensors = self.pool.rollout(
            model, self.data, start.astype(np.float64), ctrl.astype(np.float64)
        )
        qpos, qvel = np.split(states[..., 1:], [model.nq], axis=-1)
        return qpos, qvel, sensors[..., self.speed_sensor]

    def _reset(self, uniform):
        lower, upper = self.model.jnt_range[self.limited].T
        qpos = np.tile(self.model.qpos0, (len(uniform), 1))
        qpos[:, self.limited] = lower + uniform * (upper - lower)
        ctrl = np.zeros((len(qpos), RESET_STEPS, self.model.nu))
        qpos, qvel, _ = self._simulate(qpos, np.zeros((len(qpos), self.model.nv)), ctrl)
        return qpos[:, -1], qvel[:, -1]

    def _reset_callback(self, uniform):
        batch = uniform.shape[:-1]
        qpos, qvel = self._reset(np.asarray(uniform).reshape(-1, uniform.shape[-1]))
        return (
            qpos.reshape((*batch, -1)).astype(np.float32),
            qvel.reshape((*batch, -1)).astype(np.float32),
        )

    def _step_callback(self, qpos, qvel, action, done, uniform):
        batch = done.shape
        qpos, qvel, action, uniform = (
            np.asarray(x).reshape(-1, x.shape[-1])
            for x in (qpos, qvel, action, uniform)
        )
        # A step's sensors describe the state before it, so one extra step is needed.
        ctrl = np.repeat(action[:, None], ACTION_REPEAT + 1, axis=1)
        qpos, qvel, speed = self._simulate(qpos, qvel, ctrl)
        final = qpos[:, ACTION_REPEAT - 1], qvel[:, ACTION_REPEAT - 1]
        reward = np.clip(speed[:, 1:] / RUN_SPEED, 0.0, 1.0).sum(axis=1)
        following = tuple(x.copy() for x in final)
        done = np.asarray(done).reshape(-1)
        if done.any():
            following[0][done], following[1][done] = self._reset(uniform[done])
        return tuple(
            x.reshape((*batch, *x.shape[1:])).astype(np.float32)
            for x in (*final, *following, reward)
        )

    def _uniform(self, key):
        return jax.random.uniform(key, (int(self.limited.sum()),))

    def reset(self, key, params=None):
        shapes = (jnp.zeros(self.model.nq), jnp.zeros(self.model.nv))
        qpos, qvel = jax.pure_callback(
            self._reset_callback, shapes, self._uniform(key), vmap_method="expand_dims"
        )
        return self.get_obs(qpos, qvel), EnvState(time=0, qpos=qpos, qvel=qvel)

    def step(self, key, state, action, params):
        time = state.time + 1
        truncated = time >= params.max_steps_in_episode
        qpos, qvel = jnp.zeros(self.model.nq), jnp.zeros(self.model.nv)
        *final, qpos, qvel, reward = jax.pure_callback(
            self._step_callback,
            (qpos, qvel, qpos, qvel, jnp.zeros(())),
            state.qpos,
            state.qvel,
            action,
            truncated,
            self._uniform(key),
            vmap_method="broadcast_all",
        )
        state = EnvState(time=jnp.where(truncated, 0, time), qpos=qpos, qvel=qvel)
        info = {"final_observation": self.get_obs(*final)}
        terminated = jnp.zeros_like(truncated)
        return self.get_obs(qpos, qvel), state, reward, terminated, truncated, info

    def get_obs(self, qpos, qvel):
        return jnp.concatenate([qpos[1:], qvel])

    def coverage_bin(self, obs) -> jax.Array:
        low, high = COVERAGE_BOUNDS.T
        bins = jnp.asarray(self.coverage_mask.shape)
        velocity = obs[self.model.nq - 1 :][:2]
        index = jnp.floor((velocity - low) / (high - low) * bins)
        return jnp.clip(index, 0, bins - 1).astype(jnp.int32)

    def action_space(self, params=None) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, (self.model.nu,))

    def observation_space(self, params=None) -> spaces.Box:
        return spaces.Box(-jnp.inf, jnp.inf, (self.model.nq - 1 + self.model.nv,))
