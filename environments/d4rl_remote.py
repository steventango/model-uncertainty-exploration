"""D4RL tasks on the physics they were recorded with: MuJoCo 2.1.0 in a subprocess.

D4RL's datasets replay exactly only under the pre-2.1.1 engine (mujoco-py 2.1.2.14
+ MuJoCo 2.1.0): later MuJoCo compiles capsule inertias differently (2.1.1) and
generates capsule-plane contacts differently (after 3.1.6), so MJX can't
reproduce them. These envs keep reset, observation, reward and termination in
JAX and send only the physics step to that engine through ``jax.pure_callback``,
so they work under ``jit``/``vmap``/``scan`` like the Brax envs. The old engine runs
on one CPU core (~7k env steps/s per process), which is negligible next to model
training in a model-based run.

Physics state is float64 in the engine. To keep it float64 across steps without
``jax_enable_x64``, the JAX-side state carries each value as three float32 parts
whose sum is exactly the float64 value (24 bits each; two parts give only ~48 of
float64's 53, and HalfCheetah's contact dynamics amplify that rounding to O(1)
within a few hundred steps). The server is stateless, so a JAX rollout
reproduces one continuous float64 simulation bit for bit.

Setup: ``scripts/setup_d4rl_mujoco_py.sh`` (python found via
``$D4RL_MUJOCO_PY_PYTHON``, default ``~/.venvs/d4rl-mujoco-py/bin/python``).
"""

import atexit
import json
import os
import struct
import subprocess
import threading

import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct as flax_struct
from gymnax.environments import environment, spaces

_HERE = os.path.dirname(os.path.abspath(__file__))
_SERVER_SCRIPT = os.path.join(_HERE, "d4rl_mujoco_py_server.py")
_D4RL_ASSETS = os.path.join(_HERE, "assets", "d4rl")
# Gymnasium's half_cheetah.xml is byte-identical to the gym 0.21 one D4RL used.
_GYM_ASSETS = os.path.join(
    os.path.dirname(gymnasium.__file__), "envs", "mujoco", "assets"
)
PYTHON_ENV_VAR = "D4RL_MUJOCO_PY_PYTHON"
WORKERS_ENV_VAR = "D4RL_ENGINE_WORKERS"
"""Engine processes per env (rows of a batch are split across them); default
the CPUs this process may use (Slurm's allocation), capped at 8."""
_DEFAULT_PYTHON = os.path.expanduser("~/.venvs/d4rl-mujoco-py/bin/python")


class _PhysicsServer:
    """A stateless MuJoCo 2.1.0 subprocess: rows of
    [qpos, qvel, qacc_warmstart, ctrl, after_reset] → [qpos, qvel, qacc_warmstart]."""

    def __init__(self, xml_path, frame_skip):
        python = os.environ.get(PYTHON_ENV_VAR, _DEFAULT_PYTHON)
        if not os.path.exists(python):
            raise FileNotFoundError(
                f"No mujoco-py python at {python}: run scripts/setup_d4rl_mujoco_py.sh "
                f"or set ${PYTHON_ENV_VAR}."
            )
        mujoco_path = os.environ.get(
            "MUJOCO_PY_MUJOCO_PATH", os.path.expanduser("~/.mujoco/mujoco210")
        )
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = ":".join(
            p
            for p in (os.path.join(mujoco_path, "bin"), env.get("LD_LIBRARY_PATH"))
            if p
        )
        env["MUJOCO_PY_FORCE_CPU"] = "1"  # physics only; skips the GPU-render build
        self._proc = subprocess.Popen(
            [python, "-I", _SERVER_SCRIPT, xml_path, str(frame_skip)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._stdin, self._stdout = self._proc.stdin, self._proc.stdout
        header = self._stdout.readline()
        if not header:
            raise RuntimeError(f"mujoco-py server failed to start ({python})")
        self.info = json.loads(header)
        self._width_out = self.info["nq"] + 2 * self.info["nv"]
        self._lock = threading.Lock()  # callbacks may arrive from several threads
        atexit.register(self.close)

    def send(self, rows: np.ndarray) -> int:
        rows = np.ascontiguousarray(rows, np.float64)
        self._stdin.write(struct.pack("<q", rows.shape[0]) + rows.tobytes())
        self._stdin.flush()
        return rows.shape[0]

    def recv(self, n: int) -> np.ndarray:
        out = self._stdout.read(n * self._width_out * 8)
        if len(out) != n * self._width_out * 8:
            raise RuntimeError("mujoco-py server died mid-step")
        return np.frombuffer(out, np.float64).reshape(n, self._width_out)

    def step(self, rows: np.ndarray) -> np.ndarray:
        with self._lock:
            return self.recv(self.send(rows))

    def close(self):
        if self._proc.poll() is None:
            self._stdin.close()
            self._proc.wait(timeout=10)


class _ServerPool:
    """Several engine processes; a batch's rows are split across them and
    stepped in parallel (each row is independent, so results are identical)."""

    def __init__(self, xml_path, frame_skip, workers=None):
        if workers is None:
            workers = int(
                os.environ.get(WORKERS_ENV_VAR, min(8, len(os.sched_getaffinity(0))))
            )
        self._servers = [
            _PhysicsServer(xml_path, frame_skip) for _ in range(max(1, workers))
        ]
        self.info = self._servers[0].info
        self._lock = threading.Lock()

    def step(self, rows: np.ndarray) -> np.ndarray:
        chunks = np.array_split(rows, min(len(self._servers), len(rows)))
        with self._lock:
            sent = [srv.send(c) for srv, c in zip(self._servers, chunks)]
            outs = [srv.recv(n) for srv, n in zip(self._servers, sent)]
        return np.concatenate(outs)


@flax_struct.dataclass
class D4RLState:
    # (3, nq + 2 nv) float32: exact parts of float64 [qpos, qvel, qacc_warmstart].
    # The warm start belongs to the state: MuJoCo 2.1.0's solver result depends on it.
    phys: jnp.ndarray
    time: jnp.ndarray


_PARTS = 3


def split64(x: np.ndarray) -> np.ndarray:
    """float64 (..., n) -> float32 (..., 3, n) whose float64 sum is exactly x."""
    parts = []
    for _ in range(_PARTS):
        part = x.astype(np.float32)
        parts.append(part)
        x = x - part  # exact in float64
    return np.stack(parts, axis=-2)


def join64(parts: np.ndarray) -> np.ndarray:
    """Inverse of :func:`split64`; sums smallest first."""
    parts = np.asarray(parts, np.float64)
    return parts[..., 2, :] + parts[..., 1, :] + parts[..., 0, :]


class D4RLRemoteEnv:
    """Gymnax-style env (the :class:`BraxGymnaxWrapper` interface) on the remote engine."""

    frame_skip: int
    episode_length: int
    # D4RL's rlkit NormalizedBoxEnv: actions in [-1, 1] mapped onto ctrlrange.
    normalized_box: bool = False

    def __init__(self, xml_path):
        self._server = _ServerPool(xml_path, self.frame_skip)
        info = self._server.info
        self.nq, self.nv, self.nu = info["nq"], info["nv"], info["nu"]
        self.dt = info["dt"]
        self._init_qpos = jnp.asarray(info["qpos0"], jnp.float32)
        self._init_qvel = jnp.zeros(self.nv, jnp.float32)
        self._ctrlrange = np.asarray(info["ctrlrange"], np.float32)

    # ---- per-task hooks (ported from the D4RL / gym 0.21 env code) ----
    def _reset_qpos_qvel(self, key):
        raise NotImplementedError

    def _get_obs(self, qpos, qvel):
        raise NotImplementedError

    def _get_reward_terminated(self, state, next_state, action):
        raise NotImplementedError

    # ---- physics ----
    def _host_step(self, packed):
        packed = np.asarray(packed)
        batch, w = packed.shape[:-1], packed.shape[-1]
        n2 = self.nq + 2 * self.nv
        p = packed.reshape(-1, w)
        state64 = join64(p[:, : _PARTS * n2].reshape(-1, _PARTS, n2))
        action, flag = p[:, _PARTS * n2 : -1], p[:, -1:]
        ctrl = self._ctrl(action).astype(np.float64)
        out = self._server.step(np.concatenate([state64, ctrl, flag], axis=1))
        return split64(out).reshape(*batch, _PARTS, n2)

    def _ctrl(self, action: np.ndarray) -> np.ndarray:
        """Host-side, in float32 numpy exactly as the recording env computed it
        (XLA could fuse the same expression into FMAs and change the last bit)."""
        if not self.normalized_box:
            return action  # gym mujoco_env: ctrl = action
        lb, ub = self._ctrlrange[:, 0], self._ctrlrange[:, 1]
        scaled = lb + (action + np.float32(1.0)) * np.float32(0.5) * (ub - lb)
        return np.clip(scaled, lb, ub)

    def _physics_step(self, phys, ctrl, after_reset):
        packed = jnp.concatenate(
            [
                phys.reshape(-1),
                ctrl.astype(jnp.float32),
                after_reset[None].astype(jnp.float32),
            ]
        )
        return jax.pure_callback(
            self._host_step,
            jax.ShapeDtypeStruct(phys.shape, jnp.float32),
            packed,
            vmap_method="expand_dims",
        )

    @staticmethod
    def qpos_qvel(phys, nq, nv):
        x = (
            phys[2] + phys[1] + phys[0]
        )  # float32 for obs/reward; exact sum lives in the engine
        return x[:nq], x[nq : nq + nv]

    # ---- gymnax interface ----
    @property
    def default_params(self):
        return environment.EnvParams(max_steps_in_episode=self.episode_length)

    def reset(self, key, params=None):
        qpos, qvel = self._reset_qpos_qvel(key)
        # gym's reset (sim.reset, then set_state) zeroes the warm start.
        hi = jnp.concatenate([qpos, qvel, jnp.zeros(self.nv)])
        phys = jnp.stack([hi] + [jnp.zeros_like(hi)] * (_PARTS - 1))
        state = D4RLState(phys=phys, time=jnp.zeros((), jnp.int32))
        return self._get_obs(qpos, qvel), state

    reset_env = reset

    def step_env(self, key, state, action, params=None):
        phys = self._physics_step(state.phys, action, state.time == 0)
        next_state = D4RLState(phys=phys, time=state.time + 1)
        reward, terminated = self._get_reward_terminated(state, next_state, action)
        obs = self._get_obs(*self.qpos_qvel(phys, self.nq, self.nv))
        return obs, next_state, reward, terminated, {}

    def step(self, key, state, action, params=None):
        next_obs, next_state, reward, terminated, _ = self.step_env(
            key, state, action, params
        )
        truncated = (next_state.time >= self.episode_length) & ~terminated
        done = terminated | truncated
        info = {"final_observation": next_obs}
        reset_obs, reset_state = self.reset(key, params)
        state_out = jax.tree_util.tree_map(
            lambda r, s: jnp.where(done, r, s), reset_state, next_state
        )
        obs_out = jnp.where(done, reset_obs, next_obs)
        return obs_out, state_out, reward, terminated, truncated, info

    def observation_space(self, params):
        obs = jax.eval_shape(
            lambda: self._get_obs(jnp.zeros(self.nq), jnp.zeros(self.nv))
        )
        return spaces.Box(low=-jnp.inf, high=jnp.inf, shape=obs.shape)

    def action_space(self, params):
        if self.normalized_box:
            lo, hi = -np.ones(self.nu, np.float32), np.ones(self.nu, np.float32)
        else:
            lo, hi = self._ctrlrange[:, 0], self._ctrlrange[:, 1]
        return spaces.Box(low=jnp.asarray(lo), high=jnp.asarray(hi), shape=(self.nu,))


class D4RLHalfCheetah(D4RLRemoteEnv):
    """gym 0.21 HalfCheetah-v3 (D4RL halfcheetah-*-v2): obs = [qpos[1:], qvel]."""

    frame_skip = 5
    episode_length = 1000

    def __init__(self):
        super().__init__(os.path.join(_GYM_ASSETS, "half_cheetah.xml"))

    def _reset_qpos_qvel(self, key):
        k_qpos, k_qvel = jax.random.split(key)
        qpos = self._init_qpos + jax.random.uniform(
            k_qpos, (self.nq,), minval=-0.1, maxval=0.1
        )
        qvel = self._init_qvel + 0.1 * jax.random.normal(k_qvel, (self.nv,))
        return qpos, qvel

    def _get_obs(self, qpos, qvel):
        return jnp.concatenate([qpos[1:], qvel])

    def _get_reward_terminated(self, state, next_state, action):
        # (x_after - x_before) / dt, differenced part by part for precision.
        dx = jnp.sum(next_state.phys[:, 0] - state.phys[:, 0])
        reward = dx / self.dt - 0.1 * jnp.sum(jnp.square(action))
        return reward, jnp.bool_(False)


class _D4RLHealthyLocomotion(D4RLRemoteEnv):
    """gym 0.21 Hopper-v3 / Walker2d-v3 (D4RL hopper-*-v2, walker2d-*-v2, wrapped in
    rlkit's NormalizedBoxEnv): obs = [qpos[1:], clip(qvel, -10, 10)]; reward =
    x_vel + 1 (healthy) - 1e-3 |a|^2; terminates when unhealthy; frame_skip 4;
    reset noise U(+-5e-3) on qpos and qvel. XMLs are gym 0.21's (Gymnasium's differ)."""

    frame_skip = 4
    episode_length = 1000
    normalized_box = True
    xml = ""
    healthy_z = (0.0, float("inf"))
    healthy_angle = (0.0, 0.0)
    healthy_state = None  # Hopper: all of state_vector()[2:] in (-100, 100)

    def __init__(self):
        super().__init__(os.path.join(_D4RL_ASSETS, self.xml))

    def _reset_qpos_qvel(self, key):
        k_qpos, k_qvel = jax.random.split(key)
        qpos = self._init_qpos + jax.random.uniform(
            k_qpos, (self.nq,), minval=-5e-3, maxval=5e-3
        )
        qvel = self._init_qvel + jax.random.uniform(
            k_qvel, (self.nv,), minval=-5e-3, maxval=5e-3
        )
        return qpos, qvel

    def _get_obs(self, qpos, qvel):
        return jnp.concatenate([qpos[1:], jnp.clip(qvel, -10.0, 10.0)])

    def _get_reward_terminated(self, state, next_state, action):
        dx = jnp.sum(next_state.phys[:, 0] - state.phys[:, 0])
        a = jnp.clip(action, -1.0, 1.0)  # NormalizedBoxEnv; ctrlrange is [-1, 1]
        reward = dx / self.dt + 1.0 - 1e-3 * jnp.sum(jnp.square(a))
        qpos, qvel = self.qpos_qvel(next_state.phys, self.nq, self.nv)
        z, angle = qpos[1], qpos[2]
        healthy = (self.healthy_z[0] < z) & (z < self.healthy_z[1])
        healthy &= (self.healthy_angle[0] < angle) & (angle < self.healthy_angle[1])
        if self.healthy_state is not None:
            sv = jnp.concatenate([qpos, qvel])[2:]
            healthy &= jnp.all(jnp.abs(sv) < self.healthy_state)
        return reward, ~healthy


class D4RLHopper(_D4RLHealthyLocomotion):
    xml = "hopper.xml"
    healthy_z = (0.7, float("inf"))
    healthy_angle = (-0.2, 0.2)
    healthy_state = 100.0


class D4RLWalker2d(_D4RLHealthyLocomotion):
    xml = "walker2d.xml"
    healthy_z = (0.8, 2.0)
    healthy_angle = (-1.0, 1.0)


D4RL_ENVS = {
    "D4RL-HalfCheetah": D4RLHalfCheetah,
    "D4RL-Hopper": D4RLHopper,
    "D4RL-Walker2d": D4RLWalker2d,
}


def make_d4rl_env(env_name: str) -> D4RLRemoteEnv:
    return D4RL_ENVS[env_name]()
