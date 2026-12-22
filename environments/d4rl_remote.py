"""D4RL tasks on the physics they were recorded with: MuJoCo 2.1.0 in a subprocess.

D4RL's datasets replay exactly only under the pre-2.1.1 engine (mujoco-py 2.1.2.14
+ MuJoCo 2.1.0): later MuJoCo compiles capsule inertias differently (2.1.1) and
generates capsule-plane contacts differently (after 3.1.6), so MJX can't
reproduce them. These envs keep reset, observation, reward and termination in
JAX and send only the physics step to that engine through ``jax.pure_callback``,
so they work under ``jit``/``vmap``/``scan`` like the MJX envs. The old engine runs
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
import tempfile
import threading
import xml.etree.ElementTree as ET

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
                os.environ.get(
                    WORKERS_ENV_VAR, min(8, len(os.sched_getaffinity(0)))
                )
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
    goal: jnp.ndarray  # (2,) target xy (AntMaze); unused otherwise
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
    """Gymnax-style env (the :class:`GymnasiumMJXEnv` interface) on the remote engine."""

    frame_skip: int
    episode_length: int
    # D4RL's rlkit NormalizedBoxEnv: actions in [-1, 1] mapped onto ctrlrange.
    normalized_box: bool = False

    # step() puts the pre-step state in info["sim"] (MBPO's exact true dynamics
    # branch from it: ModelEnvironment(true_sim=True)); off by default (memory).
    record_sim = False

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

    def _reset_goal(self, key):
        return jnp.zeros(2)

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
        k_state, k_goal = jax.random.split(key)
        qpos, qvel = self._reset_qpos_qvel(k_state)
        # gym's reset (sim.reset, then set_state) zeroes the warm start.
        hi = jnp.concatenate([qpos, qvel, jnp.zeros(self.nv)])
        phys = jnp.stack([hi] + [jnp.zeros_like(hi)] * (_PARTS - 1))
        state = D4RLState(
            phys=phys, goal=self._reset_goal(k_goal), time=jnp.zeros((), jnp.int32)
        )
        return self._get_obs(qpos, qvel), state

    reset_env = reset

    def step_env(self, key, state, action, params=None):
        phys = self._physics_step(state.phys, action, state.time == 0)
        next_state = D4RLState(phys=phys, goal=state.goal, time=state.time + 1)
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
        if self.record_sim:
            info["sim"] = state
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


class D4RLAnt(D4RLRemoteEnv):
    """gym 0.21 Ant-v2 (D4RL ant-*-v2, in rlkit's NormalizedBoxEnv; ctrlrange is
    [-1, 1], so actions are only clipped) with MBPO's truncated obs: [qpos[2:], qvel]
    (27-D; the files' 84 contact-force dims are all zero under MuJoCo 2.x and are
    dropped on load). reward = dx/dt + 1 - 0.5 |a|^2 (contact cost 0); terminates
    unless 0.2 <= z <= 1.0 and the state is finite.

    gym measures dx from the torso's xpos, which lags qpos by the last substep;
    differencing qpos instead is unbiased (mean error 3e-7 per step on
    ant_medium_replay-v2, 99th percentile 0.039) and telescopes to well under one
    point per episode. Observations and terminals match the file exactly."""

    frame_skip = 5
    episode_length = 1000
    normalized_box = True
    obs_qpos_skip = 2  # obs drops root x and y

    def __init__(self):
        super().__init__(os.path.join(_D4RL_ASSETS, "ant_gym.xml"))

    def _reset_qpos_qvel(self, key):
        k_qpos, k_qvel = jax.random.split(key)
        qpos = self._init_qpos + jax.random.uniform(
            k_qpos, (self.nq,), minval=-0.1, maxval=0.1
        )
        qvel = self._init_qvel + 0.1 * jax.random.normal(k_qvel, (self.nv,))
        return qpos, qvel

    def _get_obs(self, qpos, qvel):
        return jnp.concatenate([qpos[2:], qvel])

    def _get_reward_terminated(self, state, next_state, action):
        dx = jnp.sum(next_state.phys[:, 0] - state.phys[:, 0])
        a = jnp.clip(action, -1.0, 1.0)
        reward = dx / self.dt + 1.0 - 0.5 * jnp.sum(jnp.square(a))
        qpos, qvel = self.qpos_qvel(next_state.phys, self.nq, self.nv)
        finite = jnp.all(jnp.isfinite(jnp.concatenate([qpos, qvel])))
        healthy = finite & (qpos[2] >= 0.2) & (qpos[2] <= 1.0)
        return reward, ~healthy


class D4RLHalfCheetahSinCos(D4RLHalfCheetah):
    """D4RL HalfCheetah with the root pitch angle as (sin, cos) instead of the raw,
    unbounded hinge angle: obs = [z, sin(th), joints(6), qvel(9), cos(th)] (18-D;
    obs[8] is still x-velocity). Same dynamics, reward and score. The raw angle grows
    by 2*pi per roll, so every extra roll is an input no model has seen."""

    def _get_obs(self, qpos, qvel):
        th = qpos[2]
        return jnp.concatenate(
            [qpos[1:2], jnp.sin(th)[None], qpos[3:], qvel, jnp.cos(th)[None]]
        )


class D4RLHalfCheetahSparse(D4RLHalfCheetah):
    """Sparse forward reward: max(0, x_vel - V0) - 0.1 |a|^2 (x_vel = mean dx/dt over
    the step), so nothing is earned below V0 and the control cost alone favours
    standing still: a hard-exploration variant of D4RL HalfCheetah."""

    V0 = 2.0

    def _get_reward_terminated(self, state, next_state, action):
        dx = jnp.sum(next_state.phys[:, 0] - state.phys[:, 0])
        v = dx / self.dt
        reward = jnp.maximum(v - self.V0, 0.0) - 0.1 * jnp.sum(jnp.square(action))
        return reward, jnp.bool_(False)


# d4rl/locomotion/maze_env.py
_R, _G = "r", "g"
U_MAZE_TEST = [
    [1, 1, 1, 1, 1],
    [1, _R, 0, 0, 1],
    [1, 1, 1, 0, 1],
    [1, _G, 0, 0, 1],
    [1, 1, 1, 1, 1],
]


def build_antmaze_xml(maze_map, scaling=4.0, height=0.5):
    """D4RL's ant.xml plus the maze blocks, as ``MazeEnv.__init__`` writes it."""
    tree = ET.parse(os.path.join(_D4RL_ASSETS, "ant.xml"))
    worldbody = tree.find(".//worldbody")
    assert worldbody is not None
    torso_x, torso_y = next(
        (j * scaling, i * scaling)
        for i, row in enumerate(maze_map)
        for j, c in enumerate(row)
        if c == _R
    )
    for i, row in enumerate(maze_map):
        for j, c in enumerate(row):
            if c == 1:
                ET.SubElement(
                    worldbody,
                    "geom",
                    name=f"block_{i}_{j}",
                    pos=f"{j * scaling - torso_x:f} {i * scaling - torso_y:f} {height / 2 * scaling:f}",
                    size=f"{0.5 * scaling:f} {0.5 * scaling:f} {height / 2 * scaling:f}",
                    type="box",
                    material="",
                    contype="1",
                    conaffinity="1",
                    rgba="0.7 0.5 0.3 1.0",
                )
    fd, path = tempfile.mkstemp(suffix=".xml")
    os.close(fd)
    tree.write(path)
    atexit.register(lambda: os.path.exists(path) and os.remove(path))
    return path, (torso_x, torso_y)


class D4RLAntMaze(D4RLRemoteEnv):
    """D4RL antmaze-*-v2 eval env: obs = [qpos[:15], qvel[:14]] (no goal), sparse
    reward 1 within 0.5 of the goal, which also terminates; goal resampled per
    episode (v2_resets); actions in [-1, 1] scaled to ctrlrange ±30.

    The datasets' rewards/terminals are not per-episode: D4RL's
    relabel_antmaze_rewards.py labels every row against ONE goal drawn at its
    gym.make (umaze-v2: (0.527, 9.469), fitted, 1M/1M rows agree), using the next
    row's xy even across episode boundaries. Evaluation goals vary within
    [0, 1.5] x [8, 9.5], as in the published protocol."""

    frame_skip = 5
    episode_length = 700
    normalized_box = True
    maze_map = U_MAZE_TEST
    scaling = 4.0

    def __init__(self):
        xml, (self._torso_x, self._torso_y) = build_antmaze_xml(
            self.maze_map, self.scaling
        )
        super().__init__(xml)
        goal_cells = [
            (i, j)
            for i, row in enumerate(self.maze_map)
            for j, c in enumerate(row)
            if c == _G
        ]
        self._goal_cells = jnp.asarray(
            [
                (j * self.scaling - self._torso_x, i * self.scaling - self._torso_y)
                for i, j in goal_cells
            ],
            jnp.float32,
        )

    def _reset_qpos_qvel(self, key):
        k_qpos, k_qvel = jax.random.split(key)
        qpos = self._init_qpos + jax.random.uniform(
            k_qpos, (self.nq,), minval=-0.1, maxval=0.1
        )
        qvel = self._init_qvel + 0.1 * jax.random.normal(k_qvel, (self.nv,))
        return qpos, qvel

    def _reset_goal(self, key):
        # MazeEnv.goal_sampler: goal cell + U(0, scaling/4) + U(0, 0.5)*scaling/4, floored at 0.
        k_cell, k_a, k_b = jax.random.split(key, 3)
        cell = self._goal_cells[
            jax.random.randint(k_cell, (), 0, len(self._goal_cells))
        ]
        a = jax.random.uniform(k_a, (2,), maxval=0.25 * self.scaling)
        b = jax.random.uniform(k_b, (2,), maxval=0.5) * 0.25 * self.scaling
        return jnp.maximum(cell + a + b, 0.0)

    def _get_obs(self, qpos, qvel):
        return jnp.concatenate([qpos[:15], qvel[:14]])

    def _get_reward_terminated(self, state, next_state, action):
        qpos, _ = self.qpos_qvel(next_state.phys, self.nq, self.nv)
        at_goal = jnp.linalg.norm(qpos[:2] - next_state.goal) <= 0.5
        return at_goal.astype(jnp.float32), at_goal


D4RL_ENVS = {
    "D4RL-HalfCheetah": D4RLHalfCheetah,
    "D4RL-HalfCheetah-Sparse": D4RLHalfCheetahSparse,
    "D4RL-HalfCheetah-SinCos": D4RLHalfCheetahSinCos,
    "D4RL-Hopper": D4RLHopper,
    "D4RL-Walker2d": D4RLWalker2d,
    "D4RL-Ant": D4RLAnt,
    "D4RL-AntMaze-UMaze": D4RLAntMaze,
}


def make_d4rl_env(env_name: str) -> D4RLRemoteEnv:
    return D4RL_ENVS[env_name]()
