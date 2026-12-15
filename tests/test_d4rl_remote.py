"""D4RL envs on MuJoCo 2.1.0 replay recorded D4RL episodes.

Each case starts the env from the float64 state (infos/qpos, infos/qvel) that
recorded episodes begin with, steps it with the recorded actions and compares
next observations, rewards and terminations with the recording. Replays start
at episode starts because mid-episode infos rows do not always restore the
engine state: they can differ from it where the observation omits (root x) or
clips (|qvel| > 10) the state. Skips without
the mujoco-py engine (scripts/setup_d4rl_mujoco_py.sh) or the raw hdf5
($D4RL_DATA_DIR, default ~/data/d4rl_raw).
"""

import os

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from environments.d4rl_remote import (
    _DEFAULT_PYTHON,
    PYTHON_ENV_VAR,
    D4RLState,
    make_d4rl_env,
    split64,
)

DATA_DIR = os.path.expanduser(os.environ.get("D4RL_DATA_DIR", "~/data/d4rl_raw"))
NUM_EPISODES = 16

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.environ.get(PYTHON_ENV_VAR, _DEFAULT_PYTHON)),
    reason="no mujoco-py 2.1.0 python (scripts/setup_d4rl_mujoco_py.sh)",
)


def load_episode_starts(path, steps):
    """Start states and the first ``steps`` recorded transitions of
    NUM_EPISODES episodes at least that long."""
    with h5py.File(path) as f:
        done = f["terminals"][:] | f["timeouts"][:]
        ends = np.flatnonzero(done)
        starts = np.r_[0, ends[:-1] + 1]
        long_enough = starts[ends - starts + 1 >= steps]
        picked = np.sort(
            np.random.default_rng(0).choice(long_enough, NUM_EPISODES, replace=False)
        )
        rows = picked[:, None] + np.arange(steps)
        qpos, qvel = f["infos/qpos"][:][picked], f["infos/qvel"][:][picked]
        recorded = {
            k: f[k][:][rows]
            for k in ("actions", "next_observations", "rewards", "terminals")
        }
    return qpos, qvel, recorded


@pytest.mark.parametrize(
    "env_name, filename, steps",
    [
        ("D4RL-Hopper", "hopper_medium_replay-v2.hdf5", 100),
        ("D4RL-Walker2d", "walker2d_medium_replay-v2.hdf5", 100),
        # HalfCheetah's recorded actions do not reproduce the float64 state to
        # the last bit, and its contacts amplify that past 1e-5 within ~10 steps.
        ("D4RL-HalfCheetah", "halfcheetah_medium_replay-v2.hdf5", 5),
    ],
)
def test_replays_recorded_episodes(env_name, filename, steps):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    qpos, qvel, recorded = load_episode_starts(path, steps)

    env = make_d4rl_env(env_name)
    warmstart = np.zeros((NUM_EPISODES, env.nv))
    state = D4RLState(
        phys=jnp.asarray(split64(np.concatenate([qpos, qvel, warmstart], axis=1))),
        time=jnp.zeros(NUM_EPISODES, jnp.int32),
    )

    def replay(state, actions):
        def step(state, action):
            obs, state, reward, terminated, _ = env.step_env(None, state, action)
            return state, (obs, reward, terminated)

        return jax.lax.scan(step, state, actions)[1]

    obs, reward, terminated = jax.jit(jax.vmap(replay))(
        state, jnp.asarray(recorded["actions"])
    )

    np.testing.assert_allclose(obs, recorded["next_observations"], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(reward, recorded["rewards"], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(terminated, recorded["terminals"])
