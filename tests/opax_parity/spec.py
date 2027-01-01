"""Inputs, settings and metrics shared by both sides of the OPAX parity tests.

NumPy only: imported by the original's Python 3.10 environment and by ours.
"""

import numpy as np

# ---- Exact component comparison: same weights, data and keys on both sides ----
OBS, ACT, HIDDEN, ENSEMBLE, BETA = 3, 1, 32, 5, 2.0
PLAN_HORIZON = 6
ICEM = {"num_samples": 60, "num_elites": 10, "num_steps": 4, "exponent": 0.25}
SAC_KWARGS = {
    "discount": 0.99,
    "init_ent_coef": 1.0,
    "lr_actor": 5e-4,
    "weight_decay_actor": 1e-5,
    "lr_critic": 5e-4,
    "weight_decay_critic": 1e-5,
    "lr_alpha": 5e-4,
    "weight_decay_alpha": 0.0,
    "actor_features": [64, 64],
    "critic_features": [256, 256],
    "scale_reward": 1,
    "tune_entropy_coef": True,
    "tau": 0.005,
    "batch_size": 32,
    "train_steps": 20,
}
SAC_OPTIMIZER = {
    "train_steps_per_model_update": 3,
    "transitions_per_update": 50,
    "sac_kwargs": SAC_KWARGS,
    "sim_transitions_ratio": 0.0,
    "reset_actor_params": False,
    "normalize": True,
}

_r = np.random.RandomState(0)
N = 700
BUFFER_OBS = _r.randn(N, OBS).astype("f4")
BUFFER_ACT = np.clip(_r.randn(N, ACT) * 0.4 + 0.1, -1, 1).astype("f4")
BUFFER_NEXT = BUFFER_OBS + np.stack(
    [
        0.05 * BUFFER_OBS[:, 1],
        -0.05 * BUFFER_OBS[:, 0],
        0.1 * BUFFER_ACT[:, 0] + 0.1 * np.sin(BUFFER_OBS[:, 1]),
    ],
    axis=1,
).astype("f4")
MODEL_PROPS = {
    "alpha": np.array([0.7, 1.3, 2.0], "f4"),
    "bias_obs": np.array([0.1, -0.2, 0.3], "f4"),
    "bias_act": np.array([0.05], "f4"),
    "bias_out": np.array([0.01, 0.02, 0.03], "f4"),
    "scale_obs": np.array([1.1, 0.9, 2.0], "f4"),
    "scale_act": np.array([0.5], "f4"),
    "scale_out": np.array([0.1, 0.2, 0.3], "f4"),
}
BATCH_X = _r.randn(20, 64, OBS + ACT).astype("f4")
BATCH_Y = (BATCH_X[..., :OBS] * 0.5 + 0.1 * np.sin(BATCH_X[..., OBS:] * 3)).astype("f4")
PLANS = _r.uniform(-1, 1, (16, ACT + OBS)).astype("f4")
PLAN_OBS = _r.randn(16, OBS).astype("f4")
CHAIN_OBS = np.cumsum(_r.randn(20, OBS) * 0.1, axis=0).astype("f4")
WARM_START = np.clip(_r.randn(PLAN_HORIZON, ACT + OBS) * 0.3, -1, 1).astype("f4")


# ---- Closed loop: whole training runs from Pendulum's hanging start ----
# Smaller planner and networks than the experiments so it runs on a CPU; every other
# setting is the experiments' own.
NUM_SEEDS = 10
UPDATES, ROLLOUT_STEPS = 8, 200
MODEL = {"num_ensemble": 5, "hidden_dim": 64, "lr": 5e-4, "beta": 2.0}
MODEL_EPOCHS, MODEL_BATCH, MAX_MODEL_STEPS = 50, 64, 5000
LOOP_HORIZON, LOOP_PARTICLES = 20, 2
LOOP_ICEM = {"num_samples": 100, "num_elites": 10, "num_steps": 3, "exponent": 0.25}
LOOP_SAC_HORIZON, LOOP_SAC_RESETS = 4, 4
LOOP_SAC = {
    **SAC_OPTIMIZER,
    "train_steps_per_model_update": 10,
    "transitions_per_update": 150,
    "sac_kwargs": {**SAC_KWARGS, "train_steps": 100},
}

_g = np.random.RandomState(9)
GRID_SIZE = 2000
_angle = _g.uniform(-np.pi, np.pi, GRID_SIZE)
_speed = _g.uniform(-8, 8, GRID_SIZE)
GRID_OBS = np.stack([np.cos(_angle), np.sin(_angle), _speed], 1).astype("f4")
GRID_ACT = _g.uniform(-1, 1, (GRID_SIZE, 1)).astype("f4")


def _pendulum_step(angle, speed, action):
    speed = np.clip(speed + (15 * np.sin(angle) + 6 * action) * 0.05, -8, 8)
    angle = angle + speed * 0.05
    return np.stack([np.cos(angle), np.sin(angle), speed], 1)


GRID_NEXT = _pendulum_step(_angle, _speed, GRID_ACT[:, 0])


def loop_metrics(visited_obs, next_obs, eps_std, al_std):
    """(coverage, dynamics MAE, mean information gain) after one model update.

    coverage: share of 20 x 20 (angle, speed) cells the buffer has visited.
    The other two are on GRID, uniform over states and actions."""
    visited_obs = np.asarray(visited_obs)
    angle = np.arctan2(visited_obs[:, 1], visited_obs[:, 0])
    cells, _, _ = np.histogram2d(
        angle, visited_obs[:, 2], bins=20, range=[[-np.pi, np.pi], [-8, 8]]
    )
    ratio = np.asarray(eps_std) / (np.asarray(al_std) + 1e-6)
    return (
        (cells > 0).mean(),
        np.abs(np.asarray(next_obs) - GRID_NEXT).mean(),
        np.log1p(ratio**2).sum(-1).mean(),
    )
