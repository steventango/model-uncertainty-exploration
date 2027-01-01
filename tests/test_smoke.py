import dataclasses
import json
import math
import warnings
from pathlib import Path

import chex
import gymnasium
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import (
    Args,
    BLRConfig,
    ENNConfig,
    OpaxConfig,
    OpaxSACConfig,
    PPOConfig,
    RNDConfig,
)
from offline_data import AREA_INDEX
from ppo import Transition

GOLDEN_DIR = Path("/tmp/model-uncertainty-exploration-golden")

TINY_PPO = PPOConfig(
    num_envs=4,
    num_steps=10,
    total_timesteps=80,
    num_minibatches=2,
    update_epochs=1,
    hidden_dim=16,
)
TINY_ENN = ENNConfig(update_steps=10, hidden_dim=16)
TINY_BLR = BLRConfig(num_samples=4)
TINY_OPAX = OpaxConfig(
    num_samples=16,
    num_elites=4,
    horizon=5,
    num_steps=2,
    n_particles=2,
    num_ensembles=2,
    hidden_dim=16,
    max_model_train_steps=5,
    model_batch_size=32,
    eval_envs=2,
)


GPU_CASES = {"pendulum-every-tenth"}

CASES = {
    "enn-pendulum": Args(
        env="Pendulum-v1", max_steps=400, ppo=TINY_PPO, model=TINY_ENN
    ),
    "blr-cartpole-2seeds": Args(
        env="CartPole-v1",
        num_seeds=2,
        max_steps=100,
        steps_per_rollout=50,
        model_env_mode="mean",
        explore_bonus="std",
        alpha=1.0,
        ppo=TINY_PPO,
        model=TINY_BLR,
    ),
    "enn-cartpole-terminating": Args(
        env="CartPole-v1",
        max_steps=100,
        steps_per_rollout=50,
        ppo=TINY_PPO,
        model=TINY_ENN,
    ),
    "predict-reward-buffer-reset": Args(
        env="Pendulum-v1",
        max_steps=400,
        predict_reward_terminated=True,
        reset_source="buffer",
        rollout_length=20,
        uncertainty_threshold=1.0,
        eval_every=100,
        ppo=TINY_PPO,
        model=TINY_ENN,
    ),
    "enn-gaussian-pendulum": Args(
        env="Pendulum-v1",
        max_steps=400,
        ppo=TINY_PPO,
        model=ENNConfig(update_steps=10, hidden_dim=16, head="gaussian"),
    ),
    "enn-bernoulli-bootstrap": Args(
        env="Pendulum-v1",
        max_steps=200,
        ppo=TINY_PPO,
        model=dataclasses.replace(TINY_ENN, bootstrap="bernoulli"),
    ),
    "enn-gaussian-bootstrap-reward": Args(
        env="Pendulum-v1",
        max_steps=200,
        predict_reward_terminated=True,
        ppo=TINY_PPO,
        model=dataclasses.replace(TINY_ENN, bootstrap="gaussian", bootstrap_noise=0.1),
    ),
    "rnd-pendulum-2seeds": Args(
        env="Pendulum-v1",
        num_seeds=2,
        max_steps=400,
        explore_bonus="rnd",
        ppo=TINY_PPO,
        rnd=RNDConfig(update_steps=10),
        model=TINY_ENN,
    ),
    "rnd-noisy-mountain-car-2seeds": Args(
        env="NoisyMountainCar-v0",
        num_seeds=2,
        max_steps=60,
        steps_per_rollout=20,
        explore_bonus="rnd",
        ppo=TINY_PPO,
        rnd=RNDConfig(update_steps=10),
        model=TINY_ENN,
    ),
    "model-free-cartpole": Args(
        env="CartPole-v1",
        agent="model-free",
        max_steps=100,
        steps_per_rollout=50,
        ppo=TINY_PPO,
    ),
    "enn-categorical-deepsea-index-obs": Args(
        env="DeepSea-5",
        num_seeds=2,
        max_steps=50,
        steps_per_rollout=10,
        explore_bonus="eig",
        ppo=TINY_PPO,
        model=ENNConfig(
            update_steps=10, hidden_dim=16, head="categorical", bootstrap="bernoulli"
        ),
    ),
    "model-free-deepsea": Args(
        env="DeepSea-5",
        agent="model-free",
        num_seeds=2,
        max_steps=50,
        steps_per_rollout=10,
        ppo=TINY_PPO,
    ),
    "brax-inverted-pendulum": Args(
        env="inverted_pendulum",
        max_steps=100,
        steps_per_rollout=50,
        ppo=TINY_PPO,
        model=TINY_ENN,
    ),
    "brax-reacher-oracle-reward": Args(
        env="reacher",
        oracle_reward=True,
        episode_length=20,
        max_steps=80,
        steps_per_rollout=40,
        ppo=TINY_PPO,
        model=TINY_ENN,
    ),
    "opax-sac-brax-reacher": Args(
        env="reacher",
        agent="opax",
        episode_length=20,
        max_steps=80,
        steps_per_rollout=40,
        opax=dataclasses.replace(
            TINY_OPAX,
            planner="sac",
            reset_model=False,
            sac=OpaxSACConfig(
                horizon=2,
                steps_per_model_update=2,
                train_steps=2,
                initial_states_per_update=20,
                batch_size=8,
                actor_features=(16, 16),
                critic_features=(16, 16),
                reset_actor_params=True,
            ),
        ),
    ),
    "opax-icem-brax-terminating": Args(
        env="inverted_double_pendulum",
        agent="opax",
        episode_length=50,
        max_steps=80,
        steps_per_rollout=40,
        opax=dataclasses.replace(TINY_OPAX, reset_model=False, eval_envs=1),
    ),
    "opax-icem-pendulum": Args(
        env="Pendulum-v1",
        agent="opax",
        max_steps=40,
        steps_per_rollout=20,
        opax=TINY_OPAX,
    ),
    # Discrete actions: ActionCodec snaps continuous plans to one bin per action.
    "opax-icem-cartpole-2seeds": Args(
        env="CartPole-v1",
        agent="opax",
        num_seeds=2,
        max_steps=40,
        steps_per_rollout=20,
        opax=TINY_OPAX,
    ),
    "pendulum-every-tenth": Args(
        env="Pendulum-v1", num_seeds=2, steps_per_rollout=20, max_steps=200
    ),
}


def _all_scalars(log_dir):
    """Every logged scalar except wall-clock timings, keyed by seed then tag."""
    out = {}
    for seed_dir in sorted(log_dir.glob("seed_*")):
        acc = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0})
        acc.Reload()
        out[seed_dir.name] = {
            tag: [[e.step, e.value] for e in acc.Scalars(tag)]
            for tag in acc.Tags()["scalars"]
            if not tag.startswith("time/")
        }
    return out


def _check_golden(name, actual):
    """Compare ``{seed: {tag: [[step, value], ...]}}`` with GOLDEN_DIR/<name>.json."""
    path = GOLDEN_DIR / f"{name}.json"
    if not path.exists():
        GOLDEN_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n")
        warnings.warn(f"recorded golden {path}")
        return
    expected = json.loads(path.read_text())
    actual, expected = (
        {
            seed: {tag: np.asarray(points) for tag, points in tags.items()}
            for seed, tags in d.items()
        }
        for d in (actual, expected)
    )
    chex.assert_trees_all_close(actual, expected)


def _check_outputs(log_dir, *, model, opax=False):
    scalars = _all_scalars(log_dir)
    assert scalars
    for seed, tags in scalars.items():
        ckpt = log_dir / seed / "checkpoint"
        if opax:
            assert (ckpt / "opax_model" / "params").is_dir()
            assert (ckpt / "opax_model" / "props").is_dir()
        else:
            assert (ckpt / "ppo_explore" / "network").is_dir()
            assert (ckpt / "ppo_eval" / "network").is_dir()
            assert (ckpt / "model").is_dir() == model
        assert all(math.isfinite(v) for points in tags.values() for _, v in points)
    return scalars


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(name, marks=pytest.mark.gpu if name in GPU_CASES else ())
        for name in CASES
    ],
)
def test_online(tmp_path, case):
    args = CASES[case]
    main.main(dataclasses.replace(args, log_dir=str(tmp_path)))
    assert jax.default_backend() == ("gpu" if case in GPU_CASES else "cpu")
    scalars = _check_outputs(
        tmp_path, model=args.agent == "model-based", opax=args.agent == "opax"
    )
    assert len(scalars) == args.num_seeds
    assert all("eval/mean_return" in tags for tags in scalars.values())
    _check_golden(case, scalars)


def _fake_plant_dataset(num_episodes=4, ep_len=14, act_dim=1, obs_dim=AREA_INDEX + 1):
    """Synthetic stand-in for load_offline_transitions (no minari dataset in CI)."""
    rng = np.random.default_rng(0)
    area = np.cumsum(rng.uniform(0.0, 0.1, (num_episodes, ep_len + 1)), axis=1)
    obs = area[:, :-1].reshape(-1, 1).astype(np.float32)
    next_obs = area[:, 1:].reshape(-1, 1).astype(np.float32)
    n = obs.shape[0]
    action = rng.uniform(0.4, 1.3, (n, act_dim)).astype(np.float32)
    terminated = np.zeros(n, dtype=bool)
    truncated = np.zeros((num_episodes, ep_len), dtype=bool)
    truncated[:, -1] = True
    zeros = jnp.zeros(n)
    transitions = Transition(
        terminated=jnp.asarray(terminated),
        truncated=jnp.asarray(truncated.reshape(-1)),
        action=jnp.asarray(action),
        value=zeros,
        next_value=zeros,
        reward=jnp.asarray(next_obs[:, 0] - obs[:, 0]),
        log_prob=zeros,
        obs=jnp.asarray(obs),
        info={"final_observation": jnp.asarray(next_obs)},
        raw_obs=jnp.asarray(obs),
        raw_action=jnp.asarray(action),
        raw_reward=jnp.asarray(next_obs[:, 0] - obs[:, 0]),
    )
    action_space = gymnasium.spaces.Box(0.4, 1.3, (act_dim,), np.float32)
    observation_space = gymnasium.spaces.Box(0.0, 2.0, (obs_dim,), np.float32)
    return transitions, action_space, observation_space, ep_len


def test_model_based_rejects_discrete_observations(tmp_path):
    args = Args(env="DeepSea-5", ppo=TINY_PPO, model=TINY_ENN, log_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Discrete observations"):
        main.main(args)


def test_offline(monkeypatch, tmp_path):
    monkeypatch.setattr(
        main, "load_offline_transitions", lambda _: _fake_plant_dataset()
    )
    main.main(Args(offline=True, log_dir=str(tmp_path), ppo=TINY_PPO, model=TINY_ENN))
    _check_golden("offline", _check_outputs(tmp_path, model=True))
