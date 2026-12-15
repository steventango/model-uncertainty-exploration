import dataclasses

import jax
import numpy as np
import orbax.checkpoint as ocp
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, SACConfig


def _run(tmp_path, alpha, beta, max_steps, update_steps, sac=None, **kwargs):
    main.main(
        Args(
            env="Pendulum-v1",
            solver="mbpo",
            seed=1,  # seed 0 needs ~1000 more steps to learn the swing-up
            max_steps=max_steps,
            alpha=alpha,
            beta=beta,
            log_dir=str(tmp_path),
            sac=sac
            or SACConfig(rollouts_per_step=20, updates_per_step=5, rollout_freq=200),
            model=ENNConfig(update_steps=update_steps),
            **kwargs,
        )
    )
    acc = EventAccumulator(str(tmp_path / "seed_1"), size_guidance={"scalars": 0})
    acc.Reload()
    return lambda tag: [e.value for e in acc.Scalars(tag)]


def _run_by_step(*args, **kwargs):
    """Like :func:`_run`, with each tag as {step: value}."""
    tmp_path = args[0]
    _run(*args, **kwargs)
    acc = EventAccumulator(str(tmp_path / "seed_1"), size_guidance={"scalars": 0})
    acc.Reload()
    return lambda tag: {e.step: e.value for e in acc.Scalars(tag)}


def test_mbpo_explore_trains_on_reward_plus_bonus_and_eval_improves(tmp_path):
    scalars = _run(tmp_path, alpha=1.0, beta=1.0, max_steps=2000, update_steps=1000)
    returns = scalars("eval/mean_return")
    assert returns[-1] > returns[0] + 500, returns

    bonus = scalars("sac_explore/bonus")
    assert min(bonus) > 0, bonus
    expected = [r + u for r, u in zip(scalars("sac_explore/model_reward"), bonus)]
    assert scalars("sac_explore/train_reward") == pytest.approx(expected, abs=1e-4)
    # The eval learner trains on the task reward only.
    assert scalars("sac_eval/train_reward") == pytest.approx(
        scalars("sac_eval/model_reward"), abs=1e-4
    )

    checkpoint = tmp_path / "seed_1" / "checkpoint"
    assert (checkpoint / "sac_explore" / "actor").is_dir()
    assert (checkpoint / "sac_eval" / "actor").is_dir()
    assert (checkpoint / "model").is_dir()


def test_mbpo_alpha_zero_trains_explore_on_bonus_only(tmp_path):
    scalars = _run(tmp_path, alpha=0.0, beta=1.0, max_steps=600, update_steps=100)
    bonus = scalars("sac_explore/bonus")
    assert min(bonus) > 0, bonus
    assert max(scalars("sac_explore/model_reward")) < 0  # Pendulum's reward is <= 0
    assert scalars("sac_explore/train_reward") == pytest.approx(bonus, abs=1e-4)
    assert scalars("sac_eval/train_reward") == pytest.approx(
        scalars("sac_eval/model_reward"), abs=1e-4
    )


def _actor(seed_dir, step, learner):
    path = seed_dir / f"step_{step}" / "checkpoint" / f"sac_{learner}" / "actor"
    actor = ocp.StandardCheckpointer().restore(path)
    del actor["obs_mean"], actor["obs_std"]  # data stats, set every update
    return np.concatenate([x.ravel() for x in jax.tree.leaves(actor)])


def test_soft_reset_moves_explore_actor_toward_a_fresh_init(tmp_path):
    """No SAC gradient steps: the actors change only by soft resets (400, 800)."""
    sac = SACConfig(
        hidden_dim=64,
        rollouts_per_step=2,
        updates_per_step=0,
        rollout_freq=200,
        soft_reset=0.5,
        soft_reset_every=400,
    )
    scalars = _run_by_step(tmp_path, 1.0, 1.0, 1000, 10, sac=sac, checkpoint_every=200)
    assert scalars("sac_explore/soft_reset") == {400: 0.5, 800: 0.5}
    assert scalars("sac_eval/soft_reset") == {400: 0.0, 800: 0.0}

    seed_dir = tmp_path / "seed_1"
    steps = range(200, 1001, 200)
    explore = {t: _actor(seed_dir, t, "explore") for t in steps}
    eval_init = _actor(seed_dir, 200, "eval")
    for t in steps:
        np.testing.assert_array_equal(_actor(seed_dir, t, "eval"), eval_init)
    np.testing.assert_array_equal(explore[600], explore[400])
    np.testing.assert_array_equal(explore[1000], explore[800])
    # theta <- (theta + phi) / 2 with phi a fresh init independent of theta:
    # ||theta' - theta||^2 = ||phi - theta||^2 / 4 ~ (||theta||^2 + ||init||^2) / 4.
    init_norm = np.linalg.norm(explore[200])
    for before, after in ((200, 400), (600, 800)):
        moved = np.linalg.norm(explore[after] - explore[before])
        expected = 0.5 * np.hypot(np.linalg.norm(explore[before]), init_norm)
        assert moved == pytest.approx(expected, rel=0.1)


def test_soft_reset_changes_nothing_before_the_first_reset(tmp_path):
    sac = SACConfig(rollouts_per_step=5, updates_per_step=2, rollout_freq=200)
    reset = dataclasses.replace(sac, soft_reset=0.5, soft_reset_every=600)
    off = _run_by_step(tmp_path / "off", 1.0, 1.0, 800, 20, sac=sac)
    on = _run_by_step(tmp_path / "on", 1.0, 1.0, 800, 20, sac=reset)
    for tag in ("eval/mean_return", "sac_explore/q", "sac_eval/q", "sac_eval/alpha"):
        before = {t: v for t, v in off(tag).items() if t < 600}
        assert {t: on(tag)[t] for t in before} == before, tag
    assert on("sac_explore/q")[600] != off("sac_explore/q")[600]
