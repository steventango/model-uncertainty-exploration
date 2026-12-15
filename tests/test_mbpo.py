import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, SACConfig


def _run(tmp_path, alpha, beta, max_steps, update_steps):
    main.main(
        Args(
            env="Pendulum-v1",
            solver="mbpo",
            seed=1,  # seed 0 needs ~1000 more steps to learn the swing-up
            max_steps=max_steps,
            alpha=alpha,
            beta=beta,
            log_dir=str(tmp_path),
            sac=SACConfig(rollouts_per_step=20, updates_per_step=5, rollout_freq=200),
            model=ENNConfig(update_steps=update_steps),
        )
    )
    acc = EventAccumulator(str(tmp_path / "seed_1"), size_guidance={"scalars": 0})
    acc.Reload()
    return lambda tag: [e.value for e in acc.Scalars(tag)]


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
