import dataclasses
import math

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, PPOConfig, SACConfig

TINY = {
    "ppo": {
        "ppo": PPOConfig(
            num_envs=4,
            num_steps=10,
            total_timesteps=80,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
        )
    },
    "mbpo": {
        "solver": "mbpo",
        "sac": SACConfig(rollouts_per_step=20, updates_per_step=5, rollout_freq=200),
    },
}


def _scalars(log_dir):
    acc = EventAccumulator(str(log_dir / "seed_0"), size_guidance={"scalars": 0})
    acc.Reload()
    return {
        tag: {e.step: e.value for e in acc.Scalars(tag)}
        for tag in acc.Tags()["scalars"]
    }


@pytest.mark.parametrize("solver", ["ppo", "mbpo"])
def test_diagnostics_log_on_schedule_and_leave_the_run_unchanged(tmp_path, solver):
    args = Args(
        env="Pendulum-v1",
        max_steps=400,
        steps_per_rollout=200,
        model=ENNConfig(update_steps=10, hidden_dim=16),
        **TINY[solver],
    )
    main.main(dataclasses.replace(args, log_dir=str(tmp_path / "off")))
    main.main(
        dataclasses.replace(
            args,
            log_dir=str(tmp_path / "on"),
            diag_every=200,
            probe_every=400,
            probe_rounds=1,
        )
    )
    off, on = _scalars(tmp_path / "off"), _scalars(tmp_path / "on")

    # The probe keeps planning from the agent's state; the agent never sees it.
    assert on["eval/mean_return"] == off["eval/mean_return"]
    diag = {
        tag: v for tag, v in on.items() if tag.startswith(("model_return/", "probe/"))
    }
    assert {tag: set(v) for tag, v in diag.items()} == {
        "model_return/explore": {200, 400},
        "model_return/eval": {200, 400},
        "probe/model_return/k0": {400},
        "probe/model_return/k1": {400},
        "probe/real_return/k0": {400},
        "probe/real_return/k1": {400},
    }
    assert all(math.isfinite(r) for v in diag.values() for r in v.values())


@pytest.mark.parametrize(
    "kwargs",
    [{"offline": True}, {"solver": "mbpo", "reset_source": "buffer"}],
)
def test_diagnostics_reject_settings_they_cannot_run(kwargs):
    with pytest.raises(ValueError, match="--diag-every"):
        Args(diag_every=200, **kwargs)
