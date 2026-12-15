from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from config import Args, ENNConfig, SACConfig


def test_mbpo_improves_pendulum_eval_return(tmp_path):
    main.main(
        Args(
            env="Pendulum-v1",
            solver="mbpo",
            seed=1,  # seed 0 needs ~1000 more steps to learn the swing-up
            max_steps=2000,
            log_dir=str(tmp_path),
            sac=SACConfig(rollouts_per_step=20, updates_per_step=5, rollout_freq=200),
            model=ENNConfig(update_steps=1000),
        )
    )
    seed_dir = tmp_path / "seed_1"
    acc = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0})
    acc.Reload()
    returns = [e.value for e in acc.Scalars("eval/mean_return")]
    assert returns[-1] > returns[0] + 500, returns
    assert (seed_dir / "checkpoint" / "sac" / "actor").is_dir()
    assert (seed_dir / "checkpoint" / "model").is_dir()
