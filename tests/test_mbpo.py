"""Speed-only paths of the MBPO agent must not change what a run logs."""

import dataclasses

import numpy as np
import pytest
from test_smoke import _all_scalars

import main
from agents.mbpo import MBPOAgent
from config import Args, PEConfig, SACConfig
from model_env import ModelEnvironment

SAC = SACConfig(
    hidden_dim=16,
    updates_per_step=1,
    rollouts_per_step=4,
    rollout_freq=50,
    model_retain_steps=100,
    batch_size=32,
    random_steps=50,
    normalize_obs=False,
    explore_every=1_000_000,
    explore_block=1,
)
TINY = Args(
    env="Pendulum-v1",
    solver="mbpo",
    num_seeds=2,
    alpha=1.0,
    beta=0.0,
    steps_per_rollout=50,
    max_steps=300,
    eval_every=100,
    eval_episodes=2,
    sac=SAC,
    model=PEConfig(
        num_nets=3,
        num_elites=2,
        hidden_dim=16,
        num_layers=1,
        weight_decays=(1e-5, 1e-5),
        batch_size=32,
        max_epochs=4,
    ),
)


def run(log_dir, max_steps=TINY.max_steps, **sac):
    args = dataclasses.replace(
        TINY, max_steps=max_steps, sac=dataclasses.replace(SAC, **sac)
    )
    main.main(dataclasses.replace(args, log_dir=str(log_dir)))
    return _all_scalars(log_dir)


def test_skipping_the_zero_beta_bonus_changes_nothing(tmp_path, monkeypatch):
    skipped = run(tmp_path / "skipped")
    # Read-only: the agent's own assignment (False here) is ignored.
    always = property(lambda self: True, lambda self, value: None)
    monkeypatch.setattr(ModelEnvironment, "bonus_active", always)
    computed = run(tmp_path / "computed")
    assert skipped == computed


@pytest.mark.parametrize("beta, eval_beta", [(1.0, 0.0), (0.0, -1.0)])
def test_any_nonzero_beta_keeps_the_bonus(tmp_path, monkeypatch, beta, eval_beta):
    assigned = []
    monkeypatch.setattr(
        ModelEnvironment,
        "bonus_active",
        property(lambda s: True, lambda s, v: assigned.append(v)),
    )
    args = dataclasses.replace(TINY, beta=beta, eval_beta=eval_beta, max_steps=50)
    main.main(dataclasses.replace(args, log_dir=str(tmp_path)))
    assert assigned == [True]


def test_freezing_the_idle_explore_learner_keeps_the_rest(tmp_path):
    """Equal up to float rounding (one learner per batch, not two, changes the matmul
    kernels), so only the first rounds are compared: training amplifies rounding."""
    full = run(tmp_path / "full", max_steps=150)
    frozen = run(tmp_path / "frozen", max_steps=150, freeze_idle_explore=True)
    for seed, tags in full.items():
        explore = {tag for tag in tags if tag.startswith("sac_explore/")}
        assert explore
        assert set(frozen[seed]) == set(tags) - explore
        for tag in set(tags) - explore:
            np.testing.assert_allclose(
                frozen[seed][tag], tags[tag], rtol=1e-3, atol=1e-4, err_msg=tag
            )


@pytest.mark.parametrize(
    "every, block, done, rollouts, idle",
    [
        (1, 1, 5, 10, False),  # explore acts always
        (1_000_000, 4, 3, 100, False),  # still in its first block
        (1_000_000, 4, 4, 100, True),
        (5, 1, 1, 6, False),  # acts again at update 5, the last rollout
        (5, 1, 1, 5, True),
        (5, 1, 5, 6, False),
        (5, 1, 6, 10, True),
        (3, 2, 2, 7, False),  # episode 3 = updates 6-7
        (3, 2, 2, 6, True),
    ],
)
def test_explore_learner_is_idle_only_after_its_last_episode(
    every, block, done, rollouts, idle
):
    agent = object.__new__(MBPOAgent)
    agent.cfg = SACConfig(
        explore_every=every, explore_block=block, freeze_idle_explore=True
    )
    agent.num_rollouts, agent._online_updates = rollouts, done
    assert agent._explore_is_idle() == idle
    will_act = any((u // block) % every == 0 for u in range(done, rollouts))
    assert will_act != idle
    agent.cfg = dataclasses.replace(agent.cfg, freeze_idle_explore=False)
    assert not agent._explore_is_idle()
