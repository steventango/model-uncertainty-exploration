"""Speed-only paths of the MBPO agent must not change what a run logs."""

import dataclasses

import pytest
from test_smoke import _all_scalars

import main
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


def run(log_dir, **sac):
    args = dataclasses.replace(TINY, sac=dataclasses.replace(SAC, **sac))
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
