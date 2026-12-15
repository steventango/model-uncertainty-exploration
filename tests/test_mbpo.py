import dataclasses

import gymnax
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest
from flax import nnx
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import main
from agents.mbpo import inac_pretrain
from batching import seed_slice
from config import Args, ENNConfig, SACConfig
from sac import SAC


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


def _write_pendulum_d4rl(path, episodes=5, ep_len=200):
    """A raw D4RL-format hdf5 of uniform-random Pendulum-v1 episodes."""
    env, params = gymnax.make("Pendulum-v1")

    def episode(key):
        k_reset, key = jax.random.split(key)
        obs, state = env.reset(k_reset, params)

        def step(carry, key):
            obs, state = carry
            k_a, k_s = jax.random.split(key)
            a = jax.random.uniform(k_a, (1,), minval=-2.0, maxval=2.0)
            next_obs, state, r, _, _ = env.step_env(k_s, state, a, params)
            return (next_obs, state), (obs, a, r, next_obs)

        return jax.lax.scan(step, (obs, state), jax.random.split(key, ep_len))[1]

    keys = jax.random.split(jax.random.key(0), episodes)
    obs, act, rew, next_obs = (
        np.asarray(x).reshape(episodes * ep_len, -1) for x in jax.vmap(episode)(keys)
    )
    with h5py.File(path, "w") as h:
        h["observations"] = obs
        h["next_observations"] = next_obs
        h["actions"] = act
        h["rewards"] = rew[:, 0]
        h["terminals"] = np.zeros(len(obs), bool)
        h["timeouts"] = np.arange(len(obs)) % ep_len == ep_len - 1
    return str(path)


def _events(seed_dir):
    """Every scalar tag as a list of (step, value), in logging order."""
    acc = EventAccumulator(str(seed_dir), size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags()["scalars"]
    return {t: [(e.step, e.value) for e in acc.Scalars(t)] for t in tags}


@pytest.fixture(scope="module")
def jumpstart_runs(tmp_path_factory):
    """Pendulum, 1000 offline rows then 400 real-env steps, per --sac.jumpstart."""
    tmp = tmp_path_factory.mktemp("jumpstart")
    dataset = _write_pendulum_d4rl(tmp / "pendulum.hdf5")
    sac = SACConfig(
        rollouts_per_step=5,
        updates_per_step=2,
        rollout_freq=200,
        offline_env_steps=200,
        inac_updates=200,
        keep_inac_entropy=True,
    )
    runs = {}
    for mode in ("full", "model", "inac"):
        _run(
            tmp / mode,
            1.0,
            1.0,
            400,
            300,
            sac=dataclasses.replace(sac, jumpstart=mode),
            offline_dataset=dataset,
        )
        runs[mode] = _events(tmp / mode / "seed_1")
    return runs


@pytest.mark.parametrize("mode", ["full", "model", "inac"])
def test_jumpstart_logs_real_env_steps_and_fits_model_to_offline_rows(
    jumpstart_runs, mode
):
    events = jumpstart_runs[mode]
    steps = lambda tag: [s for s, _ in events[tag]]
    assert steps("eval/mean_return") == [0, 200, 400]
    assert steps("time/model_train_s") == [0, 200, 400]
    # Step 0 logs validation at init and again after the offline-only update.
    (s0, before), (s1, after) = events["validation/dynamics_mae"][:2]
    assert s0 == s1 == 0
    assert after < 0.5 * before, (before, after)


def test_jumpstart_full_trains_sac_on_offline_rows_before_step_0(jumpstart_runs):
    full, model = jumpstart_runs["full"], jumpstart_runs["model"]
    for name in ("explore", "eval"):
        assert [s for s, _ in full[f"sac_{name}/q"]] == [0, 200, 400]
        assert [s for s, _ in model[f"sac_{name}/q"]] == [200, 400]
        for frac in ("real_offline_frac", "rollout_offline_frac"):
            tag = f"sac_{name}/{frac}"
            # Before any real-env step only offline rows exist; at 200 and 400
            # they are 1000 of 1200 and 1000 of 1400 rows.
            assert dict(full[tag]) == pytest.approx(
                {0: 1.0, 200: 1000 / 1200, 400: 1000 / 1400}, abs=0.03
            ), tag
            assert dict(model[tag]) == {200: 0.0, 400: 0.0}, tag
    # Same seed and eval keys: the step-0 eval scores the pretrained policy in
    # full, the untrained one in model.
    assert full["eval/mean_return"][0] != model["eval/mean_return"][0]


def test_jumpstart_inac_pretrains_sac_on_offline_rows_then_samples_them_online(
    jumpstart_runs,
):
    full, model, inac = (jumpstart_runs[m] for m in ("full", "model", "inac"))
    assert [s for s, _ in inac["time/inac_pretrain_s"]] == [0]
    for name in ("explore", "eval"):
        for k in ("inac_critic", "inac_actor", "target_entropy"):
            assert [s for s, _ in inac[f"sac_{name}/{k}"]] == [0], k
        # No model-rollout SAC training before the first real-env step.
        assert [s for s, _ in inac[f"sac_{name}/q"]] == [200, 400]
        for frac in ("real_offline_frac", "rollout_offline_frac"):
            tag = f"sac_{name}/{frac}"
            online = {t: v for t, v in full[tag] if t > 0}
            assert dict(inac[tag]) == pytest.approx(online, abs=0.03), tag
    assert inac["eval/mean_return"][0] != model["eval/mean_return"][0]


def test_inac_pretrain_trains_the_sac_learners_on_the_first_size_rows():
    """Rows [0, 200): action 0.5, reward 1, one-step episodes. The 800 rows past
    them (action -0.9, reward -5, obs near 100) are not data."""
    cfg = SACConfig(hidden_dim=32, inac_updates=1000, inac_tau=0.1)
    B, L, N, size = 2, 2, 1000, 200
    keys = jax.random.split(jax.random.key(0), (B, L))
    is_data = jnp.broadcast_to(jnp.arange(N) < size, (B, N))
    noise = jax.random.normal(jax.random.key(1), (B, N, 2))
    obs = jnp.where(is_data[..., None], 10.0 + 5.0 * noise, 100.0 + noise)
    data = {
        "obs": obs,
        "action": jnp.where(is_data, 0.5, -0.9)[..., None],
        "reward": jnp.where(is_data, 1.0, -5.0),
        "terminated": jnp.ones((B, N), bool),
        "next_obs": obs,
    }
    sac = SAC(dataclasses.replace(cfg, keep_inac_entropy=True), obs_dim=2, act_dim=1)
    s = jax.vmap(jax.vmap(sac.init))(keys)
    s, losses = inac_pretrain(
        sac, s, data, size, jax.random.split(jax.random.key(2), B)
    )
    assert losses["critic"].shape == (B, L)
    for b in range(B):
        x = obs[b, :size]
        for c in range(L):
            learner = seed_slice(s, (b, c))
            np.testing.assert_allclose(
                learner.actor["obs_mean"][...], x.mean(0), rtol=1e-5
            )
            pi, _ = sac.actor(learner.actor).dist(x)
            # On every data state; a fresh actor does on 0-60% of them.
            assert (
                pi.log_prob(jnp.full((size, 1), 0.5))
                > pi.log_prob(jnp.full((size, 1), -0.9))
            ).all()
            q1, q2 = nnx.merge(sac.critic_def, learner.critic)(
                x, jnp.full((size, 1), 0.5)
            )
            assert float(jnp.minimum(q1, q2).mean()) == pytest.approx(1.0, abs=0.05)
            assert float(learner.log_alpha) == pytest.approx(np.log(0.1))
            # Online SAC continues InAC's Adam state rather than restarting it.
            for opt in (learner.actor_opt, learner.critic_opt):
                assert int(opt[0].count) == 1000
                assert any(
                    float(jnp.abs(m).max()) > 0 for m in jax.tree.leaves(opt[0].nu)
                )
            # keep_inac_entropy: alpha's target is the InAC policy's entropy.
            _, logp = pi.sample_and_log_prob(seed=jax.random.key(3), sample_shape=50)
            assert float(learner.target_entropy) == pytest.approx(
                -float(logp.mean()), abs=0.1
            )

    sac = SAC(dataclasses.replace(cfg, inac_updates=10), obs_dim=2, act_dim=1)
    s, _ = inac_pretrain(
        sac,
        jax.vmap(jax.vmap(sac.init))(keys),
        data,
        size,
        jax.random.split(jax.random.key(2), B),
    )
    np.testing.assert_array_equal(s.target_entropy, -1.0)  # SAC's -act_dim


def test_jumpstart_inac_needs_updates():
    with pytest.raises(ValueError, match="inac-updates"):
        Args(solver="mbpo", sac=SACConfig(jumpstart="inac", inac_updates=0))
