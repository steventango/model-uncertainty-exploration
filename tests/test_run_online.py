"""The online loop's replay buffer, evaluation grid and checkpoint cadence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from gymnax.environments import spaces

import evaluation
import main
from agents.base import make_batched_policy
from wrappers import LogWrapper, VecEnv

NUM_SEEDS = 2


@struct.dataclass
class State:
    t: jnp.ndarray


class StepCounterEnv:
    """obs = [number of real steps taken so far]; never ends."""

    def reset(self, key, params=None):
        return jnp.zeros(1), State(jnp.zeros(()))

    def step(self, key, state, action, params=None):
        obs = (state.t + 1)[None]
        no = jnp.bool_(False)
        info = {"final_observation": obs}
        return obs, State(state.t + 1), state.t, no, no, info

    def observation_space(self, params):
        return spaces.Box(-jnp.inf, jnp.inf, (1,))

    def action_space(self, params):
        return spaces.Discrete(2)


class RecordingAgent:
    on_policy = False

    def __init__(self, config, env, env_params):
        self.args = (config, env, env_params)
        self.experiences, self.saved = [], []

    def init(self, key):
        return make_batched_policy(*self.args, key)

    def explore_policy(self, agent_state):
        return agent_state

    def eval_policy(self, agent_state):
        return agent_state

    def update(self, agent_state, experience, key):
        self.experiences.append(experience)
        return agent_state

    def save(self, agent_state, seed_dir, b):
        self.saved.append((seed_dir, b))


class RecordingLogger:
    def __init__(self):
        self.eval_steps, self.dataset_starts = [], []

    def log_eval_return(self, step, value):
        self.eval_steps.append(int(step))

    def log_dataset(self, batch, start_step):
        self.dataset_starts.append(int(start_step))

    def log_scalar(self, *args):
        pass


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(
        evaluation,
        "make_batched_evaluate_policy",
        lambda config, env: lambda policy, keys, params: np.zeros(NUM_SEEDS),
    )

    def _run(*, steps, rollouts, capacity=None, eval_every=None, **kwargs):
        config = {
            "NUM_ENVS": 1,
            "NUM_STEPS": steps,
            "DATASET_SIZE": capacity or steps * rollouts,
            "NUM_UPDATES": 1,
            "NUM_MINIBATCHES": 1,
            "UPDATE_EPOCHS": 1,
            "LR": 0.0,
            "ANNEAL_LR": False,
            "MAX_GRAD_NORM": 0.5,
            "GAMMA": 0.99,
            "HIDDEN_DIM": 4,
            "NUM_LAYERS": 1,
            "ACTIVATION": "tanh",
            "USE_LAYER_NORM": False,
            "NORMALIZE_OBS": False,
            "NORMALIZE_REWARD": False,
            "CLIP_OBS": None,
            "CLIP_REWARD": None,
        }
        env = VecEnv(LogWrapper(StepCounterEnv()))
        env_params = {"unused": jnp.zeros(NUM_SEEDS)}
        agent = RecordingAgent(config, env, env_params)
        loggers = [RecordingLogger() for _ in range(NUM_SEEDS)]
        _, size = main.run_online(
            agent,
            env,
            env_params,
            config,
            config,
            loggers,
            jax.random.split(jax.random.key(0), NUM_SEEDS),
            rollouts,
            kwargs.pop("max_steps", steps * rollouts),
            eval_every or steps,
            **kwargs,
        )
        return agent, loggers, size

    return _run


def test_buffer_holds_every_transition_in_order(run):
    agent, loggers, size = run(steps=5, rollouts=3)
    assert size == 15
    assert [e.size for e in agent.experiences] == [5, 10, 15]
    for e in agent.experiences:
        for b in range(NUM_SEEDS):
            np.testing.assert_array_equal(
                e.buffer.obs[b, : e.size, 0], np.arange(e.size)
            )
            np.testing.assert_array_equal(
                e.buffer.info["final_observation"][b, : e.size, 0],
                np.arange(1, e.size + 1),
            )
        assert not e.buffer.obs[:, e.size :].any()
    assert loggers[0].dataset_starts == [0, 5, 10]


# main() caps the buffer at 10,000 rows for BLR ("rolling dataset buffer"), so
# runs longer than that (Brax defaults to 100k steps) go past the capacity.
def test_full_buffer_keeps_the_most_recent_transitions(run):
    agent, _, _ = run(steps=5, rollouts=6, capacity=20)
    kept = np.sort(np.asarray(agent.experiences[-1].buffer.obs[0, :, 0]))
    np.testing.assert_array_equal(kept, np.arange(10, 30))


def test_experience_size_never_exceeds_the_buffer(run):
    # Experience: "the first `size` rows are filled". RND draws row indices in
    # [0, size), so a larger size oversamples the last row.
    agent, _, _ = run(steps=5, rollouts=6, capacity=20)
    assert max(e.size for e in agent.experiences) <= 20


@pytest.mark.parametrize(
    ("steps", "rollouts", "eval_every", "max_steps", "expected"),
    [
        (10, 3, 10, 30, [0, 10, 20, 30]),
        (10, 3, 5, 30, [0, 5, 10, 15, 20, 25, 30]),
        (1, 6, 3, 6, [0, 3, 6]),
        (10, 3, 20, 30, [0, 20, 30]),
        # 35 steps do not divide into rollouts of 10: the tail repeats the last policy.
        (10, 3, 5, 35, [0, 5, 10, 15, 20, 25, 30, 35]),
    ],
)
def test_eval_grid(run, steps, rollouts, eval_every, max_steps, expected):
    _, loggers, _ = run(
        steps=steps, rollouts=rollouts, eval_every=eval_every, max_steps=max_steps
    )
    for logger in loggers:
        assert logger.eval_steps == expected


@pytest.mark.parametrize(
    ("every", "expected"),
    [(None, []), (10, [10, 20, 30]), (15, [20, 30]), (3, [10, 20, 30])],
)
def test_checkpoint_cadence(run, tmp_path, every, expected):
    dirs = [str(tmp_path / f"seed_{b}") for b in range(NUM_SEEDS)]
    agent, _, _ = run(steps=10, rollouts=3, checkpoint_every=every, seed_dirs=dirs)
    assert agent.saved == [
        (f"{dirs[b]}/step_{step}", b) for step in expected for b in range(NUM_SEEDS)
    ]
