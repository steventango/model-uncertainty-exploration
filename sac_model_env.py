"""Standalone SAC trained entirely inside a model of the env
(``offline_to_online.py --train-env``); evaluation stays in the real env.

* ``true_model``: :class:`model_env.ModelEnvironment` stepping the true dynamics
  (``main.make_oracle_step``): the model-env plumbing (resets, truncation, oracle
  reward) with no model error.
* ``learned_model``: the same, stepping a frozen ENN per seed, first trained on
  ``--model-dataset`` (default: the env's uniform-coverage file) for
  ``--model-rounds`` rounds of the model's update steps, as MBPO trains it each
  update. Imagined obs are clipped to the dataset's range, as MBPO's
  ``--clip-obs-to-data`` does.

Both use the oracle reward/termination of the predicted transition and reset to
the real env's initial-state distribution.
"""

import os

import gymnax
import jax
import jax.numpy as jnp
from flax import nnx

from config import model_config_dict
from environments import (
    has_state_reconstruction_wrapper,
    make_state_reconstruction_wrapper,
)
from environments.d4rl_remote import make_d4rl_env
from model_env import ModelEnvironment
from models import make_batched_model, make_batched_rngs, make_batched_train_model
from models.base import head_out_features
from offline_data import load_d4rl_transitions


def _base_env(env_name):
    """The env as main.py hands it to ModelEnvironment (oracle reward exposed)."""
    if env_name.startswith("D4RL-"):
        base = make_d4rl_env(env_name)
        params = base.default_params
        if has_state_reconstruction_wrapper(env_name):
            base = make_state_reconstruction_wrapper(base, env_name)
    else:
        base, params = gymnax.make(env_name)
    if not hasattr(base, "obs_to_reward_terminated") and not hasattr(base, "get_state"):
        base = make_state_reconstruction_wrapper(base, env_name)
    return base, params


def _dataset_path(name, env_name):
    if name == "coverage" or name.startswith("coverage:"):
        cov_dir = os.environ.get(
            "MODEL_EVAL_COVERAGE_DIR", os.path.expanduser("~/data/coverage")
        )
        return os.path.join(cov_dir, f"{name.removeprefix('coverage').lstrip(':') or env_name}.hdf5")
    return name


class ModelTrainEnv:
    """GymnaxEnv's interface (actions in [-1, 1], rescaled to the env's bounds)
    over a ModelEnvironment; ``p``: one seed's {"model": nnx.State, bounds}."""

    def __init__(self, me: ModelEnvironment, env_params, model_def, low, high):
        self.me, self.env_params, self.model_def = me, env_params, model_def
        self.low, self.high = low, high
        self.base_params = me.default_params  # eagerly: it reads max_steps concretely

    def _params(self, p):
        return self.base_params.replace(
            env_params=self.env_params,
            model=nnx.merge(self.model_def, p["model"]),
            alpha=1.0,
            beta=0.0,
            obs_low=p.get("obs_low"),
            obs_high=p.get("obs_high"),
        )

    def reset(self, key, p):
        return self.me.reset(key, self._params(p))

    def step(self, key, state, action, p):
        a = self.low + (action + 1.0) * 0.5 * (self.high - self.low)
        return self.me.step(key, state, a, self._params(p))


def build(args, num_seeds, key):
    """(ModelTrainEnv, per-seed params pytree with leading axis num_seeds)."""
    from main import make_oracle_step  # heavy import, only for model training envs

    true = args.train_env == "true_model"
    base, env_params = _base_env(args.env)
    space = base.action_space(env_params)
    obs_dim = base.observation_space(env_params).shape[0]
    act_dim = space.shape[0]
    me = ModelEnvironment(
        base,
        jax.tree.map(lambda x: jnp.asarray(x)[None], env_params),  # seed-batched (1)
        prediction_mode="sample",
        explore_bonus="eig",
        oracle_reward_terminated=True,
        reset_source="env",
        true_step=make_oracle_step(base, args.env) if true else None,
    )

    data = None
    if not true:
        path = _dataset_path(args.model_dataset, args.env)
        data, *_ = load_d4rl_transitions(path)
        print(f"model data {path}: N={data.obs.shape[0]}", flush=True)
    n = 1 if data is None else int(data.obs.shape[0])
    model_config = model_config_dict(
        args.model, max_data=n, minibatch_size=env_params.max_steps_in_episode
    )
    head = getattr(args.model, "head", "deterministic")
    k_model, k_rngs = jax.random.split(key)
    models, train_state = make_batched_model(
        args.model.name,
        model_config,
        obs_dim + act_dim,
        obs_dim,
        head_out_features(head, obs_dim, False),
        None,
        jax.random.split(k_model, num_seeds),
        predict_reward_terminated=False,
        **({"head": head} if head != "deterministic" else {}),
    )
    p = {}
    if data is not None:
        train = make_batched_train_model(
            args.model.name, model_config["UPDATE_STEPS"], model_config["MINIBATCH_SIZE"]
        )
        dataset = jax.tree.map(
            lambda x: jnp.broadcast_to(x[None], (num_seeds, *x.shape)), data
        )
        rngs = make_batched_rngs(jax.random.split(k_rngs, num_seeds))
        size = jnp.asarray(n)
        for r in range(args.model_rounds):
            history = train(models, train_state, dataset, size, rngs)
            if (r + 1) % max(1, args.model_rounds // 8) == 0:
                loss = jax.tree.map(lambda x: round(float(jnp.mean(x)), 5), history)
                print(f"model round {r + 1}/{args.model_rounds} {loss}", flush=True)
        both = jnp.concatenate([data.obs, data.info["final_observation"]])
        lo, hi = both.min(0), both.max(0)
        p["obs_low"] = jnp.broadcast_to(lo, (num_seeds, obs_dim))
        p["obs_high"] = jnp.broadcast_to(hi, (num_seeds, obs_dim))
    model_def, model_state = nnx.split(models)
    p["model"] = model_state
    low = jnp.broadcast_to(jnp.asarray(space.low, jnp.float32), (act_dim,))
    high = jnp.broadcast_to(jnp.asarray(space.high, jnp.float32), (act_dim,))
    return ModelTrainEnv(me, env_params, model_def, low, high), p
