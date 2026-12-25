"""Adapter from the `devote` package (https://github.com/LeanderDiazBone/devote)."""

import math
import os
import re
from importlib import resources
from typing import Any, ClassVar, NamedTuple

import embodied
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from devote.observer_agent import ObserverAgent
from dreamerv3 import jaxutils
from dreamerv3 import ninjax as nj
from experiments import exp
from flax import nnx
from gymnax.environments import environment, spaces

from agents.base import Env, Experience, PolicyState
from config import DevoteConfig
from logger import ExperimentLogger

Params = dict[str, Any]

TASKS = {
    "DeepSea-50": "deepsea",
    "PointMaze-largespiral": "pointmaze",
    "cheetah-run": "cheetah",
}
LOGGED_METRICS = re.compile(r"td-loss|entropy|alpha|q_mean")


def upstream_config(config: DevoteConfig, env_name: str) -> embodied.Config:
    """The config that DEVOTE's own launcher builds from its released paper args."""
    paper = resources.files(exp.__package__) / "paper"
    argv = ["--entity=unused", "--project_name=unused"]
    for name in ("common", f"tasks/{TASKS[env_name]}"):
        argv += (paper / f"{name}.args").read_text().split()
    if config.length_scale is not None:
        argv.append(f"--prior_length_scale={config.length_scale}")
    argv += (paper / f"methods/{config.method}.args").read_text().split()
    resolved = exp.main(exp.parse_args([*argv, "--script=config"]))
    for item in filter(None, config.overrides.split(",")):
        key, value = item.split("=")
        resolved = resolved.update({key: type(resolved.flat[key])(value)})
    return resolved


class DevoteState(NamedTuple):
    params: Params  # ninjax parameters, optimizer state and targets; leading seed axis
    updates: int


class Sampler(NamedTuple):
    """The part of a distribution that `make_rollout` uses."""

    act: Any
    params: Params
    obs: dict[str, jax.Array]

    def sample(self, seed):
        return self.act(self.params, self.obs, seed)

    def log_prob(self, action):
        return jnp.zeros(self.obs["is_first"].shape)


class DevotePolicy(nnx.Module):
    def __init__(self, act, params: Params):
        self.act = act
        self.params = nnx.Variable(params)

    def __call__(self, obs):
        value = jnp.zeros(obs["is_first"].shape)
        return Sampler(self.act, self.params.get_value(), obs), value


class DevoteAgent:
    """DEVOTE or one of its baselines, exploring without extrinsic reward."""

    on_policy: ClassVar[bool] = False

    def __init__(
        self,
        config: DevoteConfig,
        env_name: str,
        num_envs: int,
        env: Env,
        env_params: environment.EnvParams,
        loggers: list[ExperimentLogger],
        log_every: int,
    ):
        self.config = upstream_config(config, env_name)
        self.num_envs = num_envs
        self.loggers = loggers
        self.log_every = log_every
        self.env = env
        self.discrete_obs = isinstance(
            env.observation_space(env_params), spaces.Discrete
        )
        jaxutils.COMPUTE_DTYPE = getattr(jnp, self.config.jax.compute_dtype)
        jaxutils.PARAM_DTYPE = getattr(jnp, self.config.jax.param_dtype)

        action_space = env.action_space(env_params)
        self.discrete_action = isinstance(action_space, spaces.Discrete)
        if self.discrete_action:
            action = embodied.Space(np.int32, (), 0, action_space.n)
        else:
            action = embodied.Space(np.float32, action_space.shape, -1, 1)
        obs_dim = (
            env.size**2
            if self.discrete_obs
            else env.observation_space(env_params).shape[0]
        )
        obs_space = {
            "state": embodied.Space(np.float32, (obs_dim,)),
            "reward": embodied.Space(np.float32),
            "is_first": embodied.Space(bool),
            "is_last": embodied.Space(bool),
            "is_terminal": embodied.Space(bool),
        }
        act_space = {"action": action, "reset": embodied.Space(bool)}
        self.agent = ObserverAgent(obs_space, act_space, self.config, name="agent")

        self.batch_size = self.config.batch_size
        self.batch_length = self.config.batch_length
        # Training starts once the replay holds a batch of distinct sequences.
        self.first_update = num_envs * (
            self.batch_length - 1 + math.ceil(self.batch_size / num_envs)
        )
        self.updates_per_step = self.config.run.train_ratio / (
            self.batch_size * self.batch_length
        )

        self._init = jax.jit(jax.vmap(self._init_params))
        self._train = jax.jit(
            jax.vmap(self._train_step, in_axes=(0, 0, None, 0)), donate_argnums=0
        )
        self._reset = jax.jit(jax.vmap(self._soft_reset), donate_argnums=0)
        self._act_explore = self._make_act("explore")
        self._act_eval = self._make_act("eval")

    def _record(self, obs):
        """An upstream observation. Rewards are zero: the paper's `reward_scale=0`."""
        state = obs["obs"]
        if self.discrete_obs:
            # bsuite's DeepSea: a one-hot grid that is empty once the episode ends.
            cell = self.env.state_rows[state] * self.env.size
            cell += self.env.state_columns[state]
            state = jax.nn.one_hot(cell, self.env.size**2)
            state *= ~obs["is_last"][..., None]
        flags = {k: obs[k] for k in ("is_first", "is_last", "is_terminal")}
        return {
            "state": state,
            "reward": jnp.zeros(obs["is_first"].shape),
            **flags,
        }

    def _make_act(self, mode):
        def act(params, obs, key):
            seed = jax.random.key_data(key)
            batch_size = obs["is_first"].shape[0]
            _, (latent, action, _) = nj.pure(self.agent.init_policy)(
                params, batch_size, seed=seed
            )
            # The actor head of Thompson sampling is fixed within an episode.
            heads = self.agent.q.num_heads
            head = jnp.floor(obs["episode_index"] * heads).astype(jnp.int32)
            carry = latent, action, {"ensemble": jax.nn.one_hot(head, heads)}
            record = self._record(obs) | {"is_first": jnp.zeros(batch_size, bool)}
            _, (action, _, _) = nj.pure(self.agent.policy)(
                params, record, carry, mode=mode, seed=seed
            )
            action = action["action"]
            keep = ~obs["is_last"].reshape((-1,) + (1,) * (action.ndim - 1))
            return action * keep.astype(action.dtype)

        return act

    def _sample(self, buffer, size, key):
        """Uniform sequences of `batch_length` consecutive steps of a single env."""
        capacity = buffer.reward.shape[0] // self.num_envs
        steps = size // self.num_envs
        start_key, env_key = jax.random.split(key)
        start = jax.random.randint(
            start_key,
            (self.batch_size, 1),
            jnp.maximum(steps - capacity, 0),
            steps - self.batch_length + 1,
        )
        time = (start + jnp.arange(self.batch_length)) % capacity
        env = jax.random.randint(env_key, (self.batch_size, 1), 0, self.num_envs)
        rows = time * self.num_envs + env
        obs, action = jax.tree.map(lambda x: x[rows], (buffer.obs, buffer.action))
        record = self._record(obs)
        record["is_first"] = record["is_first"].at[:, 0].set(True)
        return {
            **record,
            "action": action[..., 0] if self.discrete_action else action,
            "stepid": jnp.zeros((*rows.shape, 20), jnp.uint8),
        }

    def _init_params(self, key):
        seed = jax.random.key_data(key)
        shape = (self.batch_size, self.batch_length)
        spaces_ = {
            k: v
            for k, v in (self.agent.obs_space | self.agent.act_space).items()
            if k != "reset"
        }
        batch = {k: jnp.zeros(shape + v.shape, v.dtype) for k, v in spaces_.items()}
        batch["stepid"] = jnp.zeros((*shape, 20), jnp.uint8)
        params = nj.init(self.agent.init_train, static_argnums=[1])(
            {}, self.batch_size, seed=seed
        )
        _, carry = nj.pure(self.agent.init_train)(params, self.batch_size, seed=seed)
        return nj.init(self.agent.train)(
            params, {"ac": batch, "res": batch}, carry, seed=seed
        )

    def _train_step(self, params, buffer, size, key):
        sample_key, train_key = jax.random.split(key)
        batch = self._sample(buffer, size, sample_key)
        seed = jax.random.key_data(train_key)
        # Every sequence starts with is_first, so no carry is kept between batches.
        _, carry = nj.pure(self.agent.init_train)(params, self.batch_size, seed=seed)
        # Upstream draws a second bootstrap mask unless `res is ac`, which is never
        # true behind its jit boundary.
        batches = {"ac": batch, "res": dict(batch)}
        params, (_, _, metrics) = nj.pure(self.agent.train)(
            params, batches, carry, seed=seed
        )
        return params, {
            k: v
            for k, v in metrics.items()
            if LOGGED_METRICS.search(k) and jnp.ndim(v) == 0
        }

    def _soft_reset(self, params, key):
        """Upstream's `JAXAgent.reset_params(mode="soft")` as a pure function."""
        run = self.config.run
        fresh = self._init_params(key)
        alpha = run.reset_soft_alpha
        replaced = {
            k: (1 - alpha) * params[k] + alpha * fresh[k]
            for k in params
            if re.search(run.reset_keys, k)
        }
        for updater in vars(self.agent).values():
            if not isinstance(updater, jaxutils.SlowUpdater):
                continue
            source, target = f"/{updater.src.name}/", f"/{updater.dst.name}/"
            synced = {
                k.replace(source, target): v for k, v in replaced.items() if source in k
            }
            synced = {k: v for k, v in synced.items() if k in params}
            if synced:
                replaced |= synced
                counter = next(
                    k for k in params if f"/{updater.name}/updates/value" in k
                )
                replaced[counter] = jnp.zeros_like(params[counter])
        return params | {k: v.astype(params[k].dtype) for k, v in replaced.items()}

    def init(self, key: jax.Array) -> DevoteState:
        return DevoteState(self._init(key), 0)

    def _policy(self, act, agent_state: DevoteState) -> PolicyState:
        used = re.compile(r"^agent/(enc|dyn|actor_sac|exp_actor_sac)/")
        params = {k: v for k, v in agent_state.params.items() if used.match(k)}
        return DevotePolicy(act, params), None, None, None

    def explore_policy(self, agent_state: DevoteState) -> PolicyState:
        return self._policy(self._act_explore, agent_state)

    def eval_policy(self, agent_state: DevoteState) -> PolicyState:
        return self._policy(self._act_eval, agent_state)

    def updates_due(self, size: int) -> int:
        """Total updates that upstream has made after `size` env steps."""
        if size < self.first_update:
            return 0
        return 1 + int((size - self.first_update) * self.updates_per_step)

    def update(
        self, agent_state: DevoteState, experience: Experience, key: jax.Array
    ) -> DevoteState:
        params, updates = agent_state
        size = experience.size
        previous = size - experience.latest.reward[0].size
        while updates < self.updates_due(size):
            keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(key, updates)
            params, metrics = self._train(params, experience.buffer, size, keys)
            updates += 1
        if updates > agent_state.updates and (
            size // self.log_every > previous // self.log_every
        ):
            for name, values in jax.device_get(metrics).items():
                for logger, value in zip(self.loggers, values, strict=True):
                    logger.log_scalar(f"devote/{name}", value, size)

        run = self.config.run
        if run.reset_soft_alpha > 0 and (
            size // run.reset_every > previous // run.reset_every
        ):
            reset_key = jax.vmap(jax.random.fold_in, in_axes=(0, None))(key, updates)
            params = self._reset(params, reset_key)
        return DevoteState(params, updates)

    def save(self, agent_state: DevoteState, seed_dir: str, b: int) -> None:
        path = os.path.join(os.path.abspath(seed_dir), "checkpoint", "devote")
        with ocp.StandardCheckpointer() as checkpointer:
            checkpointer.save(path, jax.tree.map(lambda x: x[b], agent_state.params))
