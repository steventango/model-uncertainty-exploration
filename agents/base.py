import os
from typing import Any, ClassVar, NamedTuple, Protocol

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from gymnax.environments import environment

from batching import seed_slice
from models.base import WorldModel
from networks import ActorCritic
from normalization import NormalizeVecObs, NormalizeVecReward
from ppo import (
    Transition,
    make_train_state,
    unstack_train_state,
)
from wrappers import BraxGymnaxWrapper, GymnaxWrapper

Env = environment.Environment | GymnaxWrapper | BraxGymnaxWrapper
Config = dict[str, Any]
PolicyState = tuple[ActorCritic, nnx.Optimizer, NormalizeVecObs, NormalizeVecReward]


class Experience(NamedTuple):
    """What an agent learns from; every array has a leading seed axis."""

    buffer: Transition  # (B, N, ...); the first `size` rows are filled
    size: int
    latest: Transition | None  # (B, T, E, ...) from the latest rollout; None offline
    rollout: int


class Agent[S](Protocol):
    """Learns from real-env data. All state is batched over a leading seed axis."""

    # The real-env rollout updates the explore policy's normalizers, and update()
    # learns from experience.latest.
    on_policy: ClassVar[bool]

    def init(self, key: jax.Array) -> S: ...

    def explore_policy(self, agent_state: S) -> PolicyState:
        """PPO train state that acts in the real env."""
        ...

    def eval_policy(self, agent_state: S) -> PolicyState:
        """PPO train state that is evaluated in the real env."""
        ...

    def update(self, agent_state: S, experience: Experience, key: jax.Array) -> S: ...

    def save(self, agent_state: S, seed_dir: str, b: int) -> None: ...


def make_batched_policy(
    config: Config, env: Env, env_params: environment.EnvParams, keys: jax.Array
) -> PolicyState:
    env_params = seed_slice(env_params, 0)

    @nnx.vmap
    def build(key):
        return make_train_state(config, env, env_params, nnx.Rngs(params=key))

    return build(keys)


def _to_host(state: Any) -> Any:
    """Copy `state` to host memory one array at a time.

    Orbax copies every array asynchronously at once, which hangs on ROCm (Nibi's MI300A)
    in about half of the runs.
    """

    def to_host(x: Any) -> Any:
        if isinstance(x, jax.Array) and jax.dtypes.issubdtype(
            x.dtype, jax.dtypes.prng_key
        ):
            return x  # Orbax saves typed PRNG keys itself; np.asarray rejects them.
        return np.asarray(x)

    return jax.tree.map(to_host, state)


def save_checkpoint(
    seed_dir: str,
    models: WorldModel | None,
    explore_train_state: PolicyState,
    eval_train_state: PolicyState,
    seed_idx: int,
    solver: str = "ppo",
) -> None:
    checkpointer = ocp.StandardCheckpointer()
    abs_seed_dir = os.path.abspath(seed_dir)

    if models is not None:
        _, model_state = nnx.split(unstack_train_state(models, seed_idx))
        checkpointer.save(
            os.path.join(abs_seed_dir, "checkpoint", "model"), _to_host(model_state)
        )

    for tag, batched_ts in [
        (f"{solver}_explore", explore_train_state),
        (f"{solver}_eval", eval_train_state),
    ]:
        network, _, normalize_vec_obs, _ = unstack_train_state(batched_ts, seed_idx)
        _, network_state = nnx.split(network)
        _, obs_norm_state = nnx.split(normalize_vec_obs)
        base = os.path.join(abs_seed_dir, "checkpoint", tag)
        checkpointer.save(os.path.join(base, "network"), _to_host(network_state))
        checkpointer.save(os.path.join(base, "obs_norm"), _to_host(obs_norm_state))

    checkpointer.wait_until_finished()
