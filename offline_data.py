import os

import h5py
import jax.numpy as jnp
import minari
import numpy as np

from ppo import Transition

AREA_INDEX = 28


def load_offline_transitions(
    dataset_id: str,
    area_index: int = AREA_INDEX,
) -> tuple:
    """Load a minari dataset

    Args:
        dataset_id: Minari dataset id, e.g. ``"plant-data/mixed-e18-daily"``.
        area_index: Column index for ``log_clean_area`` in the observation (default 28).

    Returns:
        transitions: :class:`ppo.Transition` with leaves of shape ``(N, ...)``.
            Only ``obs``, ``action``, ``reward``, ``terminated``, ``truncated``,
            and ``info["final_observation"]`` are meaningful; ``value``/``next_value``/
            ``log_prob`` are zeros.
        action_space: :class:`gymnax.spaces.Box` — action space.
        observation_space: :class:`gymnax.spaces.Box` — observation space.
        max_ep_len: Maximum episode length in the dataset.

    The dataset's initial-state distribution (episode starts) is recovered
    generically from the per-transition ``terminated``/``truncated`` flags by
    :func:`model_env.reset_weights` (``reset_source="init"``).
    """
    dataset = minari.load_dataset(dataset_id)
    action_space = dataset.action_space
    observation_space = dataset.observation_space

    obss: list[np.ndarray] = []
    next_obss: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    rewards: list[np.ndarray] = []
    terminateds: list[np.ndarray] = []
    truncateds: list[np.ndarray] = []
    max_ep_len = 0

    for ep in dataset.iterate_episodes():
        ep_obs = np.asarray(ep.observations)  # (T+1, obs_full_dim)
        ep_actions = np.asarray(ep.actions)  # (T, act_dim)
        ep_rewards = np.asarray(ep.rewards)  # (T,)
        ep_terms = np.asarray(ep.terminations)  # (T,)
        ep_truncs = np.asarray(ep.truncations)  # (T,)
        T = len(ep_rewards)

        if T == 0:
            continue

        # Extract scalar log-area from the full observation vector.
        area = ep_obs[:, area_index : area_index + 1].astype(np.float32)  # (T+1, 1)

        obss.append(area[:-1])  # (T, 1)
        next_obss.append(area[1:])  # (T, 1)
        actions.append(ep_actions.astype(np.float32))  # (T, act_dim)
        rewards.append(ep_rewards.astype(np.float32))  # (T,)
        terminateds.append(ep_terms.astype(bool))
        truncateds.append(ep_truncs.astype(bool))
        max_ep_len = max(max_ep_len, T)

    obs = jnp.asarray(np.concatenate(obss, axis=0))  # (N, 1)
    next_obs = jnp.asarray(np.concatenate(next_obss, axis=0))  # (N, 1)
    action = jnp.asarray(np.concatenate(actions, axis=0))  # (N, act_dim)
    reward = jnp.asarray(np.concatenate(rewards, axis=0))  # (N,)
    terminated = jnp.asarray(np.concatenate(terminateds, axis=0))
    truncated = jnp.asarray(np.concatenate(truncateds, axis=0))

    zeros = jnp.zeros(obs.shape[0])
    transitions = Transition(
        terminated=terminated,
        truncated=truncated,
        action=action,
        value=zeros,
        next_value=zeros,
        reward=reward,
        log_prob=zeros,
        obs=obs,
        info={"final_observation": next_obs},
        raw_obs=obs,
        raw_action=action,
        raw_reward=reward,
    )

    return transitions, action_space, observation_space, max_ep_len


def load_jumpstart_transitions(
    dataset: str, exclude_heldout: int = 0
) -> tuple[Transition, float]:
    """Load ``--offline-dataset``: ``d4rl:<name>`` or an ``.hdf5`` path is a raw
    D4RL file, anything else a Minari id. ``exclude_heldout``: see
    :func:`load_d4rl_transitions` (Minari datasets have no held-out rows).

    Returns:
        transitions: :class:`ppo.Transition` with leaves of shape ``(N, ...)``;
            ``obs``/``raw_obs``, ``action``/``raw_action``, ``reward``/``raw_reward``,
            ``terminated``, ``truncated`` and ``info["final_observation"]`` are filled,
            with the full observation (unlike :func:`load_offline_transitions`).
        behaviour_return: mean undiscounted return of the dataset's episodes.
    """
    if dataset.startswith("d4rl:") or dataset.endswith(".hdf5"):
        return load_d4rl_transitions(dataset, exclude_heldout)
    return load_minari_transitions(dataset)


def load_minari_transitions(dataset_id: str) -> tuple[Transition, float]:
    """A Box-observation Minari dataset; see :func:`load_jumpstart_transitions`."""
    dataset = minari.load_dataset(dataset_id, download=True)
    obss, next_obss, actions, rewards, terms, truncs, returns = ([] for _ in range(7))
    for ep in dataset.iterate_episodes():
        if len(ep.rewards) == 0:
            continue
        ep_obs = np.asarray(ep.observations, dtype=np.float32)  # (T+1, obs_dim)
        obss.append(ep_obs[:-1])
        next_obss.append(ep_obs[1:])
        actions.append(
            np.asarray(ep.actions, dtype=np.float32).reshape(len(ep_obs) - 1, -1)
        )
        rewards.append(np.asarray(ep.rewards, dtype=np.float32))
        terms.append(np.asarray(ep.terminations, dtype=bool))
        truncs.append(np.asarray(ep.truncations, dtype=bool))
        returns.append(float(np.sum(ep.rewards)))
    transitions = _transitions(
        *map(np.concatenate, (obss, next_obss, actions, rewards, terms, truncs))
    )
    return transitions, float(np.mean(returns))


D4RL_DATA_DIR_ENV = "D4RL_DATA_DIR"
"""Directory holding the raw D4RL hdf5 files (default ``~/data/d4rl_raw``)."""


def d4rl_dataset_path(dataset: str) -> str:
    """``d4rl:halfcheetah-medium-v2`` -> ``$D4RL_DATA_DIR/halfcheetah_medium-v2.hdf5``
    (the file name D4RL downloads to); a path ending in ``.hdf5`` is used as is."""
    if dataset.endswith(".hdf5"):
        return os.path.expanduser(dataset)
    name = dataset.removeprefix("d4rl:")
    data_dir = os.path.expanduser(os.environ.get(D4RL_DATA_DIR_ENV, "~/data/d4rl_raw"))
    base, _, version = name.rpartition("-")
    # D4RL's own file names: halfcheetah_medium_replay-v2.hdf5
    for fname in (name, base.replace("-", "_") + "-" + version):
        path = os.path.join(data_dir, fname + ".hdf5")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No hdf5 for {dataset} in {data_dir}")


def heldout_indices(n_rows: int, n: int, seed: int = 0) -> np.ndarray:
    """The (sorted) rows of an ``n_rows``-row hdf5 file that model_eval.py holds out
    for evaluation."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=min(n, n_rows), replace=False))


def load_d4rl_transitions(
    dataset: str, exclude_heldout: int = 0
) -> tuple[Transition, float]:
    """A raw D4RL Gym-MuJoCo v2 hdf5 file (one with ``next_observations``), as
    ``d4rl.qlearning_dataset`` reads it: ``terminals`` -> terminated, ``timeouts``
    -> truncated. See :func:`load_jumpstart_transitions`.

    ``exclude_heldout``: drop the ``heldout_indices(n_rows, exclude_heldout)`` rows,
    the ones model_eval.py scores models on. The behaviour return counts them."""
    with h5py.File(d4rl_dataset_path(dataset), "r") as h:
        obs = h["observations"][:].astype(np.float32)
        next_obs = h["next_observations"][:].astype(np.float32)
        action = h["actions"][:].astype(np.float32)
        reward = h["rewards"][:].astype(np.float32)
        term = h["terminals"][:].astype(bool)
        trunc = h["timeouts"][:].astype(bool)
    # Behaviour return: undiscounted return of complete episodes.
    ends = np.flatnonzero(term | trunc)
    returns = [r.sum() for r in np.split(reward, ends + 1)[: len(ends)]]
    rows = (obs, next_obs, action, reward, term, trunc)
    if exclude_heldout:
        keep = np.ones(len(obs), bool)
        keep[heldout_indices(len(obs), exclude_heldout)] = False
        rows = tuple(x[keep] for x in rows)
    transitions = _transitions(*rows)
    return transitions, float(np.mean(returns))


def _transitions(obs, next_obs, action, reward, terminated, truncated) -> Transition:
    obs, next_obs, action, reward = map(jnp.asarray, (obs, next_obs, action, reward))
    zeros = jnp.zeros(obs.shape[0])
    return Transition(
        terminated=jnp.asarray(terminated),
        truncated=jnp.asarray(truncated),
        action=action,
        value=zeros,
        next_value=zeros,
        reward=reward,
        log_prob=zeros,
        obs=obs,
        info={"final_observation": next_obs},
        raw_obs=obs,
        raw_action=action,
        raw_reward=reward,
    )
