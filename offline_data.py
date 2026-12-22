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


def load_minari_transitions(dataset_id: str) -> tuple:
    """Load a Box-observation Minari dataset as flat transitions.

    Unlike :func:`load_offline_transitions` (plant data, one obs column), this
    keeps the full observation, so the transitions can prefill the replay buffer
    of an online run in the env the dataset was collected in.

    Returns:
        transitions: :class:`ppo.Transition` with leaves of shape ``(N, ...)``;
            ``obs``/``raw_obs``, ``action``/``raw_action``, ``reward``/``raw_reward``,
            ``terminated``, ``truncated`` and ``info["final_observation"]`` are filled.
        observation_space, action_space: the dataset's gymnasium spaces.
        behaviour_return: mean undiscounted episode return of the dataset.
    """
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

    obs = jnp.asarray(np.concatenate(obss))
    action = jnp.asarray(np.concatenate(actions))
    reward = jnp.asarray(np.concatenate(rewards))
    zeros = jnp.zeros(obs.shape[0])
    transitions = Transition(
        terminated=jnp.asarray(np.concatenate(terms)),
        truncated=jnp.asarray(np.concatenate(truncs)),
        action=action,
        value=zeros,
        next_value=zeros,
        reward=reward,
        log_prob=zeros,
        obs=obs,
        info={"final_observation": jnp.asarray(np.concatenate(next_obss))},
        raw_obs=obs,
        raw_action=action,
        raw_reward=reward,
    )
    return (
        transitions,
        dataset.observation_space,
        dataset.action_space,
        float(np.mean(returns)),
    )


D4RL_DATA_DIR_ENV = "D4RL_DATA_DIR"
"""Directory holding the raw D4RL hdf5 files (default ``~/data/d4rl_raw``)."""


def d4rl_dataset_path(dataset: str) -> str:
    """``d4rl:halfcheetah-medium-v2`` → ``$D4RL_DATA_DIR/halfcheetah_medium-v2.hdf5``
    (the file name D4RL downloads to); a path ending in ``.hdf5`` is used as is."""
    import os

    if dataset.endswith(".hdf5"):
        return os.path.expanduser(dataset)
    name = dataset.removeprefix("d4rl:")
    data_dir = os.path.expanduser(
        os.environ.get(D4RL_DATA_DIR_ENV, "~/data/d4rl_raw")
    )
    base, _, version = name.rpartition("-")
    # D4RL's own file names: halfcheetah_medium_replay-v2.hdf5
    for fname in (name, base.replace("-", "_") + "-" + version):
        path = os.path.join(data_dir, fname + ".hdf5")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No hdf5 for {dataset} in {data_dir}")


ANT_OBS_DIM = 27


def d4rl_obs(obs: np.ndarray) -> np.ndarray:
    """D4RL Ant files store gym's 111-D obs; their 84 contact-force dims are all zero
    under MuJoCo 2.x. Keep MBPO's truncated 27-D obs (``D4RL-Ant``)."""
    return obs[..., :ANT_OBS_DIM] if obs.shape[-1] == 111 else obs


def load_d4rl_transitions(dataset: str, exclude_heldout: int = 0) -> tuple:
    """Load a raw D4RL hdf5 file as flat transitions (same return as
    :func:`load_minari_transitions`), for the envs in ``environments.d4rl_remote``.

    Transitions follow ``d4rl.qlearning_dataset``: ``next_observations`` when the
    file has them (Gym-MuJoCo v2); otherwise the next row, with episode-final
    (timeout) rows dropped (AntMaze). ``terminals`` → terminated, ``timeouts`` →
    truncated. AntMaze rewards/terminals are D4RL's relabel against one fixed
    goal (see ``environments.d4rl_remote.D4RLAntMaze``).

    ``exclude_heldout``: drop the rows ``model_eval.heldout_indices`` reserves for
    cross-run model evaluation (Gym-MuJoCo v2 files with ``next_observations``).
    """
    import h5py
    from gymnasium import spaces

    with h5py.File(d4rl_dataset_path(dataset), "r") as h:
        obs = h["observations"][:].astype(np.float32)
        action = h["actions"][:].astype(np.float32)
        reward = h["rewards"][:].astype(np.float32)
        term = h["terminals"][:].astype(bool)
        trunc = h["timeouts"][:].astype(bool)
        next_obs = (
            h["next_observations"][:].astype(np.float32)
            if "next_observations" in h
            else None
        )
    obs = d4rl_obs(obs)
    next_obs = None if next_obs is None else d4rl_obs(next_obs)
    if exclude_heldout and next_obs is not None:
        from model_eval import heldout_indices

        keep = np.ones(obs.shape[0], bool)
        keep[heldout_indices(obs.shape[0], exclude_heldout)] = False
        obs, action, reward, term, trunc, next_obs = (
            x[keep] for x in (obs, action, reward, term, trunc, next_obs)
        )
    # Behaviour return: undiscounted return of complete episodes.
    ends = np.flatnonzero(term | trunc)
    returns = [s.sum() for s in np.split(reward, ends + 1)[: len(ends)]]
    if next_obs is None:
        keep = ~trunc
        keep[-1] = False
        next_obs = np.empty_like(obs)
        next_obs[:-1] = obs[1:]
        obs, action, reward, term, trunc, next_obs = (
            x[keep] for x in (obs, action, reward, term, trunc, next_obs)
        )
    obs_j, action_j, reward_j = map(jnp.asarray, (obs, action, reward))
    zeros = jnp.zeros(obs.shape[0])
    transitions = Transition(
        terminated=jnp.asarray(term),
        truncated=jnp.asarray(trunc),
        action=action_j,
        value=zeros,
        next_value=zeros,
        reward=reward_j,
        log_prob=zeros,
        obs=obs_j,
        info={"final_observation": jnp.asarray(next_obs)},
        raw_obs=obs_j,
        raw_action=action_j,
        raw_reward=reward_j,
    )
    observation_space = spaces.Box(-np.inf, np.inf, shape=obs.shape[1:])
    action_space = spaces.Box(-1.0, 1.0, shape=action.shape[1:])
    return transitions, observation_space, action_space, float(np.mean(returns))
