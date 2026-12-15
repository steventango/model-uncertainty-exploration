"""Model-free offline-to-online baselines: SAC (sac.py), InAC (inac.py) and SAC
fine-tuning an offline InAC.

Arms (``--algo``):

- ``inac``: In-Sample Actor-Critic (Xiao et al., 2023) pretrained offline for
  ``--offline-updates``, then fine-tuned online with InAC updates, the offline
  data kept in the buffer: "InAC fine-tuning" in Wang, White & White (2025,
  arXiv 2505.00913), without their Automatic Jump Start.
- ``sac``: the SAC inside the model-based agent (tanh-squashed Gaussian,
  automatic temperature), on real data only. With ``--dataset`` the buffer is
  prefilled with the dataset and there is no pretraining; without it, scratch,
  after ``--random-steps`` of uniform-random actions. Observation statistics
  are refreshed every ``--stats-every`` steps from the buffer, as the agent does.
- ``sac_from_inac``: SAC with automatic temperature fine-tuning the
  offline-pretrained InAC networks (:class:`SACOnInAC`), temperature
  initialised to InAC's tau, offline data in the buffer (2505.00913's SAC
  fine-tuning baseline).

Envs: the D4RL tasks (environments/d4rl_remote.py) and gymnax tasks with Box
actions, whose actions in [-1, 1] are rescaled to the env's bounds.

Settings follow 2505.00913 ("Experiment Details"): 2 hidden layers of 256,
batch 256, learning rate 3e-4 offline and online, buffer initialised with the
dataset; 1M offline updates (their offline InAC curves); one update per env
step. Seeds are vmapped; evaluation matches main.py (mean action, return
averaged over ``--eval-episodes`` parallel episodes, every ``--eval-every``).
"""

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from typing import Literal

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import tyro
from flax import nnx
from gymnax.environments import spaces

import inac
from config import SACConfig
from environments.d4rl_remote import D4RL_ENVS, make_d4rl_env
from logger import ExperimentLogger
from offline_data import load_d4rl_transitions
from sac import SAC, SACState


@dataclass(frozen=True)
class Args:
    env: str = "D4RL-HalfCheetah"
    dataset: str | None = None
    """d4rl:halfcheetah-medium-v2 (see offline_data.d4rl_dataset_path); None = scratch."""
    algo: Literal["inac", "sac", "sac_from_inac"] = "sac"
    seed: int = 0
    num_seeds: int = 5
    online_steps: int = 100_000
    offline_updates: int = 1_000_000
    tau: float = 0.1
    """InAC temperature (2505.00913 sweeps {0.33, 0.1, 0.01}; 0.01 for expert)."""
    lr: float = 3e-4
    hidden_dim: int = 256
    batch_size: int = 256
    gamma: float = 0.99
    polyak: float = 0.995
    eps: float = 1e-8
    exp_threshold: float = 1e4
    random_steps: int = 5000
    """Scratch SAC only: uniform-random actions before the first update."""
    sac_target_entropy: float = -3.0
    """--algo sac: the model-based agent's setting (MBPO's HalfCheetah value);
    sac_from_inac uses SAC's default, -action_dim."""
    stats_every: int = 250
    """--algo sac: steps between observation-statistic refreshes (the agent's
    rollout length)."""
    eval_every: int = 5000
    eval_episodes: int = 10
    offline_chunk: int = 50_000
    """Offline updates per jitted call (progress/log granularity)."""
    log_dir: str = "runs/offline_to_online"
    label: str = ""


class RescaledGymnaxEnv:
    """A gymnax env acting on actions in [-1, 1], rescaled to its Box bounds."""

    def __init__(self, name):
        self.env, self.default_params = gymnax.make(name)
        space = self.env.action_space(self.default_params)
        if not isinstance(space, spaces.Box):
            raise TypeError(f"{name}: offline_to_online needs Box actions")
        self.low, self.high = space.low, space.high

    def observation_space(self, params):
        return self.env.observation_space(params)

    def action_space(self, params):
        return self.env.action_space(params)

    def reset(self, key, params=None):
        return self.env.reset(key, params)

    def step(self, key, state, action, params=None):
        action = self.low + (action + 1.0) * 0.5 * (self.high - self.low)
        return self.env.step(key, state, action, params)


class InACLearner(nnx.Module):
    """InAC's networks and optimizers, split and merged as one state."""

    def __init__(self, obs_dim, act_dim, args: Args, rngs: nnx.Rngs):
        self.agent = inac.InACAgent(obs_dim, act_dim, args.hidden_dim, False, rngs=rngs)
        self.opts = inac.InACOptimizers(self.agent, args.lr)


class InACActor(nnx.Module):
    """SAC's actor interface on InAC's policy: (policy, pre-tanh mean)."""

    def __init__(self, pi: inac.GaussianPolicy):
        self.pi = pi

    def dist(self, obs):
        return self.pi(obs), self.pi.net(obs)


class ClippedQ(nnx.Module):
    """InAC's twin critic on actions clipped to the bounds, as the env executes
    them. InAC's policy is an unsquashed Gaussian; unclipped, the critic
    extrapolates beyond the data's [-1, 1] and SAC's policy inflates its std to
    exploit it."""

    def __init__(self, q: inac.DoubleQ):
        self.q = q

    def __call__(self, obs, action):
        _, q1, q2 = self.q(obs, jnp.clip(action, -1.0, 1.0))
        return q1, q2


class SACOnInAC(SAC):
    """``sac.SAC``'s update on InAC's policy and twin critic."""

    def _actor(self, rngs):
        return InACActor(
            inac.GaussianPolicy(
                self.obs_dim, self.act_dim, self.cfg.hidden_dim, 1.0, rngs=rngs
            )
        )

    def _critic(self, rngs):
        return ClippedQ(
            inac.DoubleQ(
                self.obs_dim, self.act_dim, self.cfg.hidden_dim, False, rngs=rngs
            )
        )

    def from_inac(self, learner: InACLearner, key) -> SACState:
        """The offline InAC policy, critic and target critic, still with InAC's
        Adam moments, and this SAC's initial temperature.

        Fine-tuning continues InAC's optimizers: with fresh moments SAC moved
        the policy at full step size and HalfCheetah returns collapsed within
        1k steps.
        """
        agent, opts = learner.agent, learner.opts
        s = self.init(key)

        def moments(template, optimizer):
            # The same Params in the same order; only the wrapping module differs.
            leaves = jax.tree.leaves(optimizer.opt_state)
            return jax.tree.unflatten(jax.tree.structure(template), leaves)

        return s._replace(
            actor=nnx.state(InACActor(agent.pi)),
            critic=nnx.state(ClippedQ(agent.q)),
            target=nnx.state(ClippedQ(agent.q_target)),
            actor_opt=moments(s.actor_opt, opts.pi),
            critic_opt=moments(s.critic_opt, opts.q),
        )


def sac_fns(sac: SAC):
    """(update, act, mean_action) over a :class:`SACState`."""

    def update(state, batch, key):
        obs, action, reward, terminated, next_obs = batch
        return sac.update(state, (obs, action, reward, next_obs, terminated), key)

    def act(state, obs, key):
        return sac.act(state.actor, obs, key)

    def mean_action(state, obs):
        return jnp.tanh(sac.actor(state.actor).dist(obs)[1])

    return update, act, mean_action


def inac_fns(graphdef, cfg):
    """(update, act, mean_action) over an :class:`InACLearner` state."""

    def update(state, batch, key):
        learner = nnx.merge(graphdef, state)
        losses = inac.inac_update(learner.agent, learner.opts, batch, key, cfg)
        return nnx.state(learner), losses

    def act(state, obs, key):
        return nnx.merge(graphdef, state).agent.pi(obs).sample(seed=key)

    def mean_action(state, obs):
        return nnx.merge(graphdef, state).agent.pi(obs).mean()

    return update, act, mean_action


def sample(offline, n_off, online, count, key, batch_size):
    """Uniform over the n_off offline rows (shared by all seeds) and this seed's
    first ``count`` online rows, as InAC's batch (obs, action, reward,
    terminated, next_obs)."""
    idx = jax.random.randint(key, (batch_size,), 0, n_off + count)
    is_off = idx < n_off
    i_off = jnp.clip(idx, 0, offline["obs"].shape[0] - 1)
    i_on = jnp.clip(idx - n_off, 0, online["obs"].shape[0] - 1)

    def pick(name):
        off, on = offline[name][i_off], online[name][i_on]
        mask = is_off.reshape(is_off.shape + (1,) * (off.ndim - 1))
        return jnp.where(mask, off, on)

    return (
        pick("obs"),
        pick("action"),
        pick("reward").astype(jnp.float32),
        pick("terminated").astype(jnp.float32),
        pick("next_obs"),
    )


def main(args: Args):
    env = (
        make_d4rl_env(args.env)
        if args.env in D4RL_ENVS
        else RescaledGymnaxEnv(args.env)
    )
    params = env.default_params
    obs_dim = env.observation_space(params).shape[0]
    act_dim = env.action_space(params).shape[0]
    S = args.num_seeds
    seeds = np.arange(args.seed, args.seed + S)

    if args.dataset is not None:
        data, behaviour_return = load_d4rl_transitions(args.dataset)
        offline = {
            "obs": data.obs,
            "action": data.action,
            "reward": data.reward,
            "terminated": data.terminated,
            "next_obs": data.info["final_observation"],
        }
        n_off = int(offline["obs"].shape[0])
    else:
        if args.algo != "sac":
            raise ValueError(f"--algo {args.algo} needs --dataset")
        behaviour_return = float("nan")
        offline = {  # one dummy row, never sampled (n_off = 0)
            "obs": jnp.zeros((1, obs_dim)),
            "action": jnp.zeros((1, act_dim)),
            "reward": jnp.zeros(1),
            "terminated": jnp.zeros(1, bool),
            "next_obs": jnp.zeros((1, obs_dim)),
        }
        n_off = 0

    # ---- logging ----
    run_dir = os.path.join(args.log_dir, args.label) if args.label else args.log_dir
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(args), "behaviour_return": behaviour_return}, f)
    loggers = [ExperimentLogger(os.path.join(run_dir, f"seed_{s}")) for s in seeds]

    def log_means(prefix, losses, step):
        for k, v in losses.items():
            v = np.asarray(v)  # (S, T)
            for i, lg in enumerate(loggers):
                lg.log_scalar(f"{prefix}/{k}", float(np.mean(v[i])), step)

    # ---- learners; offline InAC pretraining for inac and sac_from_inac ----
    sac = (SACOnInAC if args.algo == "sac_from_inac" else SAC)(
        SACConfig(
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            gamma=args.gamma,
            tau=1.0 - args.polyak,
            init_alpha=args.tau if args.algo == "sac_from_inac" else 1.0,
            target_entropy=args.sac_target_entropy if args.algo == "sac" else None,
        ),
        obs_dim,
        act_dim,
    )
    seed_keys = jax.vmap(jax.random.key)(jnp.asarray(seeds, jnp.uint32))
    key = jax.random.key(args.seed + 10_000)
    if args.algo == "sac":
        states = jax.jit(jax.vmap(sac.init))(seed_keys)
        update, act, mean_action = sac_fns(sac)
    else:
        cfg = {
            "TAU": args.tau,
            "GAMMA": args.gamma,
            "POLYAK": args.polyak,
            "EPS": args.eps,
            "EXP_THRESHOLD": args.exp_threshold,
        }
        graphdef, _ = nnx.split(InACLearner(obs_dim, act_dim, args, nnx.Rngs(0)))

        def init(key):
            return nnx.split(InACLearner(obs_dim, act_dim, args, nnx.Rngs(key)))[1]

        states = jax.jit(jax.vmap(init))(seed_keys)

        chunk = min(args.offline_chunk, args.offline_updates)
        if args.offline_updates % chunk:
            raise ValueError("--offline-updates must be a multiple of --offline-chunk")
        train = inac.make_offline_train(
            {**cfg, "BATCH_SIZE": args.batch_size, "OFFLINE_UPDATES": chunk}
        )

        @jax.jit
        def offline_chunk(states, key):
            def one(state, key):
                learner = nnx.merge(graphdef, state)
                losses = train(learner.agent, learner.opts, offline, n_off, key)
                return nnx.state(learner), losses

            return jax.vmap(one)(states, jax.random.split(key, S))

        t0 = time.time()
        for done in range(chunk, args.offline_updates + 1, chunk):
            key, k = jax.random.split(key)
            states, losses = offline_chunk(states, k)
            log_means("offline", losses, done)
            print(f"offline {done:>8d} updates ({time.time() - t0:.0f}s)", flush=True)

        if args.algo == "sac_from_inac":

            @jax.jit
            @jax.vmap
            def to_sac(state, key):
                return sac.from_inac(nnx.merge(graphdef, state), key)

            states = to_sac(states, seed_keys)
            update, act, mean_action = sac_fns(sac)
        else:
            update, act, mean_action = inac_fns(graphdef, cfg)

    # ---- evaluation: mean action, eval_episodes parallel episodes per seed ----
    E = args.eval_episodes

    @jax.jit
    def evaluate(states, key):
        def one_seed(state, key):
            obs, est = jax.vmap(env.reset, (0, None))(jax.random.split(key, E), params)

            def step(carry, _):
                obs, est, ret, alive = carry
                action = mean_action(state, obs)
                obs, est, r, term, trunc, _ = jax.vmap(env.step, (0, 0, 0, None))(
                    jax.random.split(key, E), est, action, params
                )
                ret = ret + alive * r
                return (obs, est, ret, alive & ~(term | trunc)), None

            init = (obs, est, jnp.zeros(E), jnp.ones(E, bool))
            (_, _, ret, _), _ = jax.lax.scan(
                step, init, None, params.max_steps_in_episode
            )
            return ret.mean()

        return jax.vmap(one_seed)(states, jax.random.split(key, S))

    def log_eval(states, step, key):
        t = time.time()
        returns = np.asarray(evaluate(states, key))
        for i, lg in enumerate(loggers):
            lg.log_eval_return(step, returns[i])
            lg.log_scalar("time/eval_s", time.time() - t, step)
        print(
            f"step {step:>7d} eval {np.round(returns, 1)} ({time.time() - t:.1f}s)",
            flush=True,
        )

    key, k = jax.random.split(key)
    log_eval(states, 0, k)

    # ---- online fine-tuning ----
    online = {
        "obs": jnp.zeros((S, args.online_steps, obs_dim)),
        "action": jnp.zeros((S, args.online_steps, act_dim)),
        "reward": jnp.zeros((S, args.online_steps)),
        "terminated": jnp.zeros((S, args.online_steps), bool),
        "next_obs": jnp.zeros((S, args.online_steps, obs_dim)),
    }
    key, k = jax.random.split(key)
    obs, env_state = jax.vmap(env.reset, (0, None))(jax.random.split(k, S), params)
    ep_ret = jnp.zeros(S)
    random_steps = args.random_steps if (args.dataset is None) else 0

    def learn(state, online, count, key):
        k_s, k_u = jax.random.split(key)
        batch = sample(offline, n_off, online, count, k_s, args.batch_size)
        return update(state, batch, k_u)

    def make_chunk(length, learning):
        @jax.jit
        def chunk(states, online, obs, env_state, ep_ret, count, key):
            def body(carry, key):
                states, online, obs, env_state, ep_ret, count = carry
                k_a, k_e, k_u = jax.random.split(key, 3)

                if learning:
                    action = jax.vmap(act)(states, obs, jax.random.split(k_a, S))
                else:
                    action = jax.random.uniform(k_a, (S, act_dim), minval=-1, maxval=1)
                action = jnp.clip(action, -1.0, 1.0)  # what the env executes
                obs2, env_state, r, term, trunc, info = jax.vmap(
                    env.step, (0, 0, 0, None)
                )(jax.random.split(k_e, S), env_state, action, params)
                row = {
                    "obs": obs,
                    "action": action,
                    "reward": r,
                    "terminated": term,
                    "next_obs": info["final_observation"],
                }
                online = jax.tree.map(lambda b, x: b.at[:, count].set(x), online, row)
                count = count + 1
                ep_ret = ep_ret + r
                done = term | trunc
                finished = jnp.where(done, ep_ret, jnp.nan)
                ep_ret = jnp.where(done, 0.0, ep_ret)
                if learning:
                    states, losses = jax.vmap(
                        lambda st, on, k: learn(st, on, count, k)
                    )(states, online, jax.random.split(k_u, S))
                else:
                    losses = {}
                return (states, online, obs2, env_state, ep_ret, count), (
                    finished,
                    losses,
                )

            carry = (states, online, obs, env_state, ep_ret, count)
            carry, (finished, losses) = jax.lax.scan(
                body, carry, jax.random.split(key, length)
            )
            return carry, finished, losses

        return chunk

    if args.algo == "sac":
        off_n = float(n_off)
        off_sum = offline["obs"][:n_off].sum(0) if n_off else jnp.zeros(obs_dim)
        off_sq = (offline["obs"][:n_off] ** 2).sum(0) if n_off else jnp.zeros(obs_dim)

        @jax.jit
        def refresh_stats(states, online_obs, count):
            def one(state, obs_s):
                mask = (jnp.arange(obs_s.shape[0]) < count)[:, None]
                n = off_n + count
                mean = (off_sum + jnp.where(mask, obs_s, 0.0).sum(0)) / n
                sq = (off_sq + jnp.where(mask, obs_s**2, 0.0).sum(0)) / n
                std = jnp.sqrt(jnp.maximum(sq - mean**2, 0.0)) + 1e-6
                return sac.set_obs_stats(state, mean, std)

            return jax.vmap(one)(states, online_obs)

        if n_off:  # prefilled: statistics of the dataset before the first step
            states = refresh_stats(states, online["obs"], jnp.int32(0))
    else:

        def refresh_stats(states, online_obs, count):
            return states

    count = 0
    t0 = time.time()
    if random_steps:
        key, k = jax.random.split(key)
        carry, _, _ = make_chunk(random_steps, False)(
            states, online, obs, env_state, ep_ret, jnp.int32(count), k
        )
        states, online, obs, env_state, ep_ret, _ = carry
        count = random_steps
    states = refresh_stats(states, online["obs"], jnp.int32(count))
    learn_chunk = {}
    period = args.stats_every if args.algo == "sac" else args.eval_every
    while count < args.online_steps:
        length = min(
            period - count % period,
            args.eval_every - count % args.eval_every,
            args.online_steps - count,
        )
        if length not in learn_chunk:
            learn_chunk[length] = make_chunk(length, True)
        key, k = jax.random.split(key)
        carry, finished, losses = learn_chunk[length](
            states, online, obs, env_state, ep_ret, jnp.int32(count), k
        )
        states, online, obs, env_state, ep_ret, _ = carry
        count += length
        states = refresh_stats(states, online["obs"], jnp.int32(count))
        if count % args.eval_every and count != args.online_steps:
            continue  # stats refresh only; log at eval boundaries
        log_means(
            "online", {k: jnp.moveaxis(v, 0, 1) for k, v in losses.items()}, count
        )
        fin = np.asarray(finished)  # (T, S)
        for i, lg in enumerate(loggers):
            vals = fin[:, i][~np.isnan(fin[:, i])]
            if vals.size:
                lg.log_scalar("train/episode_return", float(vals.mean()), count)
        key, k = jax.random.split(key)
        print(f"online {count:>7d} steps ({time.time() - t0:.0f}s)", flush=True)
        log_eval(states, count, k)

    for lg in loggers:
        lg.close()
    open(os.path.join(run_dir, "COMPLETE"), "w").close()


if __name__ == "__main__":
    main(tyro.cli(Args))
