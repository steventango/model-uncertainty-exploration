"""Model-free offline-to-online baselines on the D4RL envs (environments/d4rl_remote.py).

Arms (``--algo``):

- ``inac``: In-Sample Actor-Critic (Xiao et al., 2023; ``inac.py``) pretrained
  offline for ``--offline-updates``, then fine-tuned online with InAC updates,
  the offline data kept in the buffer: "InAC fine-tuning" in Wang, White &
  White (2025, arXiv 2505.00913), without their Automatic Jump Start.
- ``sac``: ``sac.py``, the SAC inside the model-based agent (tanh-squashed
  Gaussian, automatic temperature, same config: ``config.SACConfig``), on real
  data only. With ``--dataset`` the buffer is prefilled with the dataset and
  there is no pretraining; without it, scratch, after ``--random-steps`` of
  uniform-random actions. Observation statistics are refreshed every
  ``--stats-every`` steps from the rows SAC samples, as the agent does.
- ``sac_from_inac``: SAC with automatic temperature fine-tuning the
  offline-pretrained InAC networks, temperature initialised to InAC's tau,
  offline data in the buffer (2505.00913's SAC fine-tuning baseline). InAC's
  policy is an unsquashed Gaussian, so the critic gets actions clipped to the
  action bounds (what the env executes); unclipped, the critic extrapolates
  beyond the data's [-1, 1] and SAC's policy inflates its std to exploit it.

Settings follow 2505.00913 ("Experiment Details"): 2 hidden layers of 256,
batch 256, learning rate 3e-4 offline and online, buffer initialised with the
dataset; 1M offline updates (their offline InAC curves); one update per env
step. Seeds are vmapped; evaluation matches main.py (mean action, return
averaged over ``--eval-episodes`` parallel episodes, every ``--eval-every``).
"""

import dataclasses
import functools
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Literal

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tyro
from flax import nnx

import inac
from config import ENNConfig, SACConfig
from environments.d4rl_remote import make_d4rl_env
from logger import ExperimentLogger
from offline_data import load_d4rl_transitions
from sac import SAC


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
    """--algo sac: the model-based agent's setting (MBPO's HalfCheetah value)."""
    stats_every: int = 250
    """--algo sac: steps between observation-statistic refreshes (the agent's
    rollout length)."""
    eval_every: int = 5000
    eval_episodes: int = 10
    offline_chunk: int = 50_000
    """Offline updates per jitted call (progress/log granularity)."""
    log_dir: str = "runs/offline_to_online"
    label: str = ""
    train_env: Literal[
        "real", "true_model", "learned_model", "learned_online", "true_online"
    ] = "real"
    """--algo sac from scratch: where SAC gathers its experience (sac_model_env.py);
    evaluation is always in the real env."""
    model_dataset: str = "coverage"
    """learned_model: the data the frozen model is trained on ("coverage": the
    env's uniform-coverage file in $MODEL_EVAL_COVERAGE_DIR), or a .hdf5 path."""
    model_rounds: int = 160
    """learned_model: training rounds of the model's update steps (MBPO's 40k
    Pendulum run trains 160)."""
    model: ENNConfig = dataclasses.field(default_factory=ENNConfig)
    model_steps_per_real: int = 20
    """learned_online: SAC env steps (and updates) in the model per real step
    (MBPO's 20 updates per real step)."""
    model_buffer: int = 1_000_000
    beta: float = 0.0
    """learned_online: SAC's model reward is r + beta * EIG (the model's
    epistemic information gain), as MBPO's --beta."""
    alpha: float = 1.0
    """*_online --dual: the explore learner's task-reward weight (0: EIG only,
    as MBPO's --alpha 0 --beta 1); the evaluated learner always uses r."""
    dual: bool = False
    """*_online: MBPO's two learners. The explore learner (reward r + beta * EIG)
    acts in the real env; an eval learner (reward r) trains on its own model
    rollouts from the same model and is the one evaluated."""
    """learned_online: SAC's replay buffer of model transitions (FIFO)."""


class Temperature(nnx.Module):
    def __init__(self, init: float):
        self.log_alpha = nnx.Param(jnp.log(jnp.asarray(init, jnp.float32)))


class Learner(nnx.Module):
    """InAC networks + optimizers, plus SAC's learned temperature (initialised to
    InAC's tau, so sac_from_inac starts at the offline temperature)."""

    def __init__(self, obs_dim, act_dim, args: Args, rngs: nnx.Rngs):
        self.agent = inac.InACAgent(
            obs_dim, act_dim, args.hidden_dim, False, action_range=1.0, rngs=rngs
        )
        self.opts = inac.InACOptimizers(self.agent, args.lr)
        self.temp = Temperature(args.tau)
        self.alpha_opt = nnx.Optimizer(self.temp, optax.adam(args.lr), wrt=nnx.Param)


def sac_auto_update(learner: Learner, batch, key, cfg):
    """SAC (Haarnoja et al., 2018b) with automatic temperature, on InAC's networks."""
    agent = learner.agent
    obs, action, reward, terminated, next_obs = batch
    alpha = jnp.exp(learner.temp.log_alpha[...])
    key_q, key_pi = jax.random.split(key)

    next_a, next_logp = agent.pi(next_obs).sample_and_log_prob(seed=key_q)
    next_q = agent.q_target(next_obs, jnp.clip(next_a, -1.0, 1.0))[0]
    q_target = jax.lax.stop_gradient(
        reward + cfg["GAMMA"] * (1.0 - terminated) * (next_q - alpha * next_logp)
    )

    def q_loss_fn(q):
        min_q, q1, q2 = q(obs, action)
        return 0.5 * (
            ((q_target - q1) ** 2).mean() + ((q_target - q2) ** 2).mean()
        ), min_q

    (loss_q, min_q), grads = nnx.value_and_grad(q_loss_fn, has_aux=True)(agent.q)
    learner.opts.q.update(agent.q, grads)

    def pi_loss_fn(pi_net):
        a, logp = pi_net(obs).sample_and_log_prob(seed=key_pi)
        return (alpha * logp - agent.q(obs, jnp.clip(a, -1.0, 1.0))[0]).mean(), logp

    (loss_pi, logp), grads = nnx.value_and_grad(pi_loss_fn, has_aux=True)(agent.pi)
    learner.opts.pi.update(agent.pi, grads)

    entropy_gap = jax.lax.stop_gradient(logp + cfg["TARGET_ENTROPY"])

    def alpha_loss_fn(temp):
        return -(temp.log_alpha[...] * entropy_gap).mean()

    loss_alpha, grads = nnx.value_and_grad(alpha_loss_fn)(learner.temp)
    learner.alpha_opt.update(learner.temp, grads)

    inac._polyak_update(agent.q, agent.q_target, cfg["POLYAK"])
    return {
        "actor": loss_pi,
        "critic": loss_q,
        "alpha_loss": loss_alpha,
        "alpha": alpha,
        "q_info": min_q.mean(),
        "logp_info": logp.mean(),
    }


def inac_learner_update(learner: Learner, batch, key, cfg):
    return inac.inac_update(learner.agent, learner.opts, batch, key, cfg)


UPDATES = {"inac": inac_learner_update, "sac": sac_auto_update}


def sample(offline, n_off, online, count, key, batch_size):
    """Uniform over the n_off offline rows (shared by all seeds) and this seed's
    first ``count`` online rows."""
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


def _run_dyna(args, env, params, model_env, learner, model_params, states,
              update_one, act_fn, refresh_stats, log_eval, loggers, key,
              eval_states=None):
    """--train-env learned_online: blocks of stats_every real steps. Each block SAC
    acts in the real env (transitions train the model only), the model retrains
    on all real data, then SAC takes model_steps_per_real env steps and updates
    per real step inside the model. random_steps real steps of uniform actions
    seed the model first. Logged against real-env steps."""
    S, R, B, K = len(loggers), args.online_steps, args.stats_every, args.model_steps_per_real
    obs_dim = env.observation_space(params).shape[0]
    act_dim = env.action_space(params).shape[0]

    def buffer(n):
        return {
            "obs": jnp.zeros((S, n, obs_dim)),
            "action": jnp.zeros((S, n, act_dim)),
            "reward": jnp.zeros((S, n)),
            "terminated": jnp.zeros((S, n), bool),
            "next_obs": jnp.zeros((S, n, obs_dim)),
        }

    real, MB = buffer(R), min(args.model_buffer, R * K)
    # learners: [explore] or, with --dual, [explore (r + beta EIG), eval (r)]
    if args.alpha != 1.0 and eval_states is None:
        raise ValueError("--alpha != 1 needs --dual (the evaluated learner must see r)")
    learners = [{"states": states, "mbuf": buffer(MB), "beta": args.beta, "alpha": args.alpha}]
    if eval_states is not None:
        learners.append({"states": eval_states, "mbuf": buffer(MB), "beta": 0.0, "alpha": 1.0})

    @functools.partial(jax.jit, static_argnums=(5, 6))
    def collect(states, real, obs, est, key, n, learn, count):
        def body(carry, key):
            real, obs, est, ret, count = carry
            k_a, k_e = jax.random.split(key)
            if learn:
                a = jax.vmap(act_fn)(states, obs, jax.random.split(k_a, S))
            else:
                a = jax.random.uniform(k_a, (S, act_dim), minval=-1, maxval=1)
            a = jnp.clip(a, -1.0, 1.0)
            obs2, est, r, term, trunc, info = jax.vmap(env.step, (0, 0, 0, None))(
                jax.random.split(k_e, S), est, a, params
            )
            row = {"obs": obs, "action": a, "reward": r, "terminated": term,
                   "next_obs": info["final_observation"]}
            real = jax.tree.map(lambda b, x: b.at[:, count].set(x), real, row)
            ret = ret + r
            done = term | trunc
            fin = jnp.where(done, ret, jnp.nan)
            return (real, obs2, est, jnp.where(done, 0.0, ret), count + 1), fin

        carry = (real, obs, est, jnp.zeros(S), count)
        (real, obs, est, _, _), fin = jax.lax.scan(body, carry, jax.random.split(key, n))
        return real, obs, est, fin

    @functools.partial(jax.jit, static_argnums=(6,))
    def plan(states, mbuf, mobs, mest, mparams, key, n, mcount):
        def body(carry, key):
            states, mbuf, mobs, mest, mcount = carry
            k_a, k_e, k_u = jax.random.split(key, 3)
            a = jnp.clip(jax.vmap(act_fn)(states, mobs, jax.random.split(k_a, S)), -1.0, 1.0)
            obs2, mest, r, term, _, info = jax.vmap(model_env.step)(
                jax.random.split(k_e, S), mest, a, mparams
            )
            row = {"obs": mobs, "action": a, "reward": r, "terminated": term,
                   "next_obs": info["final_observation"]}
            mbuf = jax.tree.map(lambda b, x: b.at[:, mcount % MB].set(x), mbuf, row)
            mcount = mcount + 1
            states, losses = jax.vmap(
                lambda st, on, k: update_one(st, on, jnp.minimum(mcount, MB), k)
            )(states, mbuf, jax.random.split(k_u, S))
            return (states, mbuf, obs2, mest, mcount), losses

        carry = (states, mbuf, mobs, mest, mcount)
        (states, mbuf, mobs, mest, mcount), losses = jax.lax.scan(
            body, carry, jax.random.split(key, n)
        )
        return states, mbuf, mobs, mest, jax.tree.map(lambda x: x[-1], losses)

    key, k_r = jax.random.split(key)
    obs, est = jax.vmap(env.reset)(jax.random.split(k_r, S))
    count, mcount, t0 = 0, 0, time.time()
    next_eval = args.eval_every
    while count < R:
        learn = count >= args.random_steps
        n = min(B, R - count) if learn else min(args.random_steps, R)
        key, k = jax.random.split(key)
        real, obs, est, fin = collect(
            learners[0]["states"], real, obs, est, k, n, learn, jnp.int32(count)
        )
        count += n
        fin = np.asarray(fin)
        for i, lg in enumerate(loggers):
            vals = fin[:, i][~np.isnan(fin[:, i])]
            if vals.size:
                lg.log_scalar("train/real_episode_return", float(vals.mean()), count)
        mparams = model_params if learner is None else learner.retrain(real, count)
        for ln in learners:
            mp = {**mparams, "beta": jnp.full(S, ln["beta"]), "alpha": jnp.full(S, ln["alpha"])}
            if "mobs" not in ln:
                key, k = jax.random.split(key)
                ln["mobs"], ln["mest"] = jax.vmap(model_env.reset)(jax.random.split(k, S), mp)
            key, k = jax.random.split(key)
            ln["states"], ln["mbuf"], ln["mobs"], ln["mest"], ln["losses"] = plan(
                ln["states"], ln["mbuf"], ln["mobs"], ln["mest"], mp, k, n * K,
                jnp.int32(mcount),
            )
            ln["states"] = refresh_stats(
                ln["states"], ln["mbuf"]["obs"], jnp.int32(min(mcount + n * K, MB))
            )
        mcount += n * K
        losses, states = learners[-1]["losses"], learners[-1]["states"]  # evaluated
        if count >= next_eval or count == R:
            next_eval += args.eval_every
            for name, v in losses.items():
                for i, lg in enumerate(loggers):
                    lg.log_scalar(f"online/{name}", float(np.asarray(v)[i]), count)
            print(f"online {count:>7d} real steps, {mcount} model steps "
                  f"({time.time() - t0:.0f}s)", flush=True)
            key, k = jax.random.split(key)
            log_eval(states, count, k)


class GymnaxEnv:
    """A gymnax env with the D4RL env's interface: actions in [-1, 1] rescaled
    to the env's bounds; step returns (obs, state, reward, terminated,
    truncated, info) with info["final_observation"], resetting on done."""

    def __init__(self, name):
        self.env, self.default_params = gymnax.make(name)
        space = self.env.action_space(self.default_params)
        self.low, self.high = jnp.asarray(space.low), jnp.asarray(space.high)

    def observation_space(self, params):
        return self.env.observation_space(params)

    def action_space(self, params):
        return self.env.action_space(params)

    def reset(self, key, params=None):
        return self.env.reset(key, params or self.default_params)

    def step(self, key, state, action, params):
        # gymnax's own step resets on termination or truncation (step_env alone
        # never truncates, so Pendulum ran past 200 steps without a reset).
        a = self.low + (action + 1.0) * 0.5 * (self.high - self.low)
        return self.env.step(key, state, a, params)


def main(args: Args):
    env = (
        make_d4rl_env(args.env) if args.env.startswith("D4RL-") else GymnaxEnv(args.env)
    )
    params = env.default_params
    obs_dim = env.observation_space(params).shape[0]
    act_dim = env.action_space(params).shape[0]
    S = args.num_seeds
    seeds = np.arange(args.seed, args.seed + S)

    if args.dataset is not None:
        import sac_model_env  # "coverage": the env's uniform-coverage file

        path = sac_model_env.dataset_path(args.dataset, args.env)
        data, _, _, behaviour_return = load_d4rl_transitions(path)
        space = env.action_space(params)
        lo, hi = jnp.asarray(space.low), jnp.asarray(space.high)
        # the agents act in [-1, 1] (the env rescales); coverage files store env units
        data = data._replace(action=2.0 * (data.action - lo) / (hi - lo) - 1.0)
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

    cfg = {
        "TAU": args.tau,
        "GAMMA": args.gamma,
        "POLYAK": args.polyak,
        "EPS": args.eps,
        "EXP_THRESHOLD": args.exp_threshold,
        "TARGET_ENTROPY": -float(act_dim),
    }
    seed_keys = jax.vmap(jax.random.key)(jnp.asarray(seeds, jnp.uint32))
    if args.algo == "sac":
        sac = SAC(
            dataclasses.replace(SACConfig(), target_entropy=args.sac_target_entropy),
            obs_dim,
            act_dim,
        )
        states = jax.jit(jax.vmap(sac.init))(seed_keys)

        def update_one(state, online, count, key, update_fn=None):
            k_s, k_u = jax.random.split(key)
            o, a, r, term, no = sample(
                offline, n_off, online, count, k_s, args.batch_size
            )
            return sac.update(state, (o, a, r, no, term), k_u)

        def act_fn(state, obs, key):
            return sac.act(state.actor, obs, key)

        def mean_action(state, obs):
            return jnp.tanh(sac.actor(state.actor).dist(obs)[1])

    else:
        online_update = UPDATES["inac" if args.algo == "inac" else "sac"]
        graphdef, _ = nnx.split(Learner(obs_dim, act_dim, args, nnx.Rngs(0)))

        def init(key):
            return nnx.split(Learner(obs_dim, act_dim, args, nnx.Rngs(key)))[1]

        states = jax.jit(jax.vmap(init))(seed_keys)

        def update_one(state, online, count, key, update_fn=online_update):
            learner = nnx.merge(graphdef, state)
            k_s, k_u = jax.random.split(key)
            batch = sample(offline, n_off, online, count, k_s, args.batch_size)
            losses = update_fn(learner, batch, k_u, cfg)
            return nnx.state(learner), losses

        def act_fn(state, obs, key):
            return nnx.merge(graphdef, state).agent.pi(obs).sample(seed=key)

        def mean_action(state, obs):
            return nnx.merge(graphdef, state).agent.pi(obs).mean()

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

    # ---- evaluation: mean action, eval_episodes parallel episodes per seed ----
    E = args.eval_episodes

    @jax.jit
    def evaluate(states, key):
        def one_seed(state, key):
            obs, est = jax.vmap(env.reset)(jax.random.split(key, E))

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

    key = jax.random.key(args.seed + 10_000)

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

    # ---- offline pretraining (InAC on the dataset alone) ----
    empty_online = jax.tree.map(lambda x: x[:1], offline)
    offline_sac = args.algo == "sac" and args.dataset is not None and args.online_steps == 0
    if offline_sac:  # SAC on the dataset alone: obs stats of the data first
        mean, std = offline["obs"].mean(0), offline["obs"].std(0) + 1e-6
        states = jax.vmap(lambda st: sac.set_obs_stats(st, mean, std))(states)
    if args.algo in ("inac", "sac_from_inac") or offline_sac:

        @jax.jit
        def offline_chunk(states, key):
            def body(states, key):
                return jax.vmap(
                    lambda st, k: update_one(
                        st, empty_online, 0, k, inac_learner_update
                    )
                )(states, jax.random.split(key, S))

            return jax.lax.scan(body, states, jax.random.split(key, args.offline_chunk))

        n_chunks = math.ceil(args.offline_updates / args.offline_chunk)
        t0 = time.time()
        for c in range(n_chunks):
            key, k = jax.random.split(key)
            states, losses = offline_chunk(states, k)
            done = (c + 1) * args.offline_chunk
            log_means("offline", losses, done)
            print(f"offline {done:>8d} updates ({time.time() - t0:.0f}s)", flush=True)

    key, k = jax.random.split(key)
    log_eval(states, 0, k)
    if args.online_steps == 0:
        for lg in loggers:
            lg.close()
        open(os.path.join(run_dir, "COMPLETE"), "w").close()
        return

    # ---- online fine-tuning ----
    online = {
        "obs": jnp.zeros((S, args.online_steps, obs_dim)),
        "action": jnp.zeros((S, args.online_steps, act_dim)),
        "reward": jnp.zeros((S, args.online_steps)),
        "terminated": jnp.zeros((S, args.online_steps), bool),
        "next_obs": jnp.zeros((S, args.online_steps, obs_dim)),
    }
    learner = None
    if args.train_env == "real":

        def train_reset(keys):
            return jax.vmap(env.reset)(keys)

        def train_step(keys, state, action):
            return jax.vmap(env.step, (0, 0, 0, None))(keys, state, action, params)

    else:
        if args.algo != "sac" or args.dataset is not None:
            raise ValueError("--train-env needs --algo sac from scratch")
        import sac_model_env

        key, k = jax.random.split(key)
        train_env, train_params, learner = sac_model_env.build(args, S, k)

        def train_reset(keys):
            return jax.vmap(train_env.reset)(keys, train_params)

        def train_step(keys, state, action):
            return jax.vmap(train_env.step)(keys, state, action, train_params)

    key, k = jax.random.split(key)
    obs, env_state = train_reset(jax.random.split(k, S))
    ep_ret = jnp.zeros(S)
    random_steps = args.random_steps if (args.dataset is None) else 0

    def make_chunk(length, learn):
        @jax.jit
        def chunk(states, online, obs, env_state, ep_ret, count, key):
            def body(carry, key):
                states, online, obs, env_state, ep_ret, count = carry
                k_a, k_e, k_u = jax.random.split(key, 3)

                if learn:
                    action = jax.vmap(act_fn)(states, obs, jax.random.split(k_a, S))
                else:
                    action = jax.random.uniform(k_a, (S, act_dim), minval=-1, maxval=1)
                action = jnp.clip(action, -1.0, 1.0)  # what the env executes
                obs2, env_state, r, term, trunc, info = train_step(
                    jax.random.split(k_e, S), env_state, action
                )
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
                if learn:
                    states, losses = jax.vmap(
                        lambda st, on, k: update_one(st, on, count, k)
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

    if args.train_env.endswith("_online"):
        eval_states = None
        if args.dual:
            eval_states = jax.jit(jax.vmap(sac.init))(
                jax.vmap(jax.random.fold_in, (0, None))(seed_keys, 1)
            )
        _run_dyna(args, env, params, train_env, learner, train_params, states, update_one,
                  act_fn, refresh_stats, log_eval, loggers, key, eval_states)
        for lg in loggers:
            lg.close()
        open(os.path.join(run_dir, "COMPLETE"), "w").close()
        return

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
        if count % args.eval_every == 0 or count == args.online_steps:
            log_eval(states, count, k)

    for lg in loggers:
        lg.close()
    open(os.path.join(run_dir, "COMPLETE"), "w").close()


if __name__ == "__main__":
    main(tyro.cli(Args))
