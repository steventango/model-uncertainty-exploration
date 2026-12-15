"""Write a uniform-coverage transition dataset in D4RL hdf5 format.

States uniform over the env's state space, actions uniform over the action box, and
next state, reward and termination from the true simulator. Each row is its own
one-step episode (``timeouts = ~terminals``), so ``offline_data.load_d4rl_transitions``
loads it and ``main.py --offline-dataset <file>`` jumpstarts from it.

State spaces:
* Pendulum-v1, MountainCarContinuous-v0 (gymnax): the 2-D state, over the ranges of
  ``env_config.sample_validation_batch`` (theta in [-pi, pi], theta_dot in [-8, 8];
  position in [-1.2, 0.6], velocity in [-0.07, 0.07]), stepped by
  ``ground_truth.true_transition``.
* D4RL HalfCheetah (all variants), Walker2d, Hopper (MuJoCo 2.1.0): each raw obs dim
  uniform within [min, max] of the body's pooled D4RL v2 files on disk (SinCos:
  sample the raw angle, then encode), root x = 0, stepped by
  ``model_eval.make_true_step``.

    python scripts/make_coverage_dataset.py --env D4RL-Walker2d --n 1000000 \\
        --out ~/data/coverage/D4RL-Walker2d.hdf5
"""

import argparse
import os
import sys
import time

import h5py
import jax
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import model_eval

CLASSIC_ENVS = ("Pendulum-v1", "MountainCarContinuous-v0")
CHUNK = 50_000


def classic_rows(env_name: str, n: int, seed: int) -> dict:
    import gymnax

    from env_config import sample_validation_batch
    from ground_truth import true_transition

    env, params = gymnax.make(env_name)
    _, obs, s1, s2, act = sample_validation_batch(
        jax.random.key(seed), env, params, env_name, n
    )
    step = jax.jit(
        jax.vmap(lambda a, b, u: true_transition(env, params, env_name, a, b, u))
    )
    delta, reward, term = step(s1, s2, act[:, 0])
    return {
        "observations": obs,
        "actions": act,
        "next_observations": obs + delta,
        "rewards": reward,
        "terminals": term,
    }


def d4rl_obs_box(env_name: str) -> tuple:
    """Per-dim [min, max] of the raw observations of the body's pooled D4RL files."""
    files = model_eval.d4rl_files(env_name)
    if not files:
        raise FileNotFoundError(f"no D4RL v2 file for {env_name}")
    lo = hi = None
    for path in files.values():
        with h5py.File(path, "r") as h:
            o = h["observations"][:]
        lo = o.min(0) if lo is None else np.minimum(lo, o.min(0))
        hi = o.max(0) if hi is None else np.maximum(hi, o.max(0))
    return lo.astype(np.float32), hi.astype(np.float32), sorted(files)


def d4rl_rows(env_name: str, n: int, seed: int) -> tuple:
    from environments.d4rl_remote import make_d4rl_env

    env = make_d4rl_env(env_name)
    step = jax.jit(model_eval.make_true_step(env, env_name))
    lo, hi, datasets = d4rl_obs_box(env_name)
    space = env.action_space(env.default_params)
    a_lo, a_hi = np.asarray(space.low), np.asarray(space.high)
    rng = np.random.default_rng(seed)
    raw = rng.uniform(lo, hi, (n, lo.shape[0])).astype(np.float32)
    obs = model_eval.to_sincos(raw) if env_name.endswith("-SinCos") else raw
    act = rng.uniform(a_lo, a_hi, (n, a_lo.shape[0])).astype(np.float32)
    outs = [step(obs[i : i + CHUNK], act[i : i + CHUNK]) for i in range(0, n, CHUNK)]
    nxt, reward, term = (
        np.concatenate([np.asarray(o[k]) for o in outs]) for k in range(3)
    )
    rows = {
        "observations": obs,
        "actions": act,
        "next_observations": nxt,
        "rewards": reward,
        "terminals": term,
    }
    return rows, {"raw_obs_low": lo, "raw_obs_high": hi, "box_datasets": datasets}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--env", required=True)
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    t0 = time.time()
    if args.env in CLASSIC_ENVS:
        rows, attrs = classic_rows(args.env, args.n, args.seed), {}
    elif model_eval.d4rl_body(args.env) is not None:
        rows, attrs = d4rl_rows(args.env, args.n, args.seed)
    else:
        raise ValueError(f"unsupported env {args.env}")
    rows = {k: np.asarray(v) for k, v in rows.items()}
    secs = time.time() - t0
    if not all(np.isfinite(v).all() for v in rows.values()):
        raise FloatingPointError("non-finite values in the generated rows")

    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    term = rows["terminals"].astype(bool)
    with h5py.File(out, "w") as h:
        for k in ("observations", "actions", "next_observations", "rewards"):
            h.create_dataset(k, data=rows[k].astype(np.float32))
        h.create_dataset("terminals", data=term)
        h.create_dataset("timeouts", data=~term)
        h.attrs.update({"env": args.env, "seed": args.seed, **attrs})
    print(
        f"{args.env}: {args.n} rows in {secs:.1f}s ({args.n / secs:.0f} rows/s), "
        f"terminal {term.mean():.3f} -> {out}"
    )


if __name__ == "__main__":
    main()
