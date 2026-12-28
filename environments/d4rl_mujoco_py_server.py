"""Stateless MuJoCo 2.1.0 (mujoco-py) physics server for the D4RL environments.

Runs under a separate Python that has mujoco-py 2.1.2.14 + MuJoCo 2.1.0, the
engine D4RL was recorded with (recorded transitions replay to float32
precision; MuJoCo >= 2.1.1 compiles capsule inertias differently and >= 3.2
generates capsule-plane contacts differently, so modern MuJoCo/MJX does not).

Do not import this module from the main environment: it is executed as a
script by :mod:`environments.d4rl_remote`.

Protocol (binary, little-endian, over stdin/stdout):
  startup: one JSON line with nq, nv, nu, qpos0, dt (timestep * frame_skip).
  request: int64 n, then n rows of float64
           [qpos (nq), qvel (nv), qacc_warmstart (nv), ctrl (nu), after_reset].
  reply:   n rows of float64 [qpos, qvel, qacc_warmstart] after frame_skip mj_steps.
The server holds no episode state. The constraint solver's warm start is part
of the state: this engine's solver does not fully converge, so it depends on
where it starts. ``after_reset`` = 1 runs mj_forward with ctrl = 0 before stepping, as gym's
reset does (sim.reset() zeroes ctrl, then set_state calls sim.forward(); under
RK4 that seeds the warm start). With both, a JAX rollout reproduces a gym episode bit for bit.
"""

import json
import struct
import sys

import mujoco_py
import numpy as np


def main():
    xml_path, frame_skip = sys.argv[1], int(sys.argv[2])
    sim = mujoco_py.MjSim(mujoco_py.load_model_from_path(xml_path))
    m = sim.model
    nq, nv, nu = m.nq, m.nv, m.nu
    out = sys.stdout.buffer
    out.write(
        (
            json.dumps(
                {
                    "nq": nq,
                    "nv": nv,
                    "nu": nu,
                    "qpos0": sim.data.qpos.tolist(),
                    "ctrlrange": m.actuator_ctrlrange.tolist(),
                    "dt": m.opt.timestep * frame_skip,
                    "mujoco": mujoco_py.__version__,
                }
            )
            + "\n"
        ).encode()
    )
    out.flush()
    inp = sys.stdin.buffer
    width = nq + 2 * nv + nu + 1
    while True:
        header = inp.read(8)
        if len(header) < 8:
            return
        (n,) = struct.unpack("<q", header)
        rows = np.frombuffer(inp.read(n * width * 8), np.float64).reshape(n, width)
        res = np.empty((n, nq + 2 * nv))
        for k in range(n):
            sim.data.qpos[:] = rows[k, :nq]
            sim.data.qvel[:] = rows[k, nq : nq + nv]
            sim.data.qacc_warmstart[:] = rows[k, nq + nv : nq + 2 * nv]
            if rows[k, -1]:
                # gym's reset: sim.reset() zeroes ctrl, then set_state() runs
                # mj_forward, whose solve (under RK4) seeds the warm start.
                sim.data.ctrl[:] = 0.0
                sim.forward()
            sim.data.ctrl[:] = rows[k, nq + 2 * nv : -1]
            for _ in range(frame_skip):
                sim.step()
            res[k, :nq] = sim.data.qpos
            res[k, nq : nq + nv] = sim.data.qvel
            res[k, nq + nv :] = sim.data.qacc_warmstart
        out.write(res.tobytes())
        out.flush()


if __name__ == "__main__":
    main()
