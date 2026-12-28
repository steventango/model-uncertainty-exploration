from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@partial(jax.jit, static_argnums=1)
def vsplit(keys, num=2):
    return jax.vmap(lambda k: jax.random.split(k, num), out_axes=1)(keys)


def seed_slice(tree, idx):
    """Index every leaf of a batched pytree, e.g. pick one seed (or (seed, config))."""
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def make_compacting_while(
    cond: Callable[[Any], jax.Array],
    body: Callable[[Any, Any, Any], Any],
    min_rows: int = 2,
) -> Callable[[Any, Any, Any], Any]:
    """``vmap(while_loop)`` that stops computing rows (seeds) which have finished.

    A vmapped ``while_loop`` runs every row until the last one is done and discards the
    finished rows' work. Here, once at most half of the rows are still running they are
    gathered into a batch of half the width (compiled once per width), down to
    ``min_rows``. Rows never interact, so each takes the same steps either way.

    ``cond(carry) -> bool`` and ``body(shared, per_row, carry) -> carry`` see one row.
    Returns ``loop(shared, per_row, carry) -> carry``, whose ``per_row`` and ``carry``
    leaves have a leading row axis; ``shared`` is passed to every row as is. Keep loop
    bounds in ``shared``: a per-row bound turns inner loops into batched ones.
    """
    batched_cond = jax.vmap(cond)
    batched_body = jax.vmap(body, in_axes=(None, 0, 0))

    @partial(jax.jit, static_argnames="target")
    def run(shared, per_row, carry, target):
        """Step until at most ``target`` rows are running."""

        def step(state):
            carry, active = state
            new = batched_body(shared, per_row, carry)

            def keep_finished(n, o):
                return jnp.where(active.reshape(active.shape + (1,) * (n.ndim - 1)), n, o)

            carry = jax.tree.map(keep_finished, new, carry)
            return carry, batched_cond(carry)

        return jax.lax.while_loop(
            lambda state: state[1].sum() > target, step, (carry, batched_cond(carry))
        )

    @jax.jit
    def take(tree, rows):
        return jax.tree.map(lambda x: x[rows], tree)

    @jax.jit
    def put(tree, rows, update):
        return jax.tree.map(lambda x, u: x.at[rows].set(u), tree, update)

    def loop(shared, per_row, carry):
        full, rows = None, None  # every row's latest carry; which rows ``carry`` holds
        width = jax.tree.leaves(carry)[0].shape[0]
        while True:
            target = width // 2 if width // 2 >= min_rows else 0
            carry, active = run(shared, per_row, carry, target)
            full = carry if rows is None else put(full, rows, carry)
            running = np.asarray(active)
            if not running.any():
                return full
            # The running rows first; finished ones pad the batch to a fixed width.
            local = np.argsort(~running, kind="stable")[:target]
            rows = local if rows is None else rows[local]
            per_row, carry = take((per_row, carry), local)
            width = target

    return loop
