"""The compacting loop must take every row through exactly the steps vmap would."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from batching import make_compacting_while


def cond(carry):
    return carry["i"] < carry["n"]


def body(shared, per_row, carry):
    key, k = jax.random.split(carry["key"])
    x = jnp.tanh(per_row @ carry["x"]) * shared + jax.random.normal(k, carry["x"].shape)
    return {**carry, "key": key, "x": x, "i": carry["i"] + 1}


STEPS = {
    "staggered": [3, 17, 1, 9, 4, 4, 30, 2, 5, 6],
    "all equal": [5] * 10,
    "one straggler": [1] * 9 + [40],
    "never starts": [0] * 6,
    "some never start": [0, 7, 0, 3, 0],
    "one row": [4],
    "three rows": [2, 9, 5],
}


@pytest.mark.parametrize("min_rows", [1, 2, 100])
@pytest.mark.parametrize("steps", STEPS.values(), ids=STEPS.keys())
def test_matches_vmapped_while_loop(steps, min_rows):
    n = len(steps)
    weights = jax.random.normal(jax.random.key(0), (n, 4, 4))
    carry = {
        "key": jax.random.split(jax.random.key(1), n),
        "x": jnp.ones((n, 4)),
        "i": jnp.zeros(n, jnp.int32),
        "n": jnp.asarray(steps),
    }
    shared = jnp.asarray(0.9)

    def reference(w, c):
        return jax.lax.while_loop(cond, lambda c: body(shared, w, c), c)

    expected = jax.jit(jax.vmap(reference))(weights, carry)
    got = make_compacting_while(cond, body, min_rows)(shared, weights, carry)
    np.testing.assert_array_equal(got["i"], steps)
    np.testing.assert_array_equal(
        jax.random.key_data(got["key"]), jax.random.key_data(expected["key"])
    )
    np.testing.assert_allclose(got["x"], expected["x"], rtol=1e-6)


def test_finished_rows_leave_the_batch():
    widths = []

    def counting(shared, per_row, carry):
        jax.debug.callback(lambda _: widths.append(1), carry["i"])
        return body(shared, per_row, carry)

    steps = STEPS["one straggler"]
    carry = {
        "key": jax.random.split(jax.random.key(1), 10),
        "x": jnp.ones((10, 4)),
        "i": jnp.zeros(10, jnp.int32),
        "n": jnp.asarray(steps),
    }
    loop = make_compacting_while(cond, counting)
    loop(jnp.asarray(0.9), jnp.zeros((10, 4, 4)), carry)
    jax.effects_barrier()
    # 1 step at width 10, 1 at 5 (target 2 already met there: 0), the rest at width 2
    assert len(widths) <= 10 + 5 + 2 * 39
