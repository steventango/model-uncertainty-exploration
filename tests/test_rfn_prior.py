import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from networks import RFNEnsemble

IN, OUT, INDEX = 3, 256, 8


def _draws(lengthscale, x):
    """Prior values at each row of x for every (index, output): shape (len(x), INDEX * OUT)."""
    prior = RFNEnsemble(INDEX, IN, OUT, nnx.Rngs(0), lengthscale=lengthscale)
    per_index = jax.vmap(jax.vmap(prior, in_axes=(0, None)), in_axes=(None, 0))(
        x, jnp.eye(INDEX)
    )
    return np.asarray(per_index.transpose(1, 0, 2).reshape(len(x), -1))


def test_rfn_prior_differs_across_indices():
    y = _draws(1.0, jnp.zeros((1, IN)))[0].reshape(INDEX, OUT)
    corr = np.corrcoef(y)[np.triu_indices(INDEX, k=1)]
    assert np.all(np.abs(corr) < 0.3)
    # tanh of a unit-variance GP draw has std ~0.63
    assert 0.5 < y.std() < 0.75


@pytest.mark.parametrize("lengthscale", [1.0, 2.5])
def test_rfn_prior_correlation_decays_on_the_lengthscale(lengthscale):
    direction = jnp.array([1.0, 2.0, -2.0]) / 3.0
    multiples = jnp.array([0.1, 1.0, 3.0])
    x = jnp.concatenate(
        [jnp.zeros((1, IN)), lengthscale * multiples[:, None] * direction]
    )
    y = _draws(lengthscale, x)
    near, at_l, far = (np.corrcoef(y[0], y[i])[0, 1] for i in (1, 2, 3))
    # RBF kernel exp(-d^2 / 2 l^2): 0.995 at 0.1 l, 0.61 at l, 0.01 at 3 l
    assert near > 0.95
    assert 0.45 < at_l < 0.7
    assert abs(far) < 0.1
