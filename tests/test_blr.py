import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from config import BLRConfig, model_config_dict
from models import make_batched_model, make_batched_rngs, make_batched_train_model
from ppo import Transition


def _synthetic_dataset(num_seeds: int, capacity: int, obs_dim: int, act_dim: int):
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    obs = jax.random.normal(k1, (num_seeds, capacity, obs_dim))
    action = jax.random.normal(k2, (num_seeds, capacity, act_dim))
    next_obs = obs + 0.1 * obs + 0.05 * jax.random.normal(k3, obs.shape)
    reward = jnp.zeros((num_seeds, capacity))
    terminated = jnp.zeros((num_seeds, capacity), dtype=bool)
    truncated = jnp.zeros((num_seeds, capacity), dtype=bool)
    zeros = jnp.zeros((num_seeds, capacity))
    return Transition(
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


@pytest.mark.parametrize("feature_type", ["rbf", "rff"])
def test_blr_fit_predict_and_variance(feature_type):
    num_seeds, capacity, pointer, obs_dim, act_dim = 2, 16, 10, 3, 1
    in_features = obs_dim + act_dim
    cfg = model_config_dict(
        BLRConfig(feature_type=feature_type, num_features=8, num_samples=4),
        max_data=capacity,
        minibatch_size=8,
    )
    keys = jax.random.split(jax.random.key(1), num_seeds)
    models, train_state = make_batched_model(
        "blr",
        cfg,
        in_features,
        obs_dim,
        obs_dim,
        None,
        keys,
        predict_reward_terminated=False,
    )
    train_fn = make_batched_train_model(
        "blr", cfg["UPDATE_STEPS"], cfg["MINIBATCH_SIZE"]
    )
    dataset = _synthetic_dataset(num_seeds, capacity, obs_dim, act_dim)
    rngs = make_batched_rngs(jax.random.split(jax.random.key(2), num_seeds))

    history = train_fn(models, train_state, dataset, jnp.asarray(pointer), rngs)
    assert jnp.isfinite(history["loss"]).all()

    graphdef, state = nnx.split(models)
    model0 = nnx.merge(graphdef, jax.tree.map(lambda x: x[0], state))
    x = jnp.zeros((in_features,))
    z = model0.sample_index(jax.random.key(3), 4)
    mean = model0.predict_mean(x)
    sample = model0.predict_sample(x, z[0])
    var = model0.variance(x, z)
    assert mean.shape == (obs_dim,) and jnp.isfinite(mean).all()
    assert sample.shape == (obs_dim,) and jnp.isfinite(sample).all()
    assert var.shape == (obs_dim,) and (var > 0).all() and jnp.isfinite(var).all()
