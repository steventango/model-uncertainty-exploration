"""Refitting a warm-started model must reuse the first fit's compiled program."""

import jax
import jax.numpy as jnp
import pytest

import models  # noqa: F401  (registers the models)
from config import ENNConfig, EpinetConfig, PEConfig, model_config_dict
from models import make_batched_model, make_batched_rngs, make_batched_train_model
from ppo import Transition

OBS, ACT, N = 3, 2, 200
CONFIGS = {
    "enn": ENNConfig(
        head="gaussian",
        beta_nll=0.0,
        logvar_bounds=True,
        hidden_dim=8,
        num_layers=1,
        minibatch_size=32,
        early_stop_patience=1,
        max_epochs=2,
        min_epoch_steps=2,
        epinet=EpinetConfig(learnable_hidden_dim=4, prior_hidden_dim=4, index_dim=2),
    ),
    "pe": PEConfig(
        num_nets=3,
        num_elites=2,
        hidden_dim=8,
        num_layers=1,
        weight_decays=(1e-5, 1e-5),
        batch_size=32,
        max_epochs=2,
    ),
}


def dataset(seeds, n=N):
    keys = jax.random.split(jax.random.key(1), 4)
    obs = jax.random.normal(keys[0], (seeds, n, OBS))
    action = jax.random.uniform(keys[1], (seeds, n, ACT), minval=-1.0)
    noise = 0.1 * jax.random.normal(keys[2], obs.shape)
    zeros = jnp.zeros((seeds, n))
    fields = dict.fromkeys(Transition._fields, zeros)
    fields.update(
        obs=obs,
        action=action,
        reward=zeros,
        info={"final_observation": 0.9 * obs + action.sum(-1, keepdims=True) + noise},
    )
    return Transition(**fields)


def build(name, config, seeds=2):
    cfg = model_config_dict(config, max_data=N, minibatch_size=32)
    keys = jax.random.split(jax.random.key(0), seeds)
    model, state = make_batched_model(
        name,
        cfg,
        OBS + ACT,
        OBS,
        2 * OBS,
        None,
        keys,
        predict_reward_terminated=False,
        head="gaussian",
    )
    extra = {"config": cfg} if name == "pe" else {}
    train = make_batched_train_model(
        name, cfg["UPDATE_STEPS"], cfg["MINIBATCH_SIZE"], **extra
    )
    return model, state, make_batched_rngs(keys), train


@pytest.mark.parametrize("name", CONFIGS)
def test_refit_does_not_recompile(name, caplog):
    model, state, rngs, train = build(name, CONFIGS[name])
    data = dataset(2)
    train(model, state, data, jnp.asarray(100), rngs)
    with jax.log_compiles(), caplog.at_level("WARNING"):
        for rows in (120, 200):
            train(model, state, data, jnp.asarray(rows), rngs)
    compiled = [r.getMessage() for r in caplog.records if "Compiling" in r.getMessage()]
    assert not compiled, compiled
