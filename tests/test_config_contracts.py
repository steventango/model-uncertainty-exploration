from typing import get_args, get_type_hints

import pytest
import tyro

import models
from config import Args, ENNConfig, ModelConfig
from models.base import Head, head_out_features
from models.enn import ENNModel, _make_batched_model
from slurm.experiments import EXPERIMENTS
from slurm.grid import _main_argv


def test_model_config_matches_registry():
    configured = {get_args(variant)[0].name for variant in get_args(ModelConfig)}
    registered = set(models.MODELS)
    assert configured == registered, (
        f"config.ModelConfig ({sorted(configured)}) and models.MODELS "
        f"({sorted(registered)}) are out of sync"
    )
    for name, spec in models.MODELS.items():
        assert callable(spec.make_batched_model), name
        assert callable(spec.make_batched_train_model), name


def test_unknown_model_raises_value_error():
    with pytest.raises(ValueError, match="Registered"):
        models.make_batched_model("skblr")


def test_head_type_annotations_stay_in_sync():
    expected = set(get_args(Head))
    for target in (
        ENNConfig,
        ENNModel.__init__,
        _make_batched_model,
        head_out_features,
    ):
        actual = set(get_args(get_type_hints(target)["head"]))
        assert actual == expected, (
            f"{target} annotates head as {sorted(actual)}, expected {sorted(expected)}"
        )


@pytest.mark.parametrize("head", get_args(Head))
def test_every_head_supported_by_head_out_features(head):
    width = head_out_features(head, obs_dim=4, predict_reward_terminated=False)
    assert width > 0


def test_slurm_experiments_parse_as_valid_args():
    for exp_name, exp in EXPERIMENTS.items():
        for task_id in range(exp.num_tasks):
            argv = _main_argv(exp, task_id)[1:]
            parsed = tyro.cli(Args, args=argv)
            assert parsed.model.name in models.MODELS, (
                f"{exp_name}[{task_id}] selects unregistered model {parsed.model.name!r}"
            )
