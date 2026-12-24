from models import blr, enn
from models.base import (
    Head,
    ModelSpec,
    UncertaintyKind,
    WorldModel,
    make_batched_rngs,
)

MODELS: dict[str, ModelSpec] = {
    "blr": blr.SPEC,
    "enn": enn.SPEC,
}


def _get_spec(model_type: str) -> ModelSpec:
    spec = MODELS.get(model_type)
    if spec is None:
        raise ValueError(
            f"Unknown model {model_type!r}. Registered models: {sorted(MODELS)}"
        )
    return spec


def make_batched_model(model_type: str, *args, **kwargs):
    return _get_spec(model_type).make_batched_model(*args, **kwargs)


def make_batched_train_model(model_type: str, *args, **kwargs):
    return _get_spec(model_type).make_batched_train_model(*args, **kwargs)


__all__ = [
    "MODELS",
    "Head",
    "ModelSpec",
    "UncertaintyKind",
    "WorldModel",
    "make_batched_model",
    "make_batched_rngs",
    "make_batched_train_model",
]
