from collections.abc import Callable
from itertools import pairwise

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.nnx.nn.initializers import orthogonal
from flax.nnx.nn.linear import default_kernel_init


def effective_fan_in_init(n, fan_in):
    """First-layer init for a model input whose first ``n`` entries have ``fan_in``
    active (non-zero) entries per example.

    A one-hot block activates 1 entry, a dense block activates all of its entries, so
    ``fan_in`` is the sum over blocks. ``variance_scaling`` divides by the true
    fan-in ``n``, so ``scale = n / fan_in`` gives weight variance ``1 / fan_in``.
    When every entry is active (``fan_in == n``) this is the default lecun init.
    Rows past ``n`` (e.g. epinet's base features and index) keep the default init.
    """
    rows_init = jax.nn.initializers.variance_scaling(
        n / fan_in, "fan_in", "truncated_normal"
    )

    def init(key, shape, dtype=jnp.float32):
        k1, k2 = jax.random.split(key)
        w = default_kernel_init(k2, shape, dtype)
        return w.at[:n].set(rows_init(k1, (n, shape[1]), dtype))

    return init


class Block(nnx.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str,
        use_layer_norm: bool,
        kernel_init,
        *,
        rngs: nnx.Rngs,
    ):
        self.linear = nnx.Linear(
            in_features, out_features, kernel_init=kernel_init, rngs=rngs
        )
        self.norm = nnx.LayerNorm(out_features, rngs=rngs) if use_layer_norm else None
        self.activation = getattr(nnx, activation)

    def __call__(self, x):
        x = self.linear(x)
        if self.norm is not None:
            x = self.norm(x)
        return self.activation(x)


class MLP(nnx.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        rngs: nnx.Rngs,
        num_layers: int = 1,
        activation: str = "tanh",
        use_layer_norm: bool = False,
        kernel_init=default_kernel_init,
        out_kernel_init=default_kernel_init,
        first_kernel_init=None,
    ):
        sizes = [in_features] + [hidden_features] * num_layers
        inits = [first_kernel_init or kernel_init] + [kernel_init] * (num_layers - 1)
        self.blocks = nnx.List(
            [
                Block(i, o, activation, use_layer_norm, init, rngs=rngs)
                for (i, o), init in zip(pairwise(sizes), inits, strict=False)
            ]
        )
        self.out = nnx.Linear(
            sizes[-1], out_features, kernel_init=out_kernel_init, rngs=rngs
        )

    def __call__(self, x, rngs: nnx.Rngs | None = None):
        for block in self.blocks:
            x = block(x)
        return self.out(x), x


class Actor(nnx.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        activation: str = "tanh",
        discrete: bool = False,
        use_layer_norm: bool = False,
        num_layers: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        self.discrete = discrete
        self.mlp = MLP(
            state_dim,
            hidden_dim,
            action_dim,
            rngs=rngs,
            num_layers=num_layers,
            activation=activation,
            use_layer_norm=use_layer_norm,
            kernel_init=orthogonal(np.sqrt(2)),
            out_kernel_init=orthogonal(0.01),
        )
        if not discrete:
            self.log_std = nnx.Param(jnp.zeros(action_dim))

    def __call__(self, x: jax.Array):
        actor_mean, _ = self.mlp(x)
        if self.discrete:
            return distrax.Categorical(logits=actor_mean)
        return distrax.MultivariateNormalDiag(
            actor_mean, jnp.exp(self.log_std.get_value())
        )


class Critic(nnx.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        activation: str = "tanh",
        use_layer_norm: bool = False,
        num_layers: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        self.mlp = MLP(
            state_dim,
            hidden_dim,
            1,
            rngs=rngs,
            num_layers=num_layers,
            activation=activation,
            use_layer_norm=use_layer_norm,
            kernel_init=orthogonal(np.sqrt(2)),
            out_kernel_init=orthogonal(1.0),
        )

    def __call__(self, x: jax.Array):
        critic, _ = self.mlp(x)
        return jnp.squeeze(critic, axis=-1)


class ActorCritic(nnx.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        activation: str = "tanh",
        discrete: bool = False,
        use_layer_norm: bool = False,
        preprocess_obs_fn: Callable[[jax.Array], jax.Array] | None = None,
        num_layers: int = 2,
        *,
        rngs: nnx.Rngs,
    ):
        self.preprocess_obs_fn = preprocess_obs_fn
        self.actor = Actor(
            state_dim,
            action_dim,
            hidden_dim,
            activation,
            discrete,
            use_layer_norm,
            num_layers,
            rngs=rngs,
        )
        self.critic = Critic(
            state_dim, hidden_dim, activation, use_layer_norm, num_layers, rngs=rngs
        )

    def __call__(self, x):
        if self.preprocess_obs_fn is not None:
            x = self.preprocess_obs_fn(x)
        pi = self.actor(x)
        critic = self.critic(x)
        return pi, critic


class ProjectedMLP(nnx.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        rngs: nnx.Rngs,
        first_kernel_init=None,
        num_layers: int = 1,
        activation: str = "tanh",
    ):
        self.mlp = MLP(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            rngs=rngs,
            out_kernel_init=nnx.initializers.zeros,
            first_kernel_init=first_kernel_init,
            use_layer_norm=False,
            num_layers=num_layers,
            activation=activation,
        )

    def __call__(self, x, z, rngs: nnx.Rngs | None = None):
        xz = jnp.concatenate([x, z], axis=-1)
        y, _ = self.mlp(xz, rngs=rngs)
        y1 = y.reshape(-1, z.shape[-1])
        return (y1 * z).sum(axis=-1)


class MLPEnsemble(nnx.Module):
    def __init__(
        self,
        num_models: int,
        in_features: int,
        hidden_features: int,
        out_features: int,
        rngs: nnx.Rngs,
        first_kernel_init=None,
        num_layers: int = 1,
        activation: str = "tanh",
    ):
        keys = jax.random.split(rngs.params(), num_models)

        @nnx.vmap
        def create_model(key):
            return MLP(
                in_features,
                hidden_features,
                out_features,
                use_layer_norm=False,
                first_kernel_init=first_kernel_init,
                num_layers=num_layers,
                activation=activation,
                rngs=nnx.Rngs(params=key),
            )

        self.models = create_model(keys)

    def __call__(self, x, z, rngs: nnx.Rngs | None = None):
        graphdef, states = nnx.split(self.models)

        def forward(state, inputs):
            model = nnx.merge(graphdef, state)
            y, _ = model(inputs, rngs=rngs)
            return y

        y = jax.vmap(forward, in_axes=(0, None))(states, x)
        return jnp.einsum("no,n->o", y, z)


class RFNEnsemble(nnx.Module):
    """Randomized Fourier Network prior (DEVOTE, arXiv 2609.35525):
    g_n(x) = tanh(sqrt(2/m) * W_n^T cos(Omega_n x + b_n)), with Omega ~ N(0, l^-2),
    b ~ U[0, 2 pi]. The paper's scalar RFN sums the features (W = 1); for a
    vector output the m features are shared and read out with W ~ N(0, 1), so
    each output is an independent RBF-kernel GP draw as m grows. Bounded, so it
    cannot extrapolate linearly off-data like an MLP prior.
    """

    def __init__(
        self,
        num_models: int,
        in_features: int,
        out_features: int,
        rngs: nnx.Rngs,
        num_features: int = 1024,
        lengthscale: float = 1.0,
    ):
        k1, k2, k3 = jax.random.split(rngs.params(), 3)
        self.freq = nnx.Param(
            jax.random.normal(k1, (num_models, in_features, num_features))
            / lengthscale
        )
        self.phase = nnx.Param(
            jax.random.uniform(k2, (num_models, num_features), maxval=2 * jnp.pi)
        )
        self.weight = nnx.Param(
            jax.random.normal(k3, (num_models, num_features, out_features))
        )
        self.num_features = num_features

    def __call__(self, x, z, rngs: nnx.Rngs | None = None):
        features = jnp.cos(jnp.einsum("i,nim->nm", x, self.freq[...]) + self.phase[...])
        y = jnp.sqrt(2.0 / self.num_features) * jnp.einsum(
            "nm,nmo->no", features, self.weight[...]
        )
        return jnp.einsum("no,n->o", jnp.tanh(y), z)


class EpiNet(nnx.Module):
    def __init__(
        self,
        in_features: int,
        learnable_hidden_features: int,
        prior_hidden_features: int,
        base_features: int,
        out_features: int,
        index_dim: int,
        *,
        prior_scale: float = 1.0,
        first_kernel_init=None,
        num_layers: int = 1,
        activation: str = "tanh",
        prior: str = "mlp",
        rfn_lengthscale: float = 1.0,
        rfn_features: int = 1024,
        rngs: nnx.Rngs,
    ):
        self.learnable = ProjectedMLP(
            in_features=in_features + base_features + index_dim,
            hidden_features=learnable_hidden_features,
            out_features=out_features * index_dim,
            rngs=rngs,
            first_kernel_init=first_kernel_init,
            num_layers=num_layers,
            activation=activation,
        )
        if prior == "rfn":
            self.prior = RFNEnsemble(
                num_models=index_dim,
                in_features=in_features,
                out_features=out_features,
                rngs=rngs,
                num_features=rfn_features,
                lengthscale=rfn_lengthscale,
            )
        else:
            self.prior = MLPEnsemble(
                num_models=index_dim,
                in_features=in_features,
                hidden_features=prior_hidden_features,
                out_features=out_features,
                rngs=rngs,
                first_kernel_init=first_kernel_init,
                num_layers=num_layers,
                activation=activation,
            )
        self.prior_scale = prior_scale

    def __call__(self, phi, x, z, rngs: nnx.Rngs | None = None):
        return self.learnable(
            phi, z, rngs=rngs
        ) + self.prior_scale * jax.lax.stop_gradient(self.prior(x, z, rngs=rngs))


class ENN(nnx.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        learnable_hidden_features: int,
        prior_hidden_features: int,
        out_features: int,
        index_dim: int,
        *,
        use_layer_norm: bool = False,
        num_layers: int = 1,
        activation: str = "tanh",
        prior_scale: float = 1.0,
        first_kernel_init=None,
        epinet_num_layers: int = 1,
        epinet_activation: str = "tanh",
        epinet_prior: str = "mlp",
        epinet_rfn_lengthscale: float = 1.0,
        epinet_rfn_features: int = 1024,
        epinet_input: str = "raw",
        rngs: nnx.Rngs,
    ):
        self.epinet_input = epinet_input
        feats_only = epinet_input == "features"
        self.base = MLP(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            use_layer_norm=use_layer_norm,
            num_layers=num_layers,
            activation=activation,
            first_kernel_init=first_kernel_init,
            rngs=rngs,
        )
        self.epinet = EpiNet(
            in_features=hidden_features if feats_only else in_features,
            learnable_hidden_features=learnable_hidden_features,
            prior_hidden_features=prior_hidden_features,
            base_features=0 if feats_only else hidden_features,
            out_features=out_features,
            index_dim=index_dim,
            prior_scale=prior_scale,
            first_kernel_init=None if feats_only else first_kernel_init,
            num_layers=epinet_num_layers,
            activation=epinet_activation,
            prior=epinet_prior,
            rfn_lengthscale=epinet_rfn_lengthscale,
            rfn_features=epinet_rfn_features,
            rngs=rngs,
        )
        self.index_dim = index_dim

    def __call__(self, x, z, rngs: nnx.Rngs | None = None):
        y, features = self.base(x, rngs=rngs)
        if self.epinet_input == "features":
            f = jax.lax.stop_gradient(features)
            return y, y + self.epinet(f, f, z, rngs=rngs)
        phi = jnp.concatenate([x, features], axis=-1)
        return y, y + self.epinet(jax.lax.stop_gradient(phi), x, z, rngs=rngs)
