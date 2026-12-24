import jax
import jax.numpy as jnp


class Coverage:
    """Percentage of an env's valid state bins visited so far, per seed.

    The env provides `coverage_mask` (which bins count) and `coverage_bin(obs)`.
    """

    def __init__(self, env, num_seeds: int):
        self.mask = jnp.asarray(env.coverage_mask)
        self.visited = jnp.zeros((num_seeds, *self.mask.shape), dtype=bool)

        def visit(visited, obs):
            return visited.at[tuple(jax.vmap(env.coverage_bin)(obs).T)].set(True)

        self._visit = jax.jit(jax.vmap(visit))

    def add(self, obs: jax.Array) -> None:
        self.visited = self._visit(self.visited, obs)

    def percent(self) -> jax.Array:
        return 100 * (self.visited & self.mask).sum((1, 2)) / self.mask.sum()
