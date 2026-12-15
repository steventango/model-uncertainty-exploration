"""Planning-loop diagnostics, shared by the model-based PPO and MBPO agents.

* ``model_return/<learner>``: the learner's return INSIDE the learned model, under the
  task reward only (alpha 1, beta 0) and the same protocol as the real-env eval
  (``eval/mean_return``): same episode count and length, the solver's own model-env
  prediction mode and reset source. Compared with the real return it separates "the
  planner did not find a good policy in the model" (low in-model return) from "the
  model is wrong where the policy goes" (high in-model, low real return).
* ``probe/{model,real}_return/k<k>``: the frozen-model planning probe. Every
  ``probe_every`` real steps the eval learner keeps planning on a copy of the
  current model and data for ``probe_rounds`` extra planning budgets (one budget =
  what one agent update spends: MBPO's SAC updates for a round, PPO's
  total_timesteps); k = 0 is the policy the agent actually has. If real return still
  rises with k, the planning loop was under-budgeted; if it is flat, more planning
  cannot help with this model and data.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from evaluation import evaluate_policy
from ppo import make_rollout


class PlanningDiagnostics:
    def __init__(
        self,
        wrapped_model_env,
        eval_config: dict,
        real_eval: Callable[[Any, jax.Array], jax.Array],
        loggers,
        every: int,
        probe_every: int,
        probe_rounds: int,
    ):
        """``wrapped_model_env``: the ModelEnvironment under the real env's wrappers
        (LogWrapper, ClipAction, VecEnv), so returns are read like the real eval's.
        ``real_eval(policy, keys) -> (B,)``: the run's real-env evaluation."""
        self.env = wrapped_model_env
        self.eval_config = eval_config
        self.real_eval = real_eval
        self.loggers = loggers
        self.every = every
        self.probe_every = probe_every
        self.probe_rounds = probe_rounds
        self._last = -(10**12)
        self._last_probe = 0  # first probe after probe_every real steps
        self._fns = {}

    def due(self, step: int) -> bool:
        return self.every > 0 and step - self._last >= self.every

    def _model_eval_fn(self, params):
        key = jax.tree.structure(params)
        if key not in self._fns:
            cfg, env = self.eval_config, self.env

            def one(policy, rng, p):
                rollout = make_rollout(cfg, env, p, training=False)
                return evaluate_policy(cfg, env, p, rollout, policy, rng)

            self._fns[key] = nnx.jit(
                nnx.vmap(one, in_axes=(0, 0, params.seed_vmap_axes()))
            )
        return self._fns[key]

    def model_return(self, policy, params, key) -> jax.Array:
        """(B,) mean in-model return of a seed-batched policy; ``params`` is the
        agent's seed-batched ModelEnvParams (``model`` with a leading seed axis)."""
        params = params.replace(alpha=1.0, beta=0.0)
        n = jax.tree.leaves(params.model)[0].shape[0]
        return self._model_eval_fn(params)(policy, jax.random.split(key, n), params)

    def log_round(self, step: int, policies: dict, params, key) -> None:
        """``policies``: {learner name: seed-batched policy}."""
        self._last = step
        for i, (name, policy) in enumerate(policies.items()):
            r = self.model_return(policy, params, jax.random.fold_in(key, i))
            for b, logger in enumerate(self.loggers):
                logger.log_scalar(f"model_return/{name}", float(r[b]), step)

    def probe_due(self, step: int) -> bool:
        return self.probe_every > 0 and step - self._last_probe >= self.probe_every

    def probe(self, step: int, state, replan, policy_of, params, key) -> None:
        """``state``: the eval learner's planning state (left untouched);
        ``replan(state, key) -> state`` spends one more planning budget on the frozen
        model; ``policy_of(state)`` gives the seed-batched policy."""
        self._last_probe = step
        n = jax.tree.leaves(params.model)[0].shape[0]
        for k in range(self.probe_rounds + 1):
            key, k_plan, k_model, k_real = jax.random.split(key, 4)
            if k:
                state = replan(state, k_plan)
            policy = policy_of(state)
            r_model = self.model_return(policy, params, k_model)
            r_real = self.real_eval(policy, jax.random.split(k_real, n))
            for b, logger in enumerate(self.loggers):
                logger.log_scalar(f"probe/model_return/k{k}", float(r_model[b]), step)
                logger.log_scalar(f"probe/real_return/k{k}", float(r_real[b]), step)


def copy_state(tree):
    """A copy whose arrays are fresh buffers, so a probe's in-place nnx updates
    never reach the agent's own state."""
    graphdef, state = nnx.split(tree)
    return nnx.merge(graphdef, jax.tree.map(jnp.copy, state))
