"""Planning-loop diagnostics, shared by the model-based PPO and MBPO agents.

* ``model_return/<learner>``: the learner's return INSIDE the learned model, under the
  task reward only (alpha 1, beta 0) and the real-env eval's protocol
  (``eval/mean_return``: same number of envs and steps), with the solver's own
  model-env prediction mode and reset source. Next to the real return it separates
  "the planner did not find a good policy in the model" (low in-model return) from
  "the model is wrong where the policy goes" (high in-model, low real return).
* ``probe/{model,real}_return/k<k>``: the frozen-model planning probe. Every
  ``probe_every`` real steps the learners keep planning on the current model and data
  for ``probe_rounds`` extra planning budgets (one budget = what one agent update
  spends: MBPO's SAC updates for a round, PPO's total_timesteps), and the eval
  learner is scored after each; k = 0 is the policy the agent actually has. If real
  return still rises with k, the planning loop was under-budgeted; if it is flat,
  more planning cannot help with this model and data.
"""

import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from evaluation import make_batched_evaluate_policy
from logger import log_time


class PlanningDiagnostics:
    def __init__(
        self,
        env,
        env_params,
        model_env,
        eval_config: dict,
        loggers,
        every: int,
        probe_every: int,
        probe_rounds: int,
    ):
        """``env``, ``model_env``: the real and model envs under the same wrappers
        (LogWrapper, ClipAction, VecEnv), so both returns are read the same way."""
        self.env_params = env_params
        self.loggers = loggers
        self.every = every
        self.probe_every = probe_every
        self.probe_rounds = probe_rounds
        self._real_eval = make_batched_evaluate_policy(eval_config, env)
        self._model_eval = make_batched_evaluate_policy(eval_config, model_env)
        self._last = -(10**12)
        self._last_probe = 0  # first probe after probe_every real steps

    def log(
        self,
        step: int,
        key: jax.Array,
        params,
        state: Any,
        policies: Callable[[Any], dict],
        replan: Callable[[Any, jax.Array], Any],
    ) -> None:
        """Logs whatever is due after the agent's update at real step ``step``.

        ``params``: the agent's ModelEnvParams, ``model`` with a leading seed axis.
        ``state``: the learners' planning state after the update.
        ``policies(state)``: {"explore": policy, "eval": policy}, seed-batched.
        ``replan(state, key) -> state``: one more planning budget on the same model
        and data. The probe calls it on ``state`` itself, so ``state`` must not
        alias what the agent keeps (PPO's replan updates its input in place)."""
        due = self.every > 0 and step - self._last >= self.every
        probe_due = self.probe_every > 0 and step - self._last_probe >= self.probe_every
        if not (due or probe_due):
            return
        t0 = time.perf_counter()
        k_round, key = jax.random.split(key)
        n = len(self.loggers)
        params = params.replace(alpha=jnp.ones(n), beta=jnp.zeros(n))

        def model_return(policy, key):
            return self._model_eval(policy, jax.random.split(key, n), params)

        if due:
            self._last = step
            for i, (name, policy) in enumerate(policies(state).items()):
                r = model_return(policy, jax.random.fold_in(k_round, i))
                for b, logger in enumerate(self.loggers):
                    logger.log_scalar(f"model_return/{name}", float(r[b]), step)
        if probe_due:
            self._last_probe = step
            for k in range(self.probe_rounds + 1):
                key, k_plan, k_model, k_real = jax.random.split(key, 4)
                if k:
                    state = replan(state, k_plan)
                policy = policies(state)["eval"]
                r_model = model_return(policy, k_model)
                r_real = self._real_eval(
                    policy, jax.random.split(k_real, n), self.env_params
                )
                for b, logger in enumerate(self.loggers):
                    logger.log_scalar(
                        f"probe/model_return/k{k}", float(r_model[b]), step
                    )
                    logger.log_scalar(f"probe/real_return/k{k}", float(r_real[b]), step)
        log_time(self.loggers, "time/planning_diag_s", t0, step)
