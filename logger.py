import os
import time

import numpy as np
from tensorboardX import SummaryWriter


def _subsample_indices(size: int, max_points: int) -> np.ndarray:
    if size <= max_points:
        return np.arange(size)
    return np.linspace(0, size - 1, max_points, dtype=int)


def _coerce_hparam(value):
    if value is None:
        return "null"
    if isinstance(value, (bool, str, int, float)):
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return str(value)


class ExperimentLogger:
    def __init__(self, log_dir: str, discrete_obs: bool = False):
        self._log_dir = log_dir
        self._writer = SummaryWriter(log_dir=log_dir)
        # Per-transition dataset/* scalars (obs/action dims x every env step) go
        # to their own event file in <log_dir>/dataset: they are ~99% of the
        # bytes, and tfevents has no tag index, so reading eval/* from a shared
        # file means decoding all of them.
        self._dataset_writer: SummaryWriter | None = None
        self._hparams: dict[str, bool | str | float | int] = {}
        self._summary_metrics: dict[str, float] = {}
        self._discrete_obs = discrete_obs
        self._visited: set[int] = set()
        print(f"TensorBoard logging to {log_dir}")

    def log_hparams(self, **sections):
        for section_name, config in sections.items():
            for key, value in config.items():
                self._hparams[f"{section_name}/{key}"] = _coerce_hparam(value)

    def _track_summary_metric(self, key, value):
        self._summary_metrics[f"hparam/{key}"] = float(value)

    def _log_time_series(self, tag, series, step, writer=None):
        writer = writer or self._writer
        for t, value in enumerate(np.asarray(series)):
            writer.add_scalar(tag, float(value), step + t)

    def _log_dataset_series(self, tag, series, step):
        if self._dataset_writer is None:
            self._dataset_writer = SummaryWriter(
                log_dir=os.path.join(self._log_dir, "dataset")
            )
        self._log_time_series(tag, series, step, self._dataset_writer)

    def log_dataset(self, batch, start_step):
        obs = np.asarray(batch.obs)
        actions = np.asarray(batch.action)
        rewards = np.asarray(batch.reward)

        if self._discrete_obs:
            self._log_dataset_series("dataset/state", obs, start_step)
            is_new = np.zeros(len(obs), dtype=bool)
            is_new[np.unique(obs, return_index=True)[1]] = True
            is_new &= ~np.isin(obs, list(self._visited))
            self._log_time_series(
                "coverage/unique_states",
                len(self._visited) + np.cumsum(is_new),
                start_step,
            )
            self._visited.update(obs.tolist())
        else:
            for i in range(obs.shape[1]):
                self._log_dataset_series(f"dataset/obs_{i}", obs[:, i], start_step)
        for i in range(actions.shape[1]):
            self._log_dataset_series(f"dataset/action_{i}", actions[:, i], start_step)
        self._log_dataset_series("dataset/reward", rewards, start_step)
        self._log_dataset_series("dataset/terminated", batch.terminated, start_step)
        self._log_dataset_series("dataset/truncated", batch.truncated, start_step)

    def log_loss_history(self, history, iteration, max_points: int = 10):
        num_epochs = next(iter(history.values())).shape[0]
        epoch_indices = _subsample_indices(num_epochs, max_points)
        base_step = iteration * num_epochs
        for epoch in epoch_indices:
            step = base_step + int(epoch)
            for loss_name, loss_history in history.items():
                self._writer.add_scalar(
                    f"model/{loss_name}", float(loss_history[epoch]), step
                )

    def log_ppo_returns(
        self,
        metrics,
        tag,
        outer: int,
        num_envs: int,
        num_steps: int,
        ppo_timesteps: int,
        max_points: int = 10,
    ):
        """Log mean episodic return per PPO update, averaged over completed envs."""
        done = np.asarray(metrics["returned_episode"])
        returns = np.asarray(metrics["returned_episode_returns"], dtype=np.float64)
        update_steps = []
        mean_returns = []
        env_steps_per_update = num_steps * num_envs
        for update_idx in range(done.shape[0]):
            mask = done[update_idx]
            if not mask.any():
                continue
            update_steps.append(
                outer * ppo_timesteps + update_idx * env_steps_per_update
            )
            mean_returns.append(returns[update_idx][mask].mean())
        if not mean_returns:
            return
        update_steps = np.asarray(update_steps)
        mean_returns = np.asarray(mean_returns)
        if mean_returns.size > max_points:
            idx = _subsample_indices(mean_returns.size, max_points)
            update_steps = update_steps[idx]
            mean_returns = mean_returns[idx]
        for step, value in zip(update_steps, mean_returns, strict=True):
            self._writer.add_scalar(tag, float(value), int(step))

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log an arbitrary scalar with a given tag and dataset-size step."""
        self._writer.add_scalar(tag, float(value), int(step))

    def log_eval_return(self, dataset_size, mean_return):
        self._writer.add_scalar(
            "eval/mean_return", float(mean_return), int(dataset_size)
        )
        self._track_summary_metric("eval/mean_return", mean_return)

    def log_validation_metrics(
        self,
        dyn_mae,
        rew_mae,
        term_bce,
        term_f1,
        mean_uncertainty,
        dyn_nll,
        dataset_size,
    ):
        self._writer.add_scalar(
            "validation/dynamics_mae", float(dyn_mae), int(dataset_size)
        )
        self._writer.add_scalar(
            "validation/reward_mae", float(rew_mae), int(dataset_size)
        )
        self._writer.add_scalar(
            "validation/termination_bce", float(term_bce), int(dataset_size)
        )
        self._writer.add_scalar(
            "validation/termination_f1", float(term_f1), int(dataset_size)
        )
        self._writer.add_scalar(
            "validation/mean_uncertainty", float(mean_uncertainty), int(dataset_size)
        )
        self._writer.add_scalar(
            "validation/dynamics_nll", float(dyn_nll), int(dataset_size)
        )
        self._track_summary_metric("validation/dynamics_mae", dyn_mae)
        self._track_summary_metric("validation/reward_mae", rew_mae)
        self._track_summary_metric("validation/termination_bce", term_bce)
        self._track_summary_metric("validation/termination_f1", term_f1)
        self._track_summary_metric("validation/mean_uncertainty", mean_uncertainty)

    def close(self):
        if self._hparams:
            metrics = self._summary_metrics or {"hparam/complete": 1.0}
            self._writer.add_hparams(self._hparams, metrics)
        self._writer.close()
        if self._dataset_writer is not None:
            self._dataset_writer.close()


def log_validation(
    loggers,
    batched_val_metrics,
    models,
    val_obs,
    val_act,
    val_true_delta_obs,
    val_true_reward,
    val_true_terminated,
    dataset_ptr,
    val_keys,
):
    dyn_mae, rew_mae, term_bce, term_f1, mean_uncertainty, dyn_nll = (
        batched_val_metrics(
            models,
            val_obs,
            val_act,
            val_true_delta_obs,
            val_true_reward,
            val_true_terminated,
            val_keys,
        )
    )
    for b, logger in enumerate(loggers):
        logger.log_validation_metrics(
            dyn_mae[b],
            rew_mae[b],
            term_bce[b],
            term_f1[b],
            mean_uncertainty[b],
            dyn_nll[b],
            dataset_ptr,
        )


def log_eval(
    loggers, batched_eval, eval_policy_state, env_params, eval_keys, dataset_ptr
):
    mean_returns = batched_eval(eval_policy_state, eval_keys, env_params)
    first = None
    if isinstance(mean_returns, tuple):  # (completed-episode mean, first-episode mean)
        mean_returns, first = mean_returns
    for b, logger in enumerate(loggers):
        logger.log_eval_return(dataset_ptr, mean_returns[b])
        if first is not None:
            logger.log_scalar("eval/episode_return", float(first[b]), int(dataset_ptr))


def log_time(loggers, tag, t0, step):
    seconds = time.perf_counter() - t0
    for logger in loggers:
        logger.log_scalar(tag, seconds, step)
