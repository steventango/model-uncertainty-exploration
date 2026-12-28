import time

import jax
import numpy as np
from tensorboardX import SummaryWriter

from tb_events import scalar_records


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
        self._writer = SummaryWriter(log_dir=log_dir)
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

    def _log_time_series(self, series, start_step):
        """Log each ``(tag, values)`` of ``series`` at steps start_step, start_step + 1, ..."""
        series = [(tag, np.asarray(values, np.float32)) for tag, values in series]
        writer = self._writer.file_writer.event_writer._ev_writer
        records = scalar_records(series, start_step, time.time())
        with writer._lock:  # shared with tensorboardX's writer thread
            writer._py_recordio_writer._writer.write(records)

    def log_dataset(self, batch, start_step):
        batch = jax.device_get(batch)
        obs, actions = batch.obs, batch.action
        if self._discrete_obs:
            is_new = np.zeros(len(obs), dtype=bool)
            is_new[np.unique(obs, return_index=True)[1]] = True
            is_new &= ~np.isin(obs, list(self._visited))
            series = [
                ("dataset/state", obs),
                ("coverage/unique_states", len(self._visited) + np.cumsum(is_new)),
            ]
            self._visited.update(obs.tolist())
        else:
            series = [(f"dataset/obs_{i}", obs[:, i]) for i in range(obs.shape[1])]
        series += [(f"dataset/action_{i}", actions[:, i]) for i in range(actions.shape[1])]
        series += [
            ("dataset/reward", batch.reward),
            ("dataset/terminated", batch.terminated),
            ("dataset/truncated", batch.truncated),
        ]
        self._log_time_series(series, start_step)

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
