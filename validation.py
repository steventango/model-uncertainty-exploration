import jax
import jax.numpy as jnp
import optax
from flax import nnx

import ground_truth
import plotting
from env_config import get_env_config, sample_validation_batch


def generate_brax_validation_data(
    env, env_params, num_val=1000, rollout_steps=500, num_rollouts=100
):
    """Generate validation data for brax envs from random-action rollouts.

    Runs num_rollouts rollouts of rollout_steps steps (auto-resetting at episode
    ends) and samples num_val / num_rollouts distinct transitions from each.

    Returns the same 5-tuple as generate_validation_data().
    """
    assert num_val % num_rollouts == 0, "num_val must be a multiple of num_rollouts"
    samples_per_rollout = num_val // num_rollouts
    assert samples_per_rollout <= rollout_steps, (
        "cannot sample more transitions per rollout than rollout_steps"
    )
    init_keys = jax.random.split(jax.random.PRNGKey(37), (num_rollouts, 3))

    def scannable_transition(carry, _):
        obs, state, rng = carry
        act_key, step_key, next_key = jax.random.split(rng, 3)
        action = env.action_space(env_params).sample(act_key)
        next_obs, next_state, reward, terminated, _trunc, info = env.step(
            step_key, state, action, env_params
        )
        # next_obs is post-reset at episode ends, so use the true final observation.
        delta_obs = info["final_observation"] - obs
        return (next_obs, next_state, next_key), (
            obs,
            action,
            delta_obs,
            reward,
            terminated.astype(jnp.float32),
        )

    def sample_from_random_rollout(keys):
        first_key, reset_key, select_key = keys
        first_obs, first_state = env.reset(reset_key, env_params)
        _, transitions = jax.lax.scan(
            scannable_transition,
            (first_obs, first_state, first_key),
            length=rollout_steps,
        )
        chosen = jax.random.choice(
            select_key, rollout_steps, (samples_per_rollout,), replace=False
        )
        return jax.tree.map(lambda x: x[chosen], transitions)

    # Each leaf is (num_rollouts, samples_per_rollout, ...); merge the first two axes.
    samples = jax.vmap(sample_from_random_rollout)(init_keys)
    return jax.tree.map(lambda x: x.reshape(num_val, *x.shape[2:]), samples)


def generate_validation_data(env, env_params, env_name, num_val=1000):
    val_rng = jax.random.PRNGKey(42)
    val_rng, val_obs, val_s1, val_s2, val_act = sample_validation_batch(
        val_rng, env, env_params, env_name, num_val
    )

    val_true_delta_obs = ground_truth.true_delta_obs(
        env, env_params, env_name, val_s1, val_s2, val_act[:, 0]
    )
    val_true_reward = ground_truth.true_reward(
        env, env_params, env_name, val_s1, val_s2, val_act[:, 0]
    )
    val_true_terminated = ground_truth.true_terminated(
        env, env_params, env_name, val_s1, val_s2, val_act[:, 0]
    )

    return val_obs, val_act, val_true_delta_obs, val_true_reward, val_true_terminated


def _model_inputs(model, obs, action):
    return model.normalize_input(model.build_input(obs, action))


_NUM_UNC_SAMPLES = 10


def validation_metrics(
    model,
    val_obs,
    val_act,
    val_true_delta_obs,
    val_true_reward,
    val_true_terminated,
    key,
):
    """Pure-JAX validation metrics (mean model + uncertainty). Vmappable over a batch of models."""
    val_x_norm = _model_inputs(model, val_obs, val_act)
    mean_y_val = jax.vmap(model.predict_mean)(val_x_norm)
    pred_delta_obs_val = model.denormalize_delta_obs(mean_y_val[..., : model.obs_dim])

    dyn_mae = jnp.mean(jnp.abs(val_true_delta_obs - pred_delta_obs_val))
    # Calibration of the predictive distribution (0 for point-estimate models).
    dyn_nll = jax.vmap(model.nll)(
        val_x_norm, val_obs, val_obs + val_true_delta_obs
    ).mean()

    if model.predict_reward_terminated:
        pred_reward_val = model.denormalize_reward(mean_y_val[..., -2])
        pred_terminated_val = jax.nn.sigmoid(mean_y_val[..., -1])
        rew_mae = jnp.mean(jnp.abs(val_true_reward - pred_reward_val))
        term_bce = jnp.mean(
            optax.sigmoid_binary_cross_entropy(mean_y_val[..., -1], val_true_terminated)
        )
        pred_pos = pred_terminated_val > 0.5
        true_pos = val_true_terminated.astype(bool)
        tp = jnp.sum(pred_pos & true_pos)
        fp = jnp.sum(pred_pos & ~true_pos)
        fn = jnp.sum(~pred_pos & true_pos)
        precision = tp / jnp.maximum(tp + fp, 1)
        recall = tp / jnp.maximum(tp + fn, 1)
        term_f1 = 2 * precision * recall / jnp.maximum(precision + recall, 1e-8)
    else:
        rew_mae = jnp.zeros(())
        term_bce = jnp.zeros(())
        term_f1 = jnp.zeros(())

    idx = model.sample_index(key, _NUM_UNC_SAMPLES)
    mean_uncertainty = model.batch_uncertainty(
        val_x_norm, idx, reduce_output=True
    ).mean()

    return dyn_mae, rew_mae, term_bce, term_f1, mean_uncertainty, dyn_nll


def make_batched_validation_metrics():
    """Vmap validation_metrics over a leading seed axis on the model."""
    return nnx.jit(
        nnx.vmap(
            validation_metrics,
            in_axes=(0, None, None, None, None, None, 0),
            out_axes=0,
        )
    )


def evaluate_validation(
    model,
    env,
    env_params,
    env_name,
    val_obs,
    val_act,
    val_true_delta_obs,
    val_true_reward,
    val_true_terminated,
    dataset,
    pointer,
    rng,
    j,
    run_dir,
    *,
    plot=False,
):
    if plot:
        batch = jax.tree_util.tree_map(lambda x: x[:pointer], dataset)
        env_config = get_env_config(env_name)

        # Training data predictions (mean model, i.e. zero epistemic index)
        x_data = _model_inputs(model, batch.obs, batch.action)
        mean_y = jax.vmap(model.predict_mean)(x_data)
        pred_delta_obs = model.denormalize_delta_obs(mean_y[..., : model.obs_dim])
        pred_reward = (
            model.denormalize_reward(mean_y[..., -2])
            if model.predict_reward_terminated
            else None
        )
        pred_terminated = (
            jax.nn.sigmoid(mean_y[..., -1]) if model.predict_reward_terminated else None
        )

        true_delta_obs = batch.info["final_observation"] - batch.obs
        true_reward = batch.reward
        true_terminated = batch.terminated.astype(jnp.float32)

        # Uniformly sampled state-space validation points
        num_rand = 1000
        rng, rand_obs, rand_s1, rand_s2, rand_act = sample_validation_batch(
            rng, env, env_params, env_name, num_rand
        )
        x_rand = _model_inputs(model, rand_obs, rand_act)

        mean_y_rand = jax.vmap(model.predict_mean)(x_rand)
        pred_delta_obs_rand = model.denormalize_delta_obs(
            mean_y_rand[..., : model.obs_dim]
        )
        pred_reward_rand = (
            model.denormalize_reward(mean_y_rand[..., -2])
            if model.predict_reward_terminated
            else None
        )
        pred_terminated_rand = (
            jax.nn.sigmoid(mean_y_rand[..., -1])
            if model.predict_reward_terminated
            else None
        )

        true_delta_obs_rand = ground_truth.true_delta_obs(
            env, env_params, env_name, rand_s1, rand_s2, rand_act[:, 0]
        )
        true_reward_rand = ground_truth.true_reward(
            env, env_params, env_name, rand_s1, rand_s2, rand_act[:, 0]
        )
        true_terminated_rand = ground_truth.true_terminated(
            env, env_params, env_name, rand_s1, rand_s2, rand_act[:, 0]
        )

        # Epistemic uncertainty per output dimension
        rng, key_data, key_rand = jax.random.split(rng, 3)
        idx_data = model.sample_index(key_data, 10)
        unc_data = model.batch_uncertainty(x_data, idx_data, reduce_output=False)
        idx_rand = model.sample_index(key_rand, 10)
        unc_rand = model.batch_uncertainty(x_rand, idx_rand, reduce_output=False)
        unc_delta_obs = unc_data[..., : model.obs_dim]
        unc_delta_obs_rand = unc_rand[..., : model.obs_dim]
        unc_reward = unc_data[..., -2] if model.predict_reward_terminated else None
        unc_reward_rand = unc_rand[..., -2] if model.predict_reward_terminated else None
        unc_terminated = unc_data[..., -1] if model.predict_reward_terminated else None
        unc_terminated_rand = (
            unc_rand[..., -1] if model.predict_reward_terminated else None
        )

        plotting.plot_true_vs_predicted(
            true_delta_obs,
            pred_delta_obs,
            true_delta_obs_rand,
            pred_delta_obs_rand,
            true_reward,
            pred_reward,
            true_reward_rand,
            pred_reward_rand,
            true_terminated,
            pred_terminated,
            true_terminated_rand,
            pred_terminated_rand,
            unc_delta_obs,
            unc_delta_obs_rand,
            unc_reward,
            unc_reward_rand,
            unc_terminated,
            unc_terminated_rand,
            env_config.delta_obs_labels,
            j,
            run_dir,
            predict_reward_terminated=model.predict_reward_terminated,
        )

    # Evaluate MAE on validation set (mean model)
    rng, val_key = jax.random.split(rng)
    dyn_mae, rew_mae, term_bce, term_f1, mean_uncertainty, _ = validation_metrics(
        model,
        val_obs,
        val_act,
        val_true_delta_obs,
        val_true_reward,
        val_true_terminated,
        val_key,
    )
    print(
        f"Iteration {j}: Dynamics MAE = {dyn_mae:.4f}, Reward MAE = {rew_mae:.4f}, "
        f"Termination BCE = {term_bce:.4f}, Termination F1 = {term_f1:.4f}, "
        f"Mean Uncertainty = {mean_uncertainty:.4f}"
    )

    return dyn_mae, rew_mae, term_bce, term_f1, mean_uncertainty, rng
