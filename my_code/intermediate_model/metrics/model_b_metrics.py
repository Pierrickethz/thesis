import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def build_transition_conditions(c_current, c_next):
    return torch.cat([c_current, c_next], dim=1)


def reconstruct_clean_delta(delta_noisy_z, z_next_noise_pred, t, schedule_x):
    alpha_bar_t = schedule_x.get(schedule_x.alpha_bars, t, delta_noisy_z.shape)
    return (delta_noisy_z - torch.sqrt(1.0 - alpha_bar_t) * z_next_noise_pred) / torch.sqrt(alpha_bar_t)


def reconstruct_clean_alpha(alpha_noisy, alpha_noise_pred, t, schedule_alpha):
    alpha_bar_t = schedule_alpha.get(schedule_alpha.alpha_bars, t, alpha_noisy.shape)
    return (alpha_noisy - torch.sqrt(1.0 - alpha_bar_t) * alpha_noise_pred) / torch.sqrt(alpha_bar_t)


def normalize_alpha_tensor(alpha_raw, alpha_mean, alpha_scale):
    return torch.clamp((alpha_raw - alpha_mean) / alpha_scale, -1.0, 1.0)


def disable_alpha_in_condition(c_tensor):
    c_out = c_tensor.clone()
    if c_out.shape[1] >= 4:
        c_out[:, 3:4] = 0.0
    if c_out.shape[1] >= 8:
        c_out[:, 7:8] = 0.0
    return c_out


@torch.no_grad()
def predict_delta_transition_b(
    unet,
    sampler,
    z_curr,
    c_transition,
    alpha_target,
    t_index=None,
    disable_alpha: bool = False,
):
    delta_z_pred, alpha_next_pred, debug = sample_delta_transition_b(
        unet=unet,
        sampler=sampler,
        z_curr=z_curr,
        c_transition=c_transition,
        alpha_start=None,
        snapshot_steps=None,
        return_snapshots=False,
        disable_alpha=disable_alpha,
    )
    debug["requested_t_index"] = None if t_index is None else int(max(0, min(t_index, sampler.T - 1)))
    debug["alpha_target_norm"] = float(torch.norm(alpha_target).item())
    return delta_z_pred, alpha_next_pred, debug


@torch.no_grad()
def sample_delta_transition_b(
    unet,
    sampler,
    z_curr,
    c_transition,
    alpha_start=None,
    snapshot_steps=None,
    return_snapshots=False,
    disable_alpha: bool = False,
):
    batch_size = z_curr.shape[0]
    if disable_alpha:
        c_transition = disable_alpha_in_condition(c_transition)
        alpha_start = torch.zeros(batch_size, 1, device=z_curr.device, dtype=z_curr.dtype)
    if alpha_start is None:
        alpha_target_norm = float("nan")
    else:
        alpha_target_norm = float(torch.norm(alpha_start).item())
    delta_z_pred, alpha_next_pred, snapshots = sampler.sample(
        model=unet,
        x0_cond=z_curr,
        c=c_transition,
        alpha_start=alpha_start,
        snapshot_steps=snapshot_steps,
        return_snapshots=True,
    )

    debug = {
        "t_index": 0,
        "z_curr_norm": float(torch.norm(z_curr).item()),
        "alpha_target_norm": alpha_target_norm,
        "delta_noisy_norm": float(torch.norm(snapshots[max(snapshots.keys())]["x"]).item()) if snapshots else float("nan"),
        "delta_noise_pred_norm": float("nan"),
        "delta_pred_norm": float(torch.norm(delta_z_pred).item()),
        "alpha_noisy_norm": float(torch.norm(snapshots[max(snapshots.keys())]["alpha"]).item()) if snapshots else float("nan"),
        "alpha_noise_pred_norm": float("nan"),
        "alpha_pred_norm": float(torch.norm(alpha_next_pred).item()),
        "delta_pred_abs_mean": float(delta_z_pred.abs().mean().item()),
        "delta_pred_abs_max": float(delta_z_pred.abs().max().item()),
        "alpha_pred_mean": float(alpha_next_pred.mean().item()),
    }
    if disable_alpha:
        alpha_next_pred = torch.zeros_like(alpha_next_pred)
        debug["alpha_noisy_norm"] = 0.0
        debug["alpha_pred_norm"] = 0.0
        debug["alpha_pred_mean"] = 0.0
    if return_snapshots:
        return delta_z_pred, alpha_next_pred, debug, snapshots
    return delta_z_pred, alpha_next_pred, debug


def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3):
    if points_xy is None or points_xy.shape[1] < 20:
        return None

    x = points_xy[0]
    y = points_xy[1]

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None

    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    x_unique = []
    y_upper = []
    y_lower = []

    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1

        xs = x[i:j]
        ys = y[i:j]

        x_unique.append(xs.mean())
        y_upper.append(np.max(ys))
        y_lower.append(np.min(ys))
        i = j

    x_unique = np.asarray(x_unique, dtype=np.float32)
    y_upper = np.asarray(y_upper, dtype=np.float32)
    y_lower = np.asarray(y_lower, dtype=np.float32)

    mask = (x_unique >= x_min) & (x_unique <= x_max)
    x_unique = x_unique[mask]
    y_upper = y_upper[mask]
    y_lower = y_lower[mask]

    if len(x_unique) < 20:
        return None

    return x_unique, y_upper, y_lower


def airfoil_statistics(points_xy, le_x_threshold=0.10):
    split = split_upper_lower(points_xy)
    if split is None:
        return None

    x, yu, yl = split
    thickness = yu - yl
    camber = 0.5 * (yu + yl)

    if len(x) < 5:
        return None

    return {
        "max_thickness": float(np.max(thickness)),
        "mean_thickness": float(np.mean(thickness)),
        "x_max_thickness": float(x[np.argmax(thickness)]),
        "max_camber_abs": float(np.max(np.abs(camber))),
        "mean_camber": float(np.mean(camber)),
        "x_max_camber_abs": float(x[np.argmax(np.abs(camber))]),
        "le_thickness_mean": float(np.mean(thickness[x <= le_x_threshold])) if np.sum(x <= le_x_threshold) >= 3 else np.nan,
        "le_thickness_max": float(np.max(thickness[x <= le_x_threshold])) if np.sum(x <= le_x_threshold) >= 3 else np.nan,
        "le_camber_mean": float(np.mean(camber[x <= le_x_threshold])) if np.sum(x <= le_x_threshold) >= 3 else np.nan,
    }


def mean_stat(dict_list, key):
    vals = [d[key] for d in dict_list if key in d and np.isfinite(d[key])]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals))


def test_evaluation_b(
    unet,
    sampler,
    sdf_model,
    test_loader,
    device: str,
    T: int,
    latent_delta_scale: float,
    latent_delta_mean: float = 0.0,
    alpha_scale: float = 1.0,
    alpha_mean: float = 0.0,
    disable_alpha: bool = False,
):
    unet.eval()
    sdf_model.eval()
    if torch.is_tensor(latent_delta_mean):
        latent_delta_mean_t = latent_delta_mean.to(device=device, dtype=torch.float32)
    else:
        latent_delta_mean_t = torch.tensor(latent_delta_mean, device=device, dtype=torch.float32)
    if torch.is_tensor(latent_delta_scale):
        latent_delta_scale_t = latent_delta_scale.to(device=device, dtype=torch.float32)
    else:
        latent_delta_scale_t = torch.tensor(latent_delta_scale, device=device, dtype=torch.float32)
    if torch.is_tensor(alpha_mean):
        alpha_mean_t = alpha_mean.to(device=device, dtype=torch.float32).view(1, 1)
    else:
        alpha_mean_t = torch.tensor(alpha_mean, device=device, dtype=torch.float32).view(1, 1)
    if torch.is_tensor(alpha_scale):
        alpha_scale_t = alpha_scale.to(device=device, dtype=torch.float32).view(1, 1)
    else:
        alpha_scale_t = torch.tensor(alpha_scale, device=device, dtype=torch.float32).view(1, 1)
    test_total = 0.0
    test_x = 0.0
    test_alpha = 0.0
    test_delta_z = 0.0
    n_test = 0

    with torch.no_grad():
        for x_curr, c_batch, x_next, c_next_batch in test_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            x_next = x_next.to(device).float()
            c_next_batch = c_next_batch.to(device).float()
            c_batch_norm = c_batch.clone()
            c_next_batch_norm = c_next_batch.clone()
            c_batch_norm[:, 3:4] = normalize_alpha_tensor(c_batch_norm[:, 3:4], alpha_mean_t, alpha_scale_t)
            c_next_batch_norm[:, 3:4] = normalize_alpha_tensor(c_next_batch_norm[:, 3:4], alpha_mean_t, alpha_scale_t)
            if disable_alpha:
                c_batch_norm = disable_alpha_in_condition(c_batch_norm)
                c_next_batch_norm = disable_alpha_in_condition(c_next_batch_norm)
                alpha_next = torch.zeros_like(c_next_batch_norm[:, 3:4])
            else:
                alpha_next = c_next_batch_norm[:, 3:4]
            c_transition = build_transition_conditions(c_batch_norm, c_next_batch_norm)

            z_curr = sdf_model.encode_sdf(x_curr)
            z_next = sdf_model.encode_sdf(x_next)
            delta_z = ((z_next - z_curr) - latent_delta_mean_t) / latent_delta_scale_t
            delta_z = torch.clamp(delta_z, -1.0, 1.0)

            bs = x_curr.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            delta_noisy_z, z_next_noise = sampler.schedule_x.forward_diffusion_sample(delta_z, t)
            if disable_alpha:
                alpha_noisy = torch.zeros(bs, 1, device=device, dtype=delta_z.dtype)
                alpha_noise = torch.zeros_like(alpha_noisy)
            else:
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_next, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)
            z_next_noise_pred, alpha_noise_pred = unet(delta_noisy_z, alpha_noisy, c_transition, z_curr, t)
            loss, loss_x, loss_alpha = sampler.loss(
                x_noise=z_next_noise,
                x_noise_pred=z_next_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                weight_alpha=0.0 if disable_alpha else 1.0,
                return_components=True,
            )
            delta_z_pred = reconstruct_clean_delta(
                delta_noisy_z=delta_noisy_z,
                z_next_noise_pred=z_next_noise_pred,
                t=t,
                schedule_x=sampler.schedule_x,
            )
            loss_delta_z = F.mse_loss(delta_z_pred, delta_z)
            loss = loss + loss_delta_z

            test_total += loss.item() * bs
            test_x += loss_x.item() * bs
            test_alpha += loss_alpha.item() * bs
            test_delta_z += loss_delta_z.item() * bs
            n_test += bs

    return {
        "test_total_loss": test_total / max(1, n_test),
        "test_x_loss": test_x / max(1, n_test),
        "test_alpha_loss": test_alpha / max(1, n_test),
        "test_delta_z_loss": test_delta_z / max(1, n_test),
        "n_test": int(n_test),
    }


def save_rows_to_csv(rows, path: Path):
    if len(rows) == 0:
        return

    keys = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_block_a_b(
    unet,
    sampler,
    init_sdf_np,
    first_next_sdf_np,
    final_sdf_np,
    c_np,
    final_c_np,
    inference_steps_np,
    device: str,
    spec,
    sdf_to_airfoil_points_xy,
    iterative_optimizer,
    step_scale: float,
    max_inference_steps: int,
    step_stop_threshold: float,
    step_compression: int,
    step_clip=None,
    batch_size: int = 32,
    delta_scale: float = 1.0,
    delta_shift: float = 0.0,
    alpha_scale: float = 1.0,
    alpha_shift: float = 0.0,
    disable_alpha: bool = False,
):
    unet.eval()

    step_mse_sum = 0.0
    step_mae_sum = 0.0
    init_sdf_mse_sum = 0.0
    init_sdf_mae_sum = 0.0
    final_sdf_mse_sum = 0.0
    final_sdf_mae_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    improved_over_init_count = 0
    relative_improvement_sum = 0.0
    n_gen = 0
    contour_ok = 0
    optimizer_steps_total = 0
    delta_z_true_norm_sum = 0.0
    delta_z_pred_norm_sum = 0.0
    delta_z_norm_ratio_sum = 0.0

    geom_gen_list = []
    geom_true_list = []
    rows = []
    sdf_numel = int(np.prod(init_sdf_np.shape[1:]))

    for start in range(0, len(init_sdf_np), batch_size):
        end = min(start + batch_size, len(init_sdf_np))
        x_init = torch.from_numpy(np.asarray(init_sdf_np[start:end], dtype=np.float32)).to(device)
        x_first_next = torch.from_numpy(np.asarray(first_next_sdf_np[start:end], dtype=np.float32)).to(device)
        x_final = torch.from_numpy(np.asarray(final_sdf_np[start:end], dtype=np.float32)).to(device)
        c_batch = torch.from_numpy(np.asarray(c_np[start:end], dtype=np.float32)).to(device)
        inference_steps_batch = np.asarray(inference_steps_np[start:end], dtype=np.int64)

        for local_idx in range(end - start):
            single_init = x_init[local_idx:local_idx + 1]
            single_first_next = x_first_next[local_idx:local_idx + 1]
            single_final = x_final[local_idx:local_idx + 1]
            single_c = c_batch[local_idx:local_idx + 1]
            single_final_c = torch.from_numpy(np.asarray(final_c_np[start + local_idx:start + local_idx + 1], dtype=np.float32)).to(device)
            rollout_steps = max(1, min(int(inference_steps_batch[local_idx]), max_inference_steps))

            final_pred, alpha_final, trajectory, delta_predictions = iterative_optimizer(
                model=unet,
                sampler=sampler,
                x_seed=single_init,
                c=single_c,
                c_next=single_final_c,
                step_scale=step_scale,
                max_steps=rollout_steps,
                stop_threshold=step_stop_threshold,
                step_clip=step_clip,
                delta_scale=delta_scale,
                delta_shift=delta_shift,
                alpha_scale=alpha_scale,
                alpha_shift=alpha_shift,
                disable_alpha=disable_alpha,
            )

            if len(trajectory) <= 1:
                pred_step = torch.zeros_like(single_init)
                used_steps = 0
            else:
                pred_step = trajectory[1] - single_init
                used_steps = len(delta_predictions)

            true_step = single_first_next - single_init
            delta_z_true_norm = float(torch.norm(true_step).item())
            delta_z_pred_norm = float(torch.norm(pred_step).item())
            delta_z_norm_ratio = float(delta_z_pred_norm / max(delta_z_true_norm, 1e-8))

            step_mse_sum += F.mse_loss(pred_step, true_step, reduction="sum").item()
            step_mae_sum += F.l1_loss(pred_step, true_step, reduction="sum").item()
            init_sdf_mse_sum += F.mse_loss(single_init, single_final, reduction="sum").item()
            init_sdf_mae_sum += F.l1_loss(single_init, single_final, reduction="sum").item()
            final_sdf_mse_sum += F.mse_loss(final_pred, single_final, reduction="sum").item()
            final_sdf_mae_sum += F.l1_loss(final_pred, single_final, reduction="sum").item()
            alpha_true = single_final_c[:, 3:4]
            if not disable_alpha:
                aoa_mae_sum += F.l1_loss(alpha_final.view(1, 1), alpha_true, reduction="sum").item()
                aoa_rmse_sum += F.mse_loss(alpha_final.view(1, 1), alpha_true, reduction="sum").item()
            optimizer_steps_total += used_steps
            delta_z_true_norm_sum += delta_z_true_norm
            delta_z_pred_norm_sum += delta_z_pred_norm
            delta_z_norm_ratio_sum += delta_z_norm_ratio

            init_target_l1 = F.l1_loss(single_init, single_final, reduction="mean").item()
            gen_target_l1 = F.l1_loss(final_pred, single_final, reduction="mean").item()
            init_target_mse = F.mse_loss(single_init, single_final, reduction="mean").item()
            gen_target_mse = F.mse_loss(final_pred, single_final, reduction="mean").item()
            gen_closer_than_init = gen_target_l1 < init_target_l1
            improved_over_init_count += int(gen_closer_than_init)
            relative_improvement = 1.0 - (gen_target_l1 / max(init_target_l1, 1e-8))
            relative_improvement_sum += relative_improvement

            final_pred_np = final_pred.detach().cpu().numpy()
            x_final_np = single_final.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()
            global_idx = start + local_idx
            pts_gen = sdf_to_airfoil_points_xy(
                final_pred_np[0],
                spec=spec,
                level=0.0,
                min_points=10,
                upsample_factor=8,
                return_all_contours=False,
            )
            pts_true = sdf_to_airfoil_points_xy(
                x_final_np[0],
                spec=spec,
                level=0.0,
                min_points=10,
                upsample_factor=8,
                return_all_contours=False,
            )

            stats_gen = airfoil_statistics(pts_gen)
            stats_true = airfoil_statistics(pts_true)

            if stats_gen is not None:
                contour_ok += 1
                geom_gen_list.append(stats_gen)
            if stats_true is not None:
                geom_true_list.append(stats_true)

            row = {
                "sample_index": global_idx,
                "aoa_true": float(alpha_true_np[0]),
                "aoa_pred": float(alpha_final_np[0]),
                "geom_gen_ok": stats_gen is not None,
                "geom_true_ok": stats_true is not None,
                "contour_extraction_ok": stats_gen is not None,
                "optimizer_steps_used": used_steps,
                "step_compression": int(step_compression),
                "step_scale": float(step_scale),
                "sdf_mae": float(gen_target_l1),
                "sdf_mse": float(gen_target_mse),
                "init_target_sdf_l1_distance": float(init_target_l1),
                "gen_target_sdf_l1_distance": float(gen_target_l1),
                "init_target_sdf_mse_distance": float(init_target_mse),
                "gen_target_sdf_mse_distance": float(gen_target_mse),
                "gen_closer_than_init": bool(gen_closer_than_init),
                "relative_distance_improvement": float(relative_improvement),
                "delta_z_true_norm": delta_z_true_norm,
                "delta_z_pred_norm": delta_z_pred_norm,
                "delta_z_norm_ratio": delta_z_norm_ratio,
            }
            if stats_gen is not None:
                row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
            if stats_true is not None:
                row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
            rows.append(row)

        n_gen += end - start

    if n_gen == 0:
        raise RuntimeError("No samples evaluated in Block A for Model B.")

    num_sdf_values = n_gen * sdf_numel
    block_a_metrics = {
        "generated_samples": int(n_gen),
        "sdf_mse": float(final_sdf_mse_sum / num_sdf_values),
        "sdf_mae": float(final_sdf_mae_sum / num_sdf_values),
        "init_to_target_sdf_mse_distance": float(init_sdf_mse_sum / num_sdf_values),
        "init_to_target_sdf_l1_distance": float(init_sdf_mae_sum / num_sdf_values),
        "gen_to_target_sdf_mse_distance": float(final_sdf_mse_sum / num_sdf_values),
        "gen_to_target_sdf_l1_distance": float(final_sdf_mae_sum / num_sdf_values),
        "gen_closer_than_init_rate": float(improved_over_init_count / n_gen),
        "mean_relative_distance_improvement": float(relative_improvement_sum / n_gen),
        "aoa_mae": float("nan") if disable_alpha else float(aoa_mae_sum / n_gen),
        "aoa_rmse": float("nan") if disable_alpha else float((aoa_rmse_sum / n_gen) ** 0.5),
        "contour_extraction_success_rate": float(contour_ok / n_gen),
        "step_mse": float(step_mse_sum / num_sdf_values),
        "step_mae": float(step_mae_sum / num_sdf_values),
        "reconstructed_next_sdf_mse": float(final_sdf_mse_sum / num_sdf_values),
        "reconstructed_next_sdf_mae": float(final_sdf_mae_sum / num_sdf_values),
        "avg_optimizer_steps_used": float(optimizer_steps_total / n_gen),
        "delta_z_true_norm_mean": float(delta_z_true_norm_sum / n_gen),
        "delta_z_pred_norm_mean": float(delta_z_pred_norm_sum / n_gen),
        "delta_z_norm_ratio_mean": float(delta_z_norm_ratio_sum / n_gen),
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat(geom_gen_list, "max_thickness"),
            "max_thickness_true": mean_stat(geom_true_list, "max_thickness"),
            "mean_thickness_generated": mean_stat(geom_gen_list, "mean_thickness"),
            "mean_thickness_true": mean_stat(geom_true_list, "mean_thickness"),
            "x_max_thickness_generated": mean_stat(geom_gen_list, "x_max_thickness"),
            "x_max_thickness_true": mean_stat(geom_true_list, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat(geom_gen_list, "max_camber_abs"),
            "max_camber_abs_true": mean_stat(geom_true_list, "max_camber_abs"),
            "mean_camber_generated": mean_stat(geom_gen_list, "mean_camber"),
            "mean_camber_true": mean_stat(geom_true_list, "mean_camber"),
            "x_max_camber_abs_generated": mean_stat(geom_gen_list, "x_max_camber_abs"),
            "x_max_camber_abs_true": mean_stat(geom_true_list, "x_max_camber_abs"),
            "le_thickness_mean_generated": mean_stat(geom_gen_list, "le_thickness_mean"),
            "le_thickness_mean_true": mean_stat(geom_true_list, "le_thickness_mean"),
            "le_thickness_max_generated": mean_stat(geom_gen_list, "le_thickness_max"),
            "le_thickness_max_true": mean_stat(geom_true_list, "le_thickness_max"),
            "le_camber_mean_generated": mean_stat(geom_gen_list, "le_camber_mean"),
            "le_camber_mean_true": mean_stat(geom_true_list, "le_camber_mean"),
        },
    }

    return block_a_metrics, rows
