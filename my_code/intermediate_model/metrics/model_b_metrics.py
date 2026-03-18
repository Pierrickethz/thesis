import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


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


def test_evaluation_b(unet, sampler, test_loader, device: str, T: int):
    unet.eval()
    test_total = 0.0
    n_test = 0

    with torch.no_grad():
        for x_curr, c_batch, delta_batch in test_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            delta_batch = delta_batch.to(device).float()

            bs = x_curr.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            delta_noisy, delta_noise = sampler.schedule.forward_diffusion_sample(delta_batch, t)
            delta_noise_pred = unet(delta_noisy, c_batch, x_curr, t)
            loss = F.mse_loss(delta_noise_pred, delta_noise)

            test_total += loss.item() * bs
            n_test += bs

    return {
        "test_total_loss": test_total / max(1, n_test),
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
    opt_sdf_np,
    c_np,
    device: str,
    spec,
    sdf_to_airfoil_points_xy,
    iterative_optimizer,
    step_scale: float,
    max_inference_steps: int,
    step_stop_threshold: float,
    num_reference_steps: int,
    step_clip=None,
    batch_size: int = 32,
):
    unet.eval()

    step_mse_sum = 0.0
    step_mae_sum = 0.0
    final_sdf_mse_sum = 0.0
    final_sdf_mae_sum = 0.0
    n_gen = 0
    contour_ok = 0
    optimizer_steps_total = 0

    geom_gen_list = []
    geom_true_list = []
    rows = []
    sdf_numel = int(np.prod(init_sdf_np.shape[1:]))

    reference_step_np = (opt_sdf_np - init_sdf_np) / max(1, num_reference_steps)

    for start in range(0, len(init_sdf_np), batch_size):
        end = min(start + batch_size, len(init_sdf_np))
        x_init = torch.from_numpy(np.asarray(init_sdf_np[start:end], dtype=np.float32)).to(device)
        x_opt = torch.from_numpy(np.asarray(opt_sdf_np[start:end], dtype=np.float32)).to(device)
        c_batch = torch.from_numpy(np.asarray(c_np[start:end], dtype=np.float32)).to(device)

        final_pred, trajectory, step_predictions = iterative_optimizer(
            model=unet,
            sampler=sampler,
            x_seed=x_init,
            c=c_batch,
            step_scale=step_scale,
            max_steps=max_inference_steps,
            stop_threshold=step_stop_threshold,
            step_clip=step_clip,
        )

        if len(step_predictions) == 0:
            first_step_pred = torch.zeros_like(x_init)
            used_steps = 0
        else:
            first_step_pred = step_predictions[0]
            used_steps = len(step_predictions)

        true_step = torch.from_numpy(np.asarray(reference_step_np[start:end], dtype=np.float32)).to(device)

        step_mse_sum += F.mse_loss(first_step_pred, true_step, reduction="sum").item()
        step_mae_sum += F.l1_loss(first_step_pred, true_step, reduction="sum").item()
        final_sdf_mse_sum += F.mse_loss(final_pred, x_opt, reduction="sum").item()
        final_sdf_mae_sum += F.l1_loss(final_pred, x_opt, reduction="sum").item()
        optimizer_steps_total += used_steps * (end - start)

        final_pred_np = final_pred.detach().cpu().numpy()
        x_opt_np = x_opt.detach().cpu().numpy()

        for local_idx in range(end - start):
            global_idx = start + local_idx
            pts_gen = sdf_to_airfoil_points_xy(
                final_pred_np[local_idx],
                spec=spec,
                level=0.0,
                min_points=10,
                upsample_factor=8,
                return_all_contours=False,
            )
            pts_true = sdf_to_airfoil_points_xy(
                x_opt_np[local_idx],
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
                "contour_extraction_ok": stats_gen is not None,
                "optimizer_steps_used": used_steps,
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
        "step_mse": float(step_mse_sum / num_sdf_values),
        "step_mae": float(step_mae_sum / num_sdf_values),
        "reconstructed_next_sdf_mse": float(final_sdf_mse_sum / num_sdf_values),
        "reconstructed_next_sdf_mae": float(final_sdf_mae_sum / num_sdf_values),
        "sdf_mse": float(final_sdf_mse_sum / num_sdf_values),
        "sdf_mae": float(final_sdf_mae_sum / num_sdf_values),
        "contour_extraction_success_rate": float(contour_ok / n_gen),
        "avg_optimizer_steps_used": float(optimizer_steps_total / n_gen),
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
