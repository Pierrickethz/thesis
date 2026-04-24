import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def _normalize_xy(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2:
        return None
    if pts.shape[0] == 2:
        return pts
    if pts.shape[1] == 2:
        return pts.T
    return None


def renorm_airfoil(points_xy):
    pts = _normalize_xy(points_xy)
    if pts is None:
        return None

    pts = np.asarray(pts, dtype=np.float32).copy()
    if pts.shape[1] < 4 or not np.all(np.isfinite(pts)):
        return None

    x = pts[0]
    y = pts[1]
    x = x - np.min(x)
    chord = max(float(np.max(x)), 1e-8)
    x = x / chord
    y = y / chord

    te_y = 0.5 * (y[0] + y[-1])
    y = y - te_y

    pts[0] = x
    pts[1] = y
    return pts.astype(np.float32)


def _close_loop(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] != 2 or pts.shape[1] < 4:
        return None
    if not np.all(np.isfinite(pts)):
        return None
    if np.linalg.norm(pts[:, 0] - pts[:, -1]) > 1e-6:
        pts = np.concatenate([pts, pts[:, :1]], axis=1)
    return pts


def _roll_start(points_xy, start_idx):
    pts = np.asarray(points_xy, dtype=np.float32)
    core = pts[:, :-1]
    rolled = np.roll(core, -int(start_idx), axis=1)
    return np.concatenate([rolled, rolled[:, :1]], axis=1)


def _resample_closed_loop(points_xy, n_points):
    pts = np.asarray(points_xy, dtype=np.float32)
    seg = np.diff(pts, axis=1)
    seg_len = np.sqrt((seg ** 2).sum(axis=0))
    total = float(seg_len.sum())
    if total <= 1e-8:
        return None
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    sample_s = np.linspace(0.0, total, int(n_points) + 1, dtype=np.float32)
    x = np.interp(sample_s, cum, pts[0]).astype(np.float32)
    y = np.interp(sample_s, cum, pts[1]).astype(np.float32)
    resampled = np.vstack([x, y]).astype(np.float32)
    return resampled


def _select_te_start(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    core = pts[:, :-1]
    x = core[0]
    y = core[1]
    max_x = float(np.max(x))
    mask = x >= (max_x - 0.01 * max(1e-6, np.ptp(x)))
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return int(np.argmax(x))
    return int(idxs[np.argmin(np.abs(y[idxs]))])


def _choose_upper_first(points_xy):
    pts = np.asarray(points_xy, dtype=np.float32)
    core = pts[:, :-1]
    half = max(2, core.shape[1] // 2)
    first_half_mean_y = float(np.mean(core[1, :half]))
    second_half_mean_y = float(np.mean(core[1, half:]))
    return first_half_mean_y >= second_half_mean_y


def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3, n_grid=200):
    if points_xy is None or points_xy.shape[1] < 20:
        return None

    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None

    # Sort points by x-coordinate.
    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    x_unique = []
    y_upper = []
    y_lower = []
    i = 0
    n = len(x)
    # Group points with similar x-coordinates and compute upper and lower y for each group.
    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1
        xs = x[i:j]
        ys = y[i:j]
        #for each x we take the max upper and min lower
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

    x_grid = np.linspace(float(x_unique.min()), float(x_unique.max()), n_grid, dtype=np.float32)
    y_upper_grid = np.interp(x_grid, x_unique, y_upper).astype(np.float32)
    y_lower_grid = np.interp(x_grid, x_unique, y_lower).astype(np.float32)
    return x_grid, y_upper_grid, y_lower_grid

#closed contur with same starting point, upper side first, and resampled to n_points
def canonicalize_airfoil_loop(points_xy, n_points=399):
    pts = _close_loop(points_xy)
    if pts is None:
        return None

    start_idx = _select_te_start(pts)
    candidate_a = _roll_start(pts, start_idx)
    candidate_b = _roll_start(pts[:, ::-1], pts.shape[1] - 2 - start_idx)

    if _choose_upper_first(candidate_a):
        chosen = candidate_a
    elif _choose_upper_first(candidate_b):
        chosen = candidate_b
    else:
        chosen = candidate_a

    return _resample_closed_loop(chosen, n_points=n_points)


def shape_distance(points_a, points_b, n_grid=200):
    split_a = split_upper_lower(points_a, n_grid=n_grid)
    split_b = split_upper_lower(points_b, n_grid=n_grid)
    if split_a is None or split_b is None:
        return None

    xa, yua, yla = split_a
    xb, yub, ylb = split_b
    x_min = max(float(xa.min()), float(xb.min()))
    x_max = min(float(xa.max()), float(xb.max()))
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
        return None

    x_grid = np.linspace(x_min, x_max, int(n_grid), dtype=np.float32)
    yua_i = np.interp(x_grid, xa, yua).astype(np.float32)
    yla_i = np.interp(x_grid, xa, yla).astype(np.float32)
    yub_i = np.interp(x_grid, xb, yub).astype(np.float32)
    ylb_i = np.interp(x_grid, xb, ylb).astype(np.float32)

    diff = np.stack([yua_i - yub_i, yla_i - ylb_i], axis=0)
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    return {
        "mse": mse,
        "mae": mae,
        "numel": int(diff.size),
    }


def airfoil_statistics(points_xy, le_x_threshold=0.10):
    split = split_upper_lower(points_xy)
    if split is None:
        return None

    x, yu, yl = split
    thickness = yu - yl
    camber = 0.5 * (yu + yl)
    return {
        "max_thickness": float(np.max(thickness)),
        "mean_thickness": float(np.mean(thickness)),
        "x_max_thickness": float(x[np.argmax(thickness)]),
        "max_camber_abs": float(np.max(np.abs(camber))),
        "mean_camber": float(np.mean(camber)),
        "x_max_camber_abs": float(x[np.argmax(np.abs(camber))]),
        "le_thickness_mean": float(np.mean(thickness[x <= le_x_threshold])) if np.sum(x <= le_x_threshold) >= 3 else float("nan"),
        "le_thickness_max": float(np.max(thickness[x <= le_x_threshold])) if np.sum(x <= le_x_threshold) >= 3 else float("nan"),
        "le_camber_mean": float(np.mean(camber[x <= le_x_threshold])) if np.sum(x <= le_x_threshold) >= 3 else float("nan"),
    }


def mean_stat(dict_list, key):
    vals = [d[key] for d in dict_list if key in d and np.isfinite(d[key])]
    return float(np.mean(vals)) if vals else float("nan")


def test_evaluation_latent_new(
    unet,
    sampler,
    bae_model,
    test_loader,
    device: str,
    weights,
    apply_reg=False,
    reg_factor=0.1,
    reg_exp=20,
    punish_tail_crossing=False,
    loss_type="mse",
    huber_delta=1.0,
):
    unet.eval()
    bae_model.eval()
    bae_model.change_auto_batch(True)
    lossfn = None
    if hasattr(sampler, "lossfn_builder"):
        lossfn = sampler.lossfn_builder(
            weights=weights,
            apply_reg=apply_reg,
            reg_factor=reg_factor,
            reg_exp=reg_exp,
            punish_tail_crossing=punish_tail_crossing,
            loss_type=loss_type,
            huber_delta=huber_delta,
        )

    test_total = 0.0
    test_x = 0.0
    test_alpha = 0.0
    n_test = 0

    with torch.no_grad():
        for x_init_batch, x_target_batch, c_scaled_batch, alpha_scaled_batch, _ in test_loader:
            x_init_batch = x_init_batch.to(device).float()
            x_target_batch = x_target_batch.to(device).float()
            c_scaled_batch = c_scaled_batch.to(device).float()
            alpha_scaled_batch = alpha_scaled_batch.to(device).float()

            init_latent = bae_model.encode(x_init_batch, z_ae_mode=True, scale_input=True)
            target_latent = bae_model.encode(x_target_batch, z_ae_mode=True, scale_input=True)

            bs = c_scaled_batch.shape[0]
            t = torch.randint(0, sampler.T, (bs,), device=device).long()
            try:
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(target_latent, t, device=device)
            except TypeError:
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(target_latent, t)
            alpha_schedule = getattr(sampler, "schedule_AoA", None)
            if alpha_schedule is None:
                alpha_schedule = getattr(sampler, "schedule_alpha")
            try:
                alpha_noisy, alpha_noise = alpha_schedule.forward_diffusion_sample(alpha_scaled_batch, t, device=device)
            except TypeError:
                alpha_noisy, alpha_noise = alpha_schedule.forward_diffusion_sample(alpha_scaled_batch, t)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_scaled_batch, init_latent, t)
            if lossfn is not None:
                total_loss, loss_x, loss_alpha, _ = lossfn(
                    x_noisy=x_noisy,
                    x_noise=x_noise,
                    x_noise_pred=x_noise_pred,
                    alpha_noise=alpha_noise,
                    alpha_noise_pred=alpha_noise_pred,
                    t=t,
                    bae_model=bae_model,
                    return_components=True,
                )
            else:
                total_loss, loss_x, loss_alpha = sampler.loss(
                    x_noise=x_noise,
                    x_noise_pred=x_noise_pred,
                    alpha_noise=alpha_noise,
                    alpha_noise_pred=alpha_noise_pred,
                    weight_x=float(weights[0]),
                    weight_alpha=float(weights[1]),
                    return_components=True,
                )

            test_total += total_loss.item() * bs
            test_x += loss_x.item() * bs
            test_alpha += loss_alpha.item() * bs
            n_test += bs

    return {
        "test_total_loss": test_total / n_test,
        "test_latent_noise_loss": test_x / n_test,
        "test_aoa_noise_loss": test_alpha / n_test,
        "n_test": int(n_test),
    }


def evaluate_block_a_latent_new(
    unet,
    sampler,
    bae_model,
    test_loader,
    device: str,
    alpha_scaler,
    case_nums_np=None,
):
    unet.eval()
    bae_model.eval()
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    try:
        bae_model.change_auto_batch(True)
    except Exception:
        pass

    latent_mse_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    xy_pair_count = 0

    shape_pair_count = 0
    n_gen = 0
    latent_numel = None
    xy_numel = None
    contour_ok = 0
    geom_gen_list = []
    geom_true_list = []
    rows = []
    xy_mse_per_sample = []
    xy_mae_per_sample = []
    all_alpha_true = []
    all_alpha_pred = []
    case_nums_arr = None if case_nums_np is None else np.asarray(case_nums_np)

    with torch.no_grad():
        for x_init_batch, x_target_batch, c_scaled_batch, _, alpha_true_batch in test_loader:
            x_init_batch = x_init_batch.to(device).float()
            x_target_batch = x_target_batch.to(device).float()
            c_scaled_batch = c_scaled_batch.to(device).float()
            alpha_true_batch = alpha_true_batch.to(device).float()

            init_latent = bae_model.encode(x_init_batch, z_ae_mode=True, scale_input=True)
            target_latent = bae_model.encode(x_target_batch, z_ae_mode=True, scale_input=True)

            bs = x_target_batch.shape[0]
            if hasattr(sampler, "sample"):
                gen_latent, alpha_scaled_pred = sampler.sample(
                    unet,
                    x0_cond=init_latent,
                    c=c_scaled_batch,
                )
            else:
                noise_x = torch.randn_like(target_latent)
                noise_alpha = torch.randn_like(alpha_true_batch)
                gen_latent, alpha_scaled_pred = sampler.sample_airfoil(
                    unet,
                    noise_x,
                    noise_alpha,
                    c_scaled_batch,
                    init_latent,
                    T=sampler.T,
                )

            gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
            gen_xy_np_raw = gen_xy.detach().cpu().numpy().astype(np.float32)
            true_xy_np_raw = x_target_batch.detach().cpu().numpy().astype(np.float32)

            gen_xy_np = np.asarray([renorm_airfoil(x) for x in gen_xy_np_raw], dtype=np.float32)
            true_xy_np = np.asarray([renorm_airfoil(x) for x in true_xy_np_raw], dtype=np.float32)
            batch_xy_diff = gen_xy_np - true_xy_np

            alpha_pred = alpha_scaler.inverse_transform(alpha_scaled_pred)

            if latent_numel is None:
                latent_numel = int(target_latent[0].numel())

            latent_mse_sum += F.mse_loss(gen_latent, target_latent, reduction="sum").item()
            aoa_mae_sum += F.l1_loss(alpha_pred.view(-1, 1), alpha_true_batch, reduction="sum").item()
            aoa_rmse_sum += F.mse_loss(alpha_pred.view(-1, 1), alpha_true_batch, reduction="sum").item()
            alpha_final_np = alpha_pred.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true_batch.detach().cpu().view(-1).numpy()
            gen_latent_np = gen_latent.detach().cpu().numpy()
            target_latent_np = target_latent.detach().cpu().numpy()
            all_alpha_true.append(alpha_true_np.copy())
            all_alpha_pred.append(alpha_final_np.copy())

            for i in range(bs):
                pts_gen = gen_xy_np[i]
                pts_true = true_xy_np[i]
                stats_gen = airfoil_statistics(pts_gen)
                stats_true = airfoil_statistics(pts_true)
                if stats_gen is not None:
                    contour_ok += 1
                    geom_gen_list.append(stats_gen)
                if stats_true is not None:
                    geom_true_list.append(stats_true)

                sample_index = n_gen + i
                diff = batch_xy_diff[i]
                sample_xy_mse = float(np.mean(diff ** 2))
                sample_xy_mae = float(np.mean(np.abs(diff)))
                xy_mse_per_sample.append(sample_xy_mse)
                xy_mae_per_sample.append(sample_xy_mae)

                row = {
                    "sample_index": sample_index,
                    "case_num": int(case_nums_arr[sample_index]) if case_nums_arr is not None and sample_index < len(case_nums_arr) else None,
                    "xy_mse": sample_xy_mse,
                    "xy_mae": sample_xy_mae,
                    "aoa_true": float(alpha_true_np[i]),
                    "aoa_pred": float(alpha_final_np[i]),
                    "latent_l2": float(np.mean((gen_latent_np[i] - target_latent_np[i]) ** 2)),
                    "geom_gen_ok": stats_gen is not None,
                    "geom_true_ok": stats_true is not None,
                    "contour_extraction_ok": stats_gen is not None,
                }
                if stats_gen is not None:
                    row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
                if stats_true is not None:
                    row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
                rows.append(row)

                shape_dist = shape_distance(pts_gen, pts_true)
                if shape_dist is not None:
                    shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
                    shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
                    shape_pair_count += shape_dist["numel"]

            xy_mse_sum += float(np.sum(batch_xy_diff ** 2))
            xy_mae_sum += float(np.sum(np.abs(batch_xy_diff)))
            xy_pair_count += int(batch_xy_diff.size)
            n_gen += bs

    try:
        bae_model.change_auto_batch(old_auto_batch)
    except Exception:
        pass

    alpha_true_all = np.concatenate(all_alpha_true, axis=0)
    alpha_pred_all = np.concatenate(all_alpha_pred, axis=0)
    alpha_corr = float(np.corrcoef(alpha_true_all, alpha_pred_all)[0, 1]) if n_gen > 1 else float("nan")
    xy_mse_arr = np.asarray(xy_mse_per_sample, dtype=np.float64)
    xy_mae_arr = np.asarray(xy_mae_per_sample, dtype=np.float64)
    worst_xy_idx = int(np.nanargmax(xy_mse_arr)) if xy_mse_arr.size else None
    metrics = {
        "metric_definition": "direct renorm_airfoil(generated_raw) vs renorm_airfoil(target_raw), same point order",
        "generated_samples": int(n_gen),
        "xy_mse": float(xy_mse_sum / xy_pair_count) if xy_pair_count > 0 else float("nan"),
        "xy_mae": float(xy_mae_sum / xy_pair_count) if xy_pair_count > 0 else float("nan"),
        "xy_rmse": float((xy_mse_sum / xy_pair_count) ** 0.5) if xy_pair_count > 0 else float("nan"),
        "xy_mse_sample_mean": float(np.nanmean(xy_mse_arr)) if xy_mse_arr.size else float("nan"),
        "xy_mse_sample_median": float(np.nanmedian(xy_mse_arr)) if xy_mse_arr.size else float("nan"),
        "xy_mse_sample_p90": float(np.nanpercentile(xy_mse_arr, 90)) if xy_mse_arr.size else float("nan"),
        "xy_mse_sample_p95": float(np.nanpercentile(xy_mse_arr, 95)) if xy_mse_arr.size else float("nan"),
        "xy_mse_sample_max": float(np.nanmax(xy_mse_arr)) if xy_mse_arr.size else float("nan"),
        "xy_mae_sample_mean": float(np.nanmean(xy_mae_arr)) if xy_mae_arr.size else float("nan"),
        "xy_mae_sample_median": float(np.nanmedian(xy_mae_arr)) if xy_mae_arr.size else float("nan"),
        "xy_worst_sample_index": worst_xy_idx,
        "xy_worst_case_num": int(case_nums_arr[worst_xy_idx]) if case_nums_arr is not None and worst_xy_idx is not None and worst_xy_idx < len(case_nums_arr) else None,
        "shape_mse": float(shape_mse_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "shape_mae": float(shape_mae_sum / shape_pair_count) if shape_pair_count > 0 else float("nan"),
        "latent_mse": float(latent_mse_sum / (n_gen * latent_numel)),
        "aoa_mae": float(aoa_mae_sum / n_gen),
        "aoa_rmse": float((aoa_rmse_sum / n_gen) ** 0.5),
        "aoa_true_mean": float(np.mean(alpha_true_all)),
        "aoa_true_std": float(np.std(alpha_true_all)),
        "aoa_pred_mean": float(np.mean(alpha_pred_all)),
        "aoa_pred_std": float(np.std(alpha_pred_all)),
        "aoa_bias": float(np.mean(alpha_pred_all - alpha_true_all)),
        "aoa_corr": alpha_corr,
        "contour_extraction_success_rate": float(contour_ok / n_gen),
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
    return metrics, pd.DataFrame(rows)
