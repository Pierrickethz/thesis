
import numpy as np
import pandas as pd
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
    le_mask = x <= le_x_threshold
    return {
        "max_thickness": float(np.max(thickness)),
        "mean_thickness": float(np.mean(thickness)),
        "x_max_thickness": float(x[np.argmax(thickness)]),
        "max_camber_abs": float(np.max(np.abs(camber))),
        "mean_camber": float(np.mean(camber)),
        "x_max_camber_abs": float(x[np.argmax(np.abs(camber))]),
        "le_thickness_mean": float(np.mean(thickness[le_mask])) if np.sum(le_mask) >= 3 else float("nan"),
        "le_thickness_max": float(np.max(thickness[le_mask])) if np.sum(le_mask) >= 3 else float("nan"),
        "le_camber_mean": float(np.mean(camber[le_mask])) if np.sum(le_mask) >= 3 else float("nan"),
    }


def canonicalize_airfoil_loop(points_xy):
    split = split_upper_lower(points_xy)
    if split is None:
        return None
    x, yu, yl = split
    upper = np.vstack((x[::-1], yu[::-1]))
    lower = np.vstack((x[1:], yl[1:]))
    return np.concatenate((upper, lower), axis=1).astype(np.float32)


def mean_stat(dict_list, key):
    vals = [d[key] for d in dict_list if key in d and np.isfinite(d[key])]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals))


def strip_value_stats(strip_np: np.ndarray):
    strip_np = np.asarray(strip_np, dtype=np.float32)
    return {
        "min": float(np.min(strip_np)),
        "max": float(np.max(strip_np)),
        "mean": float(np.mean(strip_np)),
        "mean_thickness": float(np.mean(strip_np[0] - strip_np[1])),
    }


def test_evaluation_latent_new(unet, sampler, sdf_model, test_loader, device: str, T: int):
    unet.eval()
    sdf_model.eval()
    test_total = test_x = test_alpha = 0.0
    n_test = 0
    with torch.no_grad():
        for _, _, c_batch, init_strip_batch, target_strip_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_strip_batch = init_strip_batch.to(device).float()
            target_strip_batch = target_strip_batch.to(device).float()

            x0_cond = sdf_model.encode_sdf(init_strip_batch)
            x_0 = sdf_model.encode_sdf(target_strip_batch)
            alpha_0 = c_batch[:, 3:4]
            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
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


def evaluate_block_a_latent_new(unet, sampler, sdf_model, test_loader, device: str, spec, strip_to_airfoil_points_xy):
    unet.eval()
    sdf_model.eval()

    strip_mse_sum = strip_mae_sum = latent_mse_sum = 0.0
    aoa_mae_sum = aoa_rmse_sum = 0.0
    xy_mse_sum = xy_mae_sum = 0.0
    xy_pair_count = n_gen = 0

    geom_gen_list = []
    geom_true_list = []
    contour_ok = 0
    rows = []
    strip_numel = latent_numel = None
    all_alpha_true = []
    all_alpha_pred = []

    with torch.no_grad():
        for _, _, c_batch, init_strip_batch, target_strip_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_strip_batch = init_strip_batch.to(device).float()
            target_strip_batch = target_strip_batch.to(device).float()
            x0_cond = sdf_model.encode_sdf(init_strip_batch)
            target_latent = sdf_model.encode_sdf(target_strip_batch)
            alpha_true = c_batch[:, 3:4]

            gen_latent, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_batch)
            gen_strip, _, _ = sdf_model.decode_z(gen_latent)

            bs = c_batch.shape[0]
            if strip_numel is None:
                strip_numel = int(target_strip_batch[0].numel())
            if latent_numel is None:
                latent_numel = int(target_latent[0].numel())

            strip_mse_sum += F.mse_loss(gen_strip, target_strip_batch, reduction="sum").item()
            strip_mae_sum += F.l1_loss(gen_strip, target_strip_batch, reduction="sum").item()
            latent_mse_sum += F.mse_loss(gen_latent, target_latent, reduction="sum").item()
            aoa_mae_sum += F.l1_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()
            aoa_rmse_sum += F.mse_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()

            gen_strip_np = gen_strip.detach().cpu().numpy()
            true_strip_np = target_strip_batch.detach().cpu().numpy()
            gen_latent_np = gen_latent.detach().cpu().numpy()
            target_latent_np = target_latent.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()
            all_alpha_true.append(alpha_true_np.copy())
            all_alpha_pred.append(alpha_final_np.copy())

            for i in range(bs):
                pts_gen = strip_to_airfoil_points_xy(gen_strip_np[i], spec)
                pts_true = strip_to_airfoil_points_xy(true_strip_np[i], spec)
                stats_gen = airfoil_statistics(pts_gen)
                stats_true = airfoil_statistics(pts_true)
                canon_gen = canonicalize_airfoil_loop(pts_gen)
                canon_true = canonicalize_airfoil_loop(pts_true)

                if stats_gen is not None:
                    contour_ok += 1
                    geom_gen_list.append(stats_gen)
                if stats_true is not None:
                    geom_true_list.append(stats_true)
                if canon_gen is not None and canon_true is not None and canon_gen.shape == canon_true.shape:
                    diff = canon_gen - canon_true
                    xy_mse_sum += float(np.mean(diff ** 2))
                    xy_mae_sum += float(np.mean(np.abs(diff)))
                    xy_pair_count += 1

                row = {
                    "sample_index": n_gen + i,
                    "aoa_true": float(alpha_true_np[i]),
                    "aoa_pred": float(alpha_final_np[i]),
                    "latent_l2": float(np.mean((gen_latent_np[i] - target_latent_np[i]) ** 2)),
                    "geom_gen_ok": stats_gen is not None,
                    "geom_true_ok": stats_true is not None,
                    "contour_extraction_ok": stats_gen is not None,
                }
                row.update({f"gen_strip_{k}": v for k, v in strip_value_stats(gen_strip_np[i]).items()})
                row.update({f"true_strip_{k}": v for k, v in strip_value_stats(true_strip_np[i]).items()})
                if stats_gen is not None:
                    row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
                if stats_true is not None:
                    row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
                rows.append(row)
            n_gen += bs

    if n_gen == 0 or strip_numel is None or latent_numel is None:
        raise RuntimeError("No samples evaluated in strip latent Block A.")

    num_strip_values = n_gen * strip_numel
    alpha_true_all = np.concatenate(all_alpha_true, axis=0)
    alpha_pred_all = np.concatenate(all_alpha_pred, axis=0)
    alpha_corr = float(np.corrcoef(alpha_true_all, alpha_pred_all)[0, 1]) if n_gen > 1 else float("nan")

    metrics = {
        "generated_samples": int(n_gen),
        "strip_mse": float(strip_mse_sum / num_strip_values),
        "strip_mae": float(strip_mae_sum / num_strip_values),
        "xy_mse": float(xy_mse_sum / xy_pair_count) if xy_pair_count > 0 else float("nan"),
        "xy_mae": float(xy_mae_sum / xy_pair_count) if xy_pair_count > 0 else float("nan"),
        "xy_rmse": float((xy_mse_sum / xy_pair_count) ** 0.5) if xy_pair_count > 0 else float("nan"),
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
    print(
        "\\nStrip-SDF AoA diagnostics: "
        f"true mean={metrics['aoa_true_mean']:.3f}, true std={metrics['aoa_true_std']:.3f}, "
        f"pred mean={metrics['aoa_pred_mean']:.3f}, pred std={metrics['aoa_pred_std']:.3f}, "
        f"bias={metrics['aoa_bias']:.3f}, corr={metrics['aoa_corr']:.3f}"
    )
    return metrics, pd.DataFrame(rows)
