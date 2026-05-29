import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def _safe_corrcoef_flat(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0:
        return float("nan")
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _normalize_latent_channels(sdf_model, latent: torch.Tensor) -> torch.Tensor:
    mean = getattr(sdf_model, "latent_channel_mean", None)
    std = getattr(sdf_model, "latent_channel_std", None)
    if mean is None or std is None:
        return latent
    return (latent - mean.to(latent.device, latent.dtype)) / std.to(latent.device, latent.dtype)


def _denormalize_latent_channels(sdf_model, latent: torch.Tensor) -> torch.Tensor:
    mean = getattr(sdf_model, "latent_channel_mean", None)
    std = getattr(sdf_model, "latent_channel_std", None)
    if mean is None or std is None:
        return latent
    return latent * std.to(latent.device, latent.dtype) + mean.to(latent.device, latent.dtype)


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

    max_thickness = float(np.max(thickness))
    mean_thickness = float(np.mean(thickness))
    x_max_thickness = float(x[np.argmax(thickness)])

    max_camber_abs = float(np.max(np.abs(camber)))
    mean_camber = float(np.mean(camber))
    x_max_camber_abs = float(x[np.argmax(np.abs(camber))])

    le_mask = x <= le_x_threshold
    if np.sum(le_mask) >= 3:
        le_thickness_mean = float(np.mean(thickness[le_mask]))
        le_thickness_max = float(np.max(thickness[le_mask]))
        le_camber_mean = float(np.mean(camber[le_mask]))
    else:
        le_thickness_mean = np.nan
        le_thickness_max = np.nan
        le_camber_mean = np.nan

    return {
        'max_thickness': max_thickness,
        'mean_thickness': mean_thickness,
        'x_max_thickness': x_max_thickness,
        'max_camber_abs': max_camber_abs,
        'mean_camber': mean_camber,
        'x_max_camber_abs': x_max_camber_abs,
        'le_thickness_mean': le_thickness_mean,
        'le_thickness_max': le_thickness_max,
        'le_camber_mean': le_camber_mean,
    }


def mean_stat(dict_list, key):
    vals = [d[key] for d in dict_list if key in d and np.isfinite(d[key])]
    if len(vals) == 0:
        return float('nan')
    return float(np.mean(vals))


def sdf_value_stats(sdf_np: np.ndarray):
    sdf_np = np.asarray(sdf_np, dtype=np.float32)
    return {
        "min": float(np.min(sdf_np)),
        "max": float(np.max(sdf_np)),
        "mean": float(np.mean(sdf_np)),
        "frac_neg": float(np.mean(sdf_np < 0.0)),
        "frac_pos": float(np.mean(sdf_np > 0.0)),
        "frac_near_zero_1e-2": float(np.mean(np.abs(sdf_np) < 1e-2)),
    }


def test_evaluation(unet, sampler, test_loader, device: str, T: int):
    unet.eval()
    test_total = 0.0
    test_x = 0.0
    test_alpha = 0.0
    n_test = 0

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()

            x_0 = target_sdf_batch
            x0_cond = init_sdf_batch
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
        'test_total_loss': test_total / n_test, #weighted loss of the averaged predicted noise of sdf and AoA
        'test_sdf_noise_loss': test_x / n_test, #averaged predicted noise loss of the sdf
        'test_aoa_noise_loss': test_alpha / n_test,#average predicted noise of the Aoa
        'n_test': int(n_test),
    }


def evaluate_block_a(unet, sampler, test_loader, device: str, spec, sdf_to_airfoil_points_xy):
    unet.eval()

    sdf_mse_sum = 0.0
    sdf_mae_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    n_gen = 0

    geom_gen_list = []
    geom_true_list = []
    contour_ok = 0
    rows = []
    sdf_numel = None
    diagnostic_rows = []

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()

            x0_cond = init_sdf_batch
            alpha_true = c_batch[:, 3:4]

            #reverse diffusion construct gen_sdf and return the AoA
            gen_sdf, alpha_final = sampler.sample(
                model=unet,
                x0_cond=x0_cond,
                c=c_batch,
            )

            bs = c_batch.shape[0]

            if sdf_numel is None:
                sdf_numel = int(target_sdf_batch[0].numel())

            sdf_mse_sum += F.mse_loss(gen_sdf, target_sdf_batch, reduction='sum').item()
            sdf_mae_sum += F.l1_loss(gen_sdf, target_sdf_batch, reduction='sum').item()
            aoa_mae_sum += F.l1_loss(alpha_final.view(bs, 1), alpha_true, reduction='sum').item()
            aoa_rmse_sum += F.mse_loss(alpha_final.view(bs, 1), alpha_true, reduction='sum').item()

            #testbatch to a numpy array
            gen_sdf_np = gen_sdf.detach().cpu().numpy()
            true_sdf_np = target_sdf_batch.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()

            #convert sdf back to its original form 
            for i in range(bs):
                #first the generated one
                pts_gen = sdf_to_airfoil_points_xy(
                    gen_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=False,
                )
                #now the true one (copy)
                pts_true = sdf_to_airfoil_points_xy(
                    true_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=False,
                )
                #calculate the airfoils_statistics
                stats_gen = airfoil_statistics(pts_gen)
                stats_true = airfoil_statistics(pts_true)
                if stats_gen is not None:
                    contour_ok += 1
                    geom_gen_list.append(stats_gen)
                if stats_true is not None:
                    geom_true_list.append(stats_true)

                row = {
                    'sample_index': n_gen + i,
                    'aoa_true': float(alpha_true_np[i]),
                    'aoa_pred': float(alpha_final_np[i]),
                    'geom_gen_ok': stats_gen is not None,
                    'geom_true_ok': stats_true is not None,
                    'contour_extraction_ok': stats_gen is not None,
                }

                gen_sdf_stats = sdf_value_stats(gen_sdf_np[i])
                true_sdf_stats = sdf_value_stats(true_sdf_np[i])
                row.update({f'gen_sdf_{k}': v for k, v in gen_sdf_stats.items()})
                row.update({f'true_sdf_{k}': v for k, v in true_sdf_stats.items()})

                if stats_gen is not None:
                    row.update({f'gen_{k}': float(v) for k, v in stats_gen.items()})
                if stats_true is not None:
                    row.update({f'true_{k}': float(v) for k, v in stats_true.items()})
                rows.append(row)
                if len(diagnostic_rows) < 5:
                    diagnostic_rows.append(row)

            n_gen += bs

    if n_gen == 0 or sdf_numel is None:
        raise RuntimeError('No samples evaluated in Block A.')

    num_sdf_values = n_gen * sdf_numel
    block_a_metrics = {
        'generated_samples': int(n_gen),
        'sdf_mse': float(sdf_mse_sum / num_sdf_values),
        'sdf_mae': float(sdf_mae_sum / num_sdf_values),
        'aoa_mae': float(aoa_mae_sum / n_gen),
        'aoa_rmse': float((aoa_rmse_sum / n_gen) ** 0.5),
        'contour_extraction_success_rate': float(contour_ok / n_gen),
        'airfoil_statistics_generated_vs_true': {
            'max_thickness_generated': mean_stat(geom_gen_list, 'max_thickness'),
            'max_thickness_true': mean_stat(geom_true_list, 'max_thickness'),
            'mean_thickness_generated': mean_stat(geom_gen_list, 'mean_thickness'),
            'mean_thickness_true': mean_stat(geom_true_list, 'mean_thickness'),
            'x_max_thickness_generated': mean_stat(geom_gen_list, 'x_max_thickness'),
            'x_max_thickness_true': mean_stat(geom_true_list, 'x_max_thickness'),
            'max_camber_abs_generated': mean_stat(geom_gen_list, 'max_camber_abs'),
            'max_camber_abs_true': mean_stat(geom_true_list, 'max_camber_abs'),
            'mean_camber_generated': mean_stat(geom_gen_list, 'mean_camber'),
            'mean_camber_true': mean_stat(geom_true_list, 'mean_camber'),
            'x_max_camber_abs_generated': mean_stat(geom_gen_list, 'x_max_camber_abs'),
            'x_max_camber_abs_true': mean_stat(geom_true_list, 'x_max_camber_abs'),
            'le_thickness_mean_generated': mean_stat(geom_gen_list, 'le_thickness_mean'),
            'le_thickness_mean_true': mean_stat(geom_true_list, 'le_thickness_mean'),
            'le_thickness_max_generated': mean_stat(geom_gen_list, 'le_thickness_max'),
            'le_thickness_max_true': mean_stat(geom_true_list, 'le_thickness_max'),
            'le_camber_mean_generated': mean_stat(geom_gen_list, 'le_camber_mean'),
            'le_camber_mean_true': mean_stat(geom_true_list, 'le_camber_mean'),
        },
    }

    if diagnostic_rows:
        print("\nModel A SDF diagnostics (first generated samples):")
        for row in diagnostic_rows:
            print(
                "sample={sample} "
                "gen[min={gmin:.4f}, max={gmax:.4f}, mean={gmean:.4f}, neg={gneg:.3f}, near0={gzero:.3f}] "
                "true[min={tmin:.4f}, max={tmax:.4f}, mean={tmean:.4f}, neg={tneg:.3f}, near0={tzero:.3f}]".format(
                    sample=row['sample_index'],
                    gmin=row['gen_sdf_min'],
                    gmax=row['gen_sdf_max'],
                    gmean=row['gen_sdf_mean'],
                    gneg=row['gen_sdf_frac_neg'],
                    gzero=row['gen_sdf_frac_near_zero_1e-2'],
                    tmin=row['true_sdf_min'],
                    tmax=row['true_sdf_max'],
                    tmean=row['true_sdf_mean'],
                    tneg=row['true_sdf_frac_neg'],
                    tzero=row['true_sdf_frac_near_zero_1e-2'],
                )
            )

    return block_a_metrics, pd.DataFrame(rows)


def test_evaluation_latent_new(unet, sampler, sdf_model, test_loader, device: str, T: int):
    unet.eval()
    sdf_model.eval()
    test_total = 0.0
    test_x = 0.0
    test_alpha = 0.0
    n_test = 0

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            x0_cond = _normalize_latent_channels(sdf_model, sdf_model.encode_sdf(init_sdf_batch))
            x_0 = _normalize_latent_channels(sdf_model, sdf_model.encode_sdf(target_sdf_batch))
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


def evaluate_block_a_latent_new(unet, sampler, sdf_model, test_loader, device: str, spec, sdf_to_airfoil_points_xy):
    unet.eval()
    sdf_model.eval()

    sdf_mse_sum = 0.0
    sdf_mae_sum = 0.0
    latent_mse_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    n_gen = 0

    geom_gen_list = []
    geom_true_list = []
    contour_ok = 0
    rows = []
    sdf_numel = None
    latent_numel = None
    all_alpha_true = []
    all_alpha_pred = []

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            x0_cond_raw = sdf_model.encode_sdf(init_sdf_batch)
            target_latent_raw = sdf_model.encode_sdf(target_sdf_batch)
            x0_cond = _normalize_latent_channels(sdf_model, x0_cond_raw)
            target_latent = _normalize_latent_channels(sdf_model, target_latent_raw)
            alpha_true = c_batch[:, 3:4]

            gen_latent, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_batch)
            gen_latent_denorm = _denormalize_latent_channels(sdf_model, gen_latent)
            gen_sdf, _, _ = sdf_model.decode_z(gen_latent_denorm)

            bs = c_batch.shape[0]
            if sdf_numel is None:
                sdf_numel = int(target_sdf_batch[0].numel())
            if latent_numel is None:
                latent_numel = int(target_latent[0].numel())

            sdf_mse_sum += F.mse_loss(gen_sdf, target_sdf_batch, reduction="sum").item()
            sdf_mae_sum += F.l1_loss(gen_sdf, target_sdf_batch, reduction="sum").item()
            latent_mse_sum += F.mse_loss(gen_latent_denorm, target_latent_raw, reduction="sum").item()
            aoa_mae_sum += F.l1_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()
            aoa_rmse_sum += F.mse_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()

            gen_sdf_np = gen_sdf.detach().cpu().numpy()
            true_sdf_np = target_sdf_batch.detach().cpu().numpy()
            gen_latent_np = gen_latent_denorm.detach().cpu().numpy()
            target_latent_np = target_latent_raw.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()
            all_alpha_true.append(alpha_true_np.copy())
            all_alpha_pred.append(alpha_final_np.copy())

            for i in range(bs):
                pts_gen = sdf_to_airfoil_points_xy(gen_sdf_np[i], spec=spec, level=0.0, min_points=10, upsample_factor=8)
                pts_true = sdf_to_airfoil_points_xy(true_sdf_np[i], spec=spec, level=0.0, min_points=10, upsample_factor=8)
                stats_gen = airfoil_statistics(pts_gen)
                stats_true = airfoil_statistics(pts_true)

                if stats_gen is not None:
                    contour_ok += 1
                    geom_gen_list.append(stats_gen)
                if stats_true is not None:
                    geom_true_list.append(stats_true)

                row = {
                    "sample_index": n_gen + i,
                    "aoa_true": float(alpha_true_np[i]),
                    "aoa_pred": float(alpha_final_np[i]),
                    "latent_l2": float(np.mean((gen_latent_np[i] - target_latent_np[i]) ** 2)),
                    "geom_gen_ok": stats_gen is not None,
                    "geom_true_ok": stats_true is not None,
                    "contour_extraction_ok": stats_gen is not None,
                }
                row.update({f"gen_sdf_{k}": v for k, v in sdf_value_stats(gen_sdf_np[i]).items()})
                row.update({f"true_sdf_{k}": v for k, v in sdf_value_stats(true_sdf_np[i]).items()})
                if stats_gen is not None:
                    row.update({f"gen_{k}": float(v) for k, v in stats_gen.items()})
                if stats_true is not None:
                    row.update({f"true_{k}": float(v) for k, v in stats_true.items()})
                rows.append(row)

            n_gen += bs

    if n_gen == 0 or sdf_numel is None or latent_numel is None:
        raise RuntimeError("No samples evaluated in latent Block A new.")

    num_sdf_values = n_gen * sdf_numel
    alpha_true_all = np.concatenate(all_alpha_true, axis=0)
    alpha_pred_all = np.concatenate(all_alpha_pred, axis=0)
    alpha_corr = float(np.corrcoef(alpha_true_all, alpha_pred_all)[0, 1]) if n_gen > 1 else float("nan")
    metrics = {
        "generated_samples": int(n_gen),
        "sdf_mse": float(sdf_mse_sum / num_sdf_values),
        "sdf_mae": float(sdf_mae_sum / num_sdf_values),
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
        "\nModel A Spatial AoA diagnostics: "
        f"true mean={metrics['aoa_true_mean']:.3f}, true std={metrics['aoa_true_std']:.3f}, "
        f"pred mean={metrics['aoa_pred_mean']:.3f}, pred std={metrics['aoa_pred_std']:.3f}, "
        f"bias={metrics['aoa_bias']:.3f}, corr={metrics['aoa_corr']:.3f}"
    )
    return metrics, pd.DataFrame(rows)


def latent_debug_diagnostics(unet, sampler, sdf_model, test_loader, device: str, T: int, max_samples: int = 64):
    unet.eval()
    sdf_model.eval()

    x0_chunks = []
    xt_chunks = []
    init_chunks = []
    final_chunks = []
    target_chunks = []
    target_sdf_chunks = []
    sample_count = 0

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()

            init_latent = _normalize_latent_channels(sdf_model, sdf_model.encode_sdf(init_sdf_batch))
            target_latent = _normalize_latent_channels(sdf_model, sdf_model.encode_sdf(target_sdf_batch))

            bs = min(int(c_batch.shape[0]), max_samples - sample_count)
            if bs <= 0:
                break

            init_latent = init_latent[:bs]
            target_latent = target_latent[:bs]
            c_batch = c_batch[:bs]
            alpha_0 = c_batch[:, 3:4]
            t = torch.full((bs,), max(0, T - 1), device=device, dtype=torch.long)

            x_t, _ = sampler.schedule_x.forward_diffusion_sample(target_latent, t)
            alpha_t, _ = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_t = alpha_t.view(bs, 1)

            final_latent, _ = sampler.sample(model=unet, x0_cond=init_latent, c=c_batch)

            x0_chunks.append(target_latent.detach().cpu())
            xt_chunks.append(x_t.detach().cpu())
            init_chunks.append(init_latent.detach().cpu())
            final_chunks.append(final_latent.detach().cpu())
            target_chunks.append(target_latent.detach().cpu())
            target_sdf_chunks.append(target_sdf_batch[:bs].detach().cpu())
            sample_count += bs

            if sample_count >= max_samples:
                break

    if sample_count == 0:
        return {"n_debug_samples": 0}

    x0_all = torch.cat(x0_chunks, dim=0).numpy()
    xt_all = torch.cat(xt_chunks, dim=0).numpy()
    init_all = torch.cat(init_chunks, dim=0).numpy()
    final_all = torch.cat(final_chunks, dim=0).numpy()
    target_all = torch.cat(target_chunks, dim=0).numpy()
    target_sdf_all = torch.cat(target_sdf_chunks, dim=0)

    n_channels = int(target_all.shape[1])
    forward_channel_stats = []
    final_target_mse_per_channel = []
    final_init_mse_per_channel = []
    init_target_mse_per_channel = []
    forward_target_corr_per_channel = []
    forward_init_corr_per_channel = []
    init_target_corr_per_channel = []
    final_target_corr_per_channel = []
    final_init_corr_per_channel = []
    sdf_final_target_mse_per_channel = []
    sdf_init_target_mse_per_channel = []
    final_channel_stats = []
    target_channel_stats = []
    init_channel_stats = []

    for ch in range(n_channels):
        x0_ch = x0_all[:, ch]
        xt_ch = xt_all[:, ch]
        init_ch = init_all[:, ch]
        final_ch = final_all[:, ch]
        target_ch = target_all[:, ch]
        forward_channel_stats.append(
            {
                "channel": ch + 1,
                "target_mean": float(np.mean(x0_ch)),
                "target_std": float(np.std(x0_ch)),
                "forward_T_mean": float(np.mean(xt_ch)),
                "forward_T_std": float(np.std(xt_ch)),
                "forward_to_target_std_ratio": float(np.std(xt_ch) / max(np.std(x0_ch), 1e-8)),
            }
        )
        final_target_mse_per_channel.append(float(np.mean((final_ch - target_ch) ** 2)))
        final_init_mse_per_channel.append(float(np.mean((final_ch - init_ch) ** 2)))
        init_target_mse_per_channel.append(float(np.mean((init_ch - target_ch) ** 2)))
        forward_target_corr_per_channel.append(_safe_corrcoef_flat(xt_ch, target_ch))
        forward_init_corr_per_channel.append(_safe_corrcoef_flat(xt_ch, init_ch))
        init_target_corr_per_channel.append(_safe_corrcoef_flat(init_ch, target_ch))
        final_target_corr_per_channel.append(_safe_corrcoef_flat(final_ch, target_ch))
        final_init_corr_per_channel.append(_safe_corrcoef_flat(final_ch, init_ch))
        final_channel_stats.append(
            {
                "channel": ch + 1,
                "final_mean": float(np.mean(final_ch)),
                "final_std": float(np.std(final_ch)),
            }
        )
        target_channel_stats.append(
            {
                "channel": ch + 1,
                "target_mean": float(np.mean(target_ch)),
                "target_std": float(np.std(target_ch)),
            }
        )
        init_channel_stats.append(
            {
                "channel": ch + 1,
                "init_mean": float(np.mean(init_ch)),
                "init_std": float(np.std(init_ch)),
            }
        )

    with torch.no_grad():
        init_latent_t = torch.cat(init_chunks, dim=0).to(device=device, dtype=torch.float32)
        final_latent_t = torch.cat(final_chunks, dim=0).to(device=device, dtype=torch.float32)
        target_latent_t = torch.cat(target_chunks, dim=0).to(device=device, dtype=torch.float32)
        target_sdf_t = target_sdf_all.to(device=device, dtype=torch.float32)

        for ch in range(n_channels):
            hybrid_final = target_latent_t.clone()
            hybrid_final[:, ch : ch + 1] = final_latent_t[:, ch : ch + 1]
            hybrid_init = target_latent_t.clone()
            hybrid_init[:, ch : ch + 1] = init_latent_t[:, ch : ch + 1]

            sdf_final_hybrid, _, _ = sdf_model.decode_z(_denormalize_latent_channels(sdf_model, hybrid_final))
            sdf_init_hybrid, _, _ = sdf_model.decode_z(_denormalize_latent_channels(sdf_model, hybrid_init))

            sdf_final_target_mse_per_channel.append(float(F.mse_loss(sdf_final_hybrid, target_sdf_t).item()))
            sdf_init_target_mse_per_channel.append(float(F.mse_loss(sdf_init_hybrid, target_sdf_t).item()))

    debug = {
        "n_debug_samples": int(sample_count),
        "t_debug": int(max(0, T - 1)),
        "forward_channel_stats": forward_channel_stats,
        "target_channel_stats": target_channel_stats,
        "init_channel_stats": init_channel_stats,
        "forward_target_corr_per_channel": forward_target_corr_per_channel,
        "forward_init_corr_per_channel": forward_init_corr_per_channel,
        "init_target_mse_per_channel": init_target_mse_per_channel,
        "init_target_corr_per_channel": init_target_corr_per_channel,
        "final_channel_stats": final_channel_stats,
        "final_target_mse_per_channel": final_target_mse_per_channel,
        "final_init_mse_per_channel": final_init_mse_per_channel,
        "final_target_corr_per_channel": final_target_corr_per_channel,
        "final_init_corr_per_channel": final_init_corr_per_channel,
        "sdf_final_target_mse_per_channel": sdf_final_target_mse_per_channel,
        "sdf_init_target_mse_per_channel": sdf_init_target_mse_per_channel,
        "mean_final_target_mse": float(np.mean(final_target_mse_per_channel)),
        "mean_final_init_mse": float(np.mean(final_init_mse_per_channel)),
        "mean_init_target_mse": float(np.mean(init_target_mse_per_channel)),
        "mean_sdf_final_target_mse": float(np.mean(sdf_final_target_mse_per_channel)),
        "mean_sdf_init_target_mse": float(np.mean(sdf_init_target_mse_per_channel)),
    }
    improvement_to_target_mse = [
        init_mse - final_mse
        for init_mse, final_mse in zip(init_target_mse_per_channel, final_target_mse_per_channel)
    ]
    improvement_to_target_corr = [
        final_corr - init_corr
        for init_corr, final_corr in zip(init_target_corr_per_channel, final_target_corr_per_channel)
    ]
    best_mse_idx = int(np.argmax(improvement_to_target_mse))
    worst_mse_idx = int(np.argmin(improvement_to_target_mse))
    debug["improvement_to_target_mse_per_channel"] = improvement_to_target_mse
    debug["improvement_to_target_corr_per_channel"] = improvement_to_target_corr
    debug["sdf_improvement_to_target_mse_per_channel"] = [
        init_mse - final_mse
        for init_mse, final_mse in zip(sdf_init_target_mse_per_channel, sdf_final_target_mse_per_channel)
    ]
    debug["best_target_mse_improvement_channel"] = best_mse_idx + 1
    debug["worst_target_mse_improvement_channel"] = worst_mse_idx + 1
    l1_x0 = x0_all[:, 0]
    l1_xt = xt_all[:, 0]
    l1_init = init_all[:, 0]
    l1_final = final_all[:, 0]
    l1_target = target_all[:, 0]
    debug["l1_debug"] = {
        "target_mean": float(np.mean(l1_target)),
        "target_std": float(np.std(l1_target)),
        "forward_T_mean": float(np.mean(l1_xt)),
        "forward_T_std": float(np.std(l1_xt)),
        "forward_target_corr": _safe_corrcoef_flat(l1_xt, l1_target),
        "forward_init_corr": _safe_corrcoef_flat(l1_xt, l1_init),
        "final_mean": float(np.mean(l1_final)),
        "final_std": float(np.std(l1_final)),
        "final_target_mse": float(np.mean((l1_final - l1_target) ** 2)),
        "final_init_mse": float(np.mean((l1_final - l1_init) ** 2)),
        "final_target_corr": _safe_corrcoef_flat(l1_final, l1_target),
        "final_init_corr": _safe_corrcoef_flat(l1_final, l1_init),
        "init_target_mse": float(np.mean((l1_init - l1_target) ** 2)),
        "target_row_means": np.mean(l1_target, axis=(0, 2)).astype(np.float32).tolist(),
        "forward_row_means": np.mean(l1_xt, axis=(0, 2)).astype(np.float32).tolist(),
        "init_row_means": np.mean(l1_init, axis=(0, 2)).astype(np.float32).tolist(),
        "final_row_means": np.mean(l1_final, axis=(0, 2)).astype(np.float32).tolist(),
        "target_row_stds": np.std(l1_target, axis=(0, 2)).astype(np.float32).tolist(),
        "forward_row_stds": np.std(l1_xt, axis=(0, 2)).astype(np.float32).tolist(),
        "final_row_stds": np.std(l1_final, axis=(0, 2)).astype(np.float32).tolist(),
    }
    print(
        "[DEBUG] forward@T std per channel = "
        + ", ".join(f"l{i+1}:{d['forward_T_std']:.3f}" for i, d in enumerate(forward_channel_stats))
    )
    print(
        "[DEBUG] forward@T corr(target) per channel = "
        + ", ".join(f"l{i+1}:{v:.3f}" for i, v in enumerate(forward_target_corr_per_channel))
    )
    print(
        "[DEBUG] forward@T corr(init) per channel = "
        + ", ".join(f"l{i+1}:{v:.3f}" for i, v in enumerate(forward_init_corr_per_channel))
    )
    print(
        "[DEBUG] forward@T std/target_std per channel = "
        + ", ".join(
            f"l{i+1}:{d['forward_to_target_std_ratio']:.3f}" for i, d in enumerate(forward_channel_stats)
        )
    )
    print(
        "[DEBUG] final-target mse per channel = "
        + ", ".join(f"l{i+1}:{v:.4f}" for i, v in enumerate(final_target_mse_per_channel))
    )
    print(
        "[DEBUG] final-init mse per channel = "
        + ", ".join(f"l{i+1}:{v:.4f}" for i, v in enumerate(final_init_mse_per_channel))
    )
    print(
        "[DEBUG] init-target mse per channel = "
        + ", ".join(f"l{i+1}:{v:.4f}" for i, v in enumerate(init_target_mse_per_channel))
    )
    print(
        "[DEBUG] final mean/std per channel = "
        + ", ".join(
            f"l{i+1}:({d['final_mean']:.3f},{d['final_std']:.3f})"
            for i, d in enumerate(final_channel_stats)
        )
    )
    print(
        "[DEBUG] final corr(target) per channel = "
        + ", ".join(f"l{i+1}:{v:.3f}" for i, v in enumerate(final_target_corr_per_channel))
    )
    print(
        "[DEBUG] final corr(init) per channel = "
        + ", ".join(f"l{i+1}:{v:.3f}" for i, v in enumerate(final_init_corr_per_channel))
    )
    print(
        "[DEBUG] init corr(target) per channel = "
        + ", ".join(f"l{i+1}:{v:.3f}" for i, v in enumerate(init_target_corr_per_channel))
    )
    print(
        "[DEBUG] target-mse improvement vs init per channel = "
        + ", ".join(f"l{i+1}:{v:.4f}" for i, v in enumerate(improvement_to_target_mse))
    )
    print(
        "[DEBUG] sdf final-target mse per channel = "
        + ", ".join(f"l{i+1}:{v:.6f}" for i, v in enumerate(sdf_final_target_mse_per_channel))
    )
    print(
        "[DEBUG] sdf init-target mse per channel = "
        + ", ".join(f"l{i+1}:{v:.6f}" for i, v in enumerate(sdf_init_target_mse_per_channel))
    )
    print(
        "[DEBUG] sdf target-mse improvement vs init per channel = "
        + ", ".join(
            f"l{i+1}:{v:.6f}" for i, v in enumerate(debug["sdf_improvement_to_target_mse_per_channel"])
        )
    )
    print(
        "[DEBUG] target-corr improvement vs init per channel = "
        + ", ".join(f"l{i+1}:{v:.3f}" for i, v in enumerate(improvement_to_target_corr))
    )
    print(
        f"[DEBUG] mean final-target mse={debug['mean_final_target_mse']:.4f} | "
        f"mean final-init mse={debug['mean_final_init_mse']:.4f} | "
        f"mean init-target mse={debug['mean_init_target_mse']:.4f} | "
        f"mean sdf final-target mse={debug['mean_sdf_final_target_mse']:.6f} | "
        f"mean sdf init-target mse={debug['mean_sdf_init_target_mse']:.6f}"
    )
    print(
        "[DEBUG] best/worst target-mse improvement channels = "
        f"best:l{debug['best_target_mse_improvement_channel']} "
        f"worst:l{debug['worst_target_mse_improvement_channel']}"
    )
    print(
        "[DEBUG][l1] "
        f"forward_corr_target={debug['l1_debug']['forward_target_corr']:.3f} "
        f"forward_corr_init={debug['l1_debug']['forward_init_corr']:.3f} "
        f"final_target_mse={debug['l1_debug']['final_target_mse']:.4f} "
        f"final_init_mse={debug['l1_debug']['final_init_mse']:.4f} "
        f"final_corr_target={debug['l1_debug']['final_target_corr']:.3f} "
        f"final_corr_init={debug['l1_debug']['final_init_corr']:.3f} "
        f"final_mean={debug['l1_debug']['final_mean']:.3f} "
        f"final_std={debug['l1_debug']['final_std']:.3f}"
    )
    print(
        "[DEBUG][l1 rows mean] "
        f"target={np.array2string(np.asarray(debug['l1_debug']['target_row_means']), precision=3)} "
        f"forward={np.array2string(np.asarray(debug['l1_debug']['forward_row_means']), precision=3)} "
        f"init={np.array2string(np.asarray(debug['l1_debug']['init_row_means']), precision=3)} "
        f"final={np.array2string(np.asarray(debug['l1_debug']['final_row_means']), precision=3)}"
    )
    print(
        "[DEBUG][l1 rows std] "
        f"target={np.array2string(np.asarray(debug['l1_debug']['target_row_stds']), precision=3)} "
        f"forward={np.array2string(np.asarray(debug['l1_debug']['forward_row_stds']), precision=3)} "
        f"final={np.array2string(np.asarray(debug['l1_debug']['final_row_stds']), precision=3)}"
    )
    return debug
