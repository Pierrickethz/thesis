import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def clamp_sdf_tensor(x: torch.Tensor, clamp: float) -> torch.Tensor:
    return torch.clamp(x, -clamp, clamp)


def normalize_delta01(x: torch.Tensor, delta_clamp: float) -> torch.Tensor:
    return torch.clamp(x / delta_clamp, -1.0, 1.0)


def denormalize_delta01(x_norm: torch.Tensor, delta_clamp: float) -> torch.Tensor:
    return torch.clamp(x_norm, -1.0, 1.0) * delta_clamp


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


def test_evaluation(unet, sampler, test_loader, device: str, T: int, delta_clamp: float, sdf_clamp: float):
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

            x_0 = normalize_delta01(
                clamp_sdf_tensor(target_sdf_batch - init_sdf_batch, clamp=delta_clamp),
                delta_clamp=delta_clamp,
            )
            x0_cond = init_sdf_batch
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            # x_0-prediction: head output is x_0_pred, target is x_0 (not the injected noise).
            # alpha branch is still trained as noise-prediction; target stays alpha_noise.
            x0_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_0,
                x_noise_pred=x0_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )

            test_total += total_loss.item() * bs
            test_x += loss_x.item() * bs
            test_alpha += loss_alpha.item() * bs
            n_test += bs

    return {
        'test_total_loss': test_total / n_test,  # weighted total: x_0 MSE on delta + noise MSE on alpha
        'test_sdf_x0_loss': test_x / n_test,     # MSE between predicted x_0 (normalized delta) and target x_0
        'test_aoa_noise_loss': test_alpha / n_test,  # alpha branch still uses noise-prediction
        'n_test': int(n_test),
    }


def evaluate_block_a(unet, sampler, test_loader, device: str, spec, sdf_to_airfoil_points_xy, delta_clamp: float, guidance_scale: float = 1.0):
    unet.eval()

    sdf_mse_sum = 0.0
    sdf_mae_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    xy_pair_count = 0
    delta_mse_sum = 0.0
    delta_cosine_sum = 0.0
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
            target_delta = clamp_sdf_tensor(target_sdf_batch - init_sdf_batch, clamp=delta_clamp)
            # Reverse diffusion predicts delta_sdf; compose final SDF afterward.
            gen_delta_norm, alpha_final = sampler.sample(
                model=unet,
                x0_cond=x0_cond,
                c=c_batch,
                guidance_scale=guidance_scale,
            )
            gen_delta = denormalize_delta01(gen_delta_norm, delta_clamp=delta_clamp)
            gen_sdf = clamp_sdf_tensor(init_sdf_batch + gen_delta, clamp=float(spec.clamp))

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
            gen_delta_np = gen_delta.detach().cpu().numpy()
            true_delta_np = target_delta.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()

            if np.all(np.abs(true_sdf_np) < 1e-8):
                raise RuntimeError(
                    "Target SDF batch is identically zero. This indicates a broken or stale SDF cache, not a model failure."
                )

            #convert sdf back to its original form 
            for i in range(bs):
                #first the generated one
                pts_gen = sdf_to_airfoil_points_xy(
                    gen_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=True,
                )
                #now the true one (copy)
                pts_true = sdf_to_airfoil_points_xy(
                    true_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=True,
                )
                #calculate the airfoils_statistics
                stats_gen = airfoil_statistics(pts_gen)
                stats_true = airfoil_statistics(pts_true)
                canon_gen = canonicalize_airfoil_loop(pts_gen)
                canon_true = canonicalize_airfoil_loop(pts_true)
                pts_init = sdf_to_airfoil_points_xy(
                    init_sdf_batch[i].detach().cpu().numpy(),
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=True,
                )
                canon_init = canonicalize_airfoil_loop(pts_init)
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
                    'sample_index': n_gen + i,
                    'aoa_true': float(alpha_true_np[i]),
                    'aoa_pred': float(alpha_final_np[i]),
                    'geom_gen_ok': stats_gen is not None,
                    'geom_true_ok': stats_true is not None,
                    'contour_extraction_ok': stats_gen is not None,
                }

                row['sdf_dist_gen_to_init'] = float(np.mean((gen_sdf_np[i] - init_sdf_batch[i].detach().cpu().numpy()) ** 2))
                row['sdf_dist_gen_to_target'] = float(np.mean((gen_sdf_np[i] - true_sdf_np[i]) ** 2))
                row['delta_mse'] = float(np.mean((gen_delta_np[i] - true_delta_np[i]) ** 2))
                row['delta_pred_norm'] = float(np.sqrt(np.mean(gen_delta_np[i] ** 2)))
                row['delta_true_norm'] = float(np.sqrt(np.mean(true_delta_np[i] ** 2)))
                flat_pred = gen_delta_np[i].reshape(-1)
                flat_true = true_delta_np[i].reshape(-1)
                denom = float(np.linalg.norm(flat_pred) * np.linalg.norm(flat_true))
                row['delta_cosine'] = float(np.dot(flat_pred, flat_true) / max(denom, 1e-12))
                row['gen_stays_closer_to_init_in_sdf'] = bool(row['sdf_dist_gen_to_init'] < row['sdf_dist_gen_to_target'])
                delta_mse_sum += row['delta_mse']
                delta_cosine_sum += row['delta_cosine']

                if canon_gen is not None and canon_true is not None and canon_init is not None and canon_gen.shape == canon_true.shape == canon_init.shape:
                    row['xy_dist_gen_to_init'] = float(np.mean((canon_gen - canon_init) ** 2))
                    row['xy_dist_gen_to_target'] = float(np.mean((canon_gen - canon_true) ** 2))
                    row['gen_stays_closer_to_init_in_xy'] = bool(row['xy_dist_gen_to_init'] < row['xy_dist_gen_to_target'])

                gen_sdf_stats = sdf_value_stats(gen_sdf_np[i])
                true_sdf_stats = sdf_value_stats(true_sdf_np[i])
                gen_delta_stats = sdf_value_stats(gen_delta_np[i])
                true_delta_stats = sdf_value_stats(true_delta_np[i])
                row.update({f'gen_sdf_{k}': v for k, v in gen_sdf_stats.items()})
                row.update({f'true_sdf_{k}': v for k, v in true_sdf_stats.items()})
                row.update({f'gen_delta_{k}': v for k, v in gen_delta_stats.items()})
                row.update({f'true_delta_{k}': v for k, v in true_delta_stats.items()})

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

    # Active / near-zero split: separate metrics for pairs where the true delta is
    # non-trivial (active) vs already-converged (near-zero). Threshold on delta_true_norm
    # (RMS of true delta in raw SDF units) — values near 1e-3 separate the two groups well.
    ACTIVE_DELTA_THRESHOLD = 1e-3
    active_rows = [r for r in rows if r.get("delta_true_norm", 0.0) > ACTIVE_DELTA_THRESHOLD]
    nearzero_rows = [r for r in rows if r.get("delta_true_norm", 0.0) <= ACTIVE_DELTA_THRESHOLD]

    def _mean_xy_mse(rlist):
        vals = [r["xy_dist_gen_to_target"] for r in rlist if "xy_dist_gen_to_target" in r]
        return float(np.mean(vals)) if vals else float("nan")

    def _closer_to_init_frac(rlist):
        flags = [r.get("gen_stays_closer_to_init_in_sdf", False) for r in rlist]
        return float(sum(flags) / max(len(flags), 1))

    xy_mse_active = _mean_xy_mse(active_rows)
    xy_mse_nearzero = _mean_xy_mse(nearzero_rows)

    num_sdf_values = n_gen * sdf_numel
    block_a_metrics = {
        'generated_samples': int(n_gen),
        'metric_definition': 'delta_sdf diffusion composed back to final sdf',
        'sdf_mse': float(sdf_mse_sum / num_sdf_values),
        'sdf_mae': float(sdf_mae_sum / num_sdf_values),
        'xy_mse': float(xy_mse_sum / xy_pair_count) if xy_pair_count > 0 else float('nan'),
        'xy_mae': float(xy_mae_sum / xy_pair_count) if xy_pair_count > 0 else float('nan'),
        'xy_rmse': float((xy_mse_sum / xy_pair_count) ** 0.5) if xy_pair_count > 0 else float('nan'),
        'delta_mse': float(delta_mse_sum / n_gen),
        'delta_cosine_mean': float(delta_cosine_sum / n_gen),
        'aoa_mae': float(aoa_mae_sum / n_gen),
        'aoa_rmse': float((aoa_rmse_sum / n_gen) ** 0.5),
        'contour_extraction_success_rate': float(contour_ok / n_gen),
        'n_active_pairs': len(active_rows),
        'n_nearzero_pairs': len(nearzero_rows),
        'xy_mse_active': xy_mse_active,
        'xy_mse_nearzero': xy_mse_nearzero,
        'xy_rmse_active': float(xy_mse_active ** 0.5) if np.isfinite(xy_mse_active) else float('nan'),
        'xy_rmse_nearzero': float(xy_mse_nearzero ** 0.5) if np.isfinite(xy_mse_nearzero) else float('nan'),
        'closer_to_init_frac_active': _closer_to_init_frac(active_rows),
        'closer_to_init_frac_nearzero': _closer_to_init_frac(nearzero_rows),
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
        # Quick aggregate health-check across the per-sample rows. If `pred_over_true_ratio`
        # is near 0 or `closer_to_init_count` == n_rows, the model produced trivial output.
        n_rows = len(rows)
        pred_norms = np.array([r["delta_pred_norm"] for r in rows], dtype=np.float64)
        true_norms = np.array([r["delta_true_norm"] for r in rows], dtype=np.float64)
        ratio = pred_norms / np.maximum(true_norms, 1e-12)
        closer_init_count = int(sum(bool(r.get("gen_stays_closer_to_init_in_sdf", False)) for r in rows))
        print(
            "\nModel_B_SDF_onestep aggregate diagnostic (across "
            f"{n_rows} test pairs): "
            f"mean(delta_pred/delta_true)={float(ratio.mean()):.4f}, "
            f"median={float(np.median(ratio)):.4f}, "
            f"closer_to_init={closer_init_count}/{n_rows} "
            f"({closer_init_count / max(n_rows,1) * 100:.1f}%)."
        )
        if float(ratio.mean()) < 0.2:
            print(
                "  ⚠ The mean predicted-to-true magnitude ratio is below 20%. The model is "
                "predicting essentially zero everywhere — most likely a DELTA_CLAMP / loss "
                "weighting / parameterization issue rather than a learning issue."
            )

        print(
            f"\n  Active/near-zero split (threshold delta_true_norm > {ACTIVE_DELTA_THRESHOLD:.0e}):\n"
            f"    n_active={len(active_rows)},   xy_rmse_active={block_a_metrics['xy_rmse_active']:.4e},"
            f"  closer_to_init={_closer_to_init_frac(active_rows)*100:.1f}%\n"
            f"    n_nearzero={len(nearzero_rows)}, xy_rmse_nearzero={block_a_metrics['xy_rmse_nearzero']:.4e},"
            f"  closer_to_init={_closer_to_init_frac(nearzero_rows)*100:.1f}%"
        )

        print("\nModel A SDF diagnostics (first generated samples):")
        for row in diagnostic_rows:
            print(
                "sample={sample} "
                "gen[min={gmin:.4f}, max={gmax:.4f}, mean={gmean:.4f}, neg={gneg:.3f}, near0={gzero:.3f}] "
                "true[min={tmin:.4f}, max={tmax:.4f}, mean={tmean:.4f}, neg={tneg:.3f}, near0={tzero:.3f}] "
                "d_sdf(init)={dinit:.6e} d_sdf(target)={dtgt:.6e} "
                "delta_pred={dpred:.6e} delta_true={dtrue:.6e} "
                "delta_mse={dmse:.6e} delta_cos={dcos:.6f}".format(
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
                    dinit=row['sdf_dist_gen_to_init'],
                    dtgt=row['sdf_dist_gen_to_target'],
                    dpred=row['delta_pred_norm'],
                    dtrue=row['delta_true_norm'],
                    dmse=row['delta_mse'],
                    dcos=row['delta_cosine'],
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
            x0_cond = sdf_model.encode_sdf(init_sdf_batch)
            x_0 = sdf_model.encode_sdf(target_sdf_batch)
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
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    xy_pair_count = 0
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
            x0_cond = sdf_model.encode_sdf(init_sdf_batch)
            target_latent = sdf_model.encode_sdf(target_sdf_batch)
            alpha_true = c_batch[:, 3:4]

            gen_latent, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_batch)
            gen_sdf, _, _ = sdf_model.decode_z(gen_latent)

            bs = c_batch.shape[0]
            if sdf_numel is None:
                sdf_numel = int(target_sdf_batch[0].numel())
            if latent_numel is None:
                latent_numel = int(target_latent[0].numel())

            sdf_mse_sum += F.mse_loss(gen_sdf, target_sdf_batch, reduction="sum").item()
            sdf_mae_sum += F.l1_loss(gen_sdf, target_sdf_batch, reduction="sum").item()
            latent_mse_sum += F.mse_loss(gen_latent, target_latent, reduction="sum").item()
            aoa_mae_sum += F.l1_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()
            aoa_rmse_sum += F.mse_loss(alpha_final.view(bs, 1), alpha_true, reduction="sum").item()

            gen_sdf_np = gen_sdf.detach().cpu().numpy()
            true_sdf_np = target_sdf_batch.detach().cpu().numpy()
            gen_latent_np = gen_latent.detach().cpu().numpy()
            target_latent_np = target_latent.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()
            all_alpha_true.append(alpha_true_np.copy())
            all_alpha_pred.append(alpha_final_np.copy())

            for i in range(bs):
                pts_gen = sdf_to_airfoil_points_xy(
                    gen_sdf_np[i], spec=spec, level=0.0, min_points=10, upsample_factor=8, return_all_contours=True
                )
                pts_true = sdf_to_airfoil_points_xy(
                    true_sdf_np[i], spec=spec, level=0.0, min_points=10, upsample_factor=8, return_all_contours=True
                )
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
        "\nModel A Spatial AoA diagnostics: "
        f"true mean={metrics['aoa_true_mean']:.3f}, true std={metrics['aoa_true_std']:.3f}, "
        f"pred mean={metrics['aoa_pred_mean']:.3f}, pred std={metrics['aoa_pred_std']:.3f}, "
        f"bias={metrics['aoa_bias']:.3f}, corr={metrics['aoa_corr']:.3f}"
    )
    return metrics, pd.DataFrame(rows)
