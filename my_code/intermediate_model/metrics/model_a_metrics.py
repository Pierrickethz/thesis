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
    rows = []
    sdf_numel = None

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
                    geom_gen_list.append(stats_gen)
                if stats_true is not None:
                    geom_true_list.append(stats_true)

                row = {
                    'sample_index': n_gen + i,
                    'aoa_true': float(alpha_true_np[i]),
                    'aoa_pred': float(alpha_final_np[i]),
                    'geom_gen_ok': stats_gen is not None,
                    'geom_true_ok': stats_true is not None,
                }
                if stats_gen is not None:
                    row.update({f'gen_{k}': float(v) for k, v in stats_gen.items()})
                if stats_true is not None:
                    row.update({f'true_{k}': float(v) for k, v in stats_true.items()})
                rows.append(row)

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

    return block_a_metrics, pd.DataFrame(rows)
