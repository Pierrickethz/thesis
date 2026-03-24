import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from metrics.model_a_metrics import airfoil_statistics, mean_stat, sdf_value_stats


def test_evaluation_latent(unet, sampler, sdf_model, test_loader, device: str, T: int, alpha_stats: dict):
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
            c_batch_norm = c_batch.clone()
            c_batch_norm[:, 3:4] = (c_batch_norm[:, 3:4] - alpha_stats["mean"]) / alpha_stats["std"]

            x0_cond = sdf_model.encode_sdf(init_sdf_batch)
            x_0 = sdf_model.encode_sdf(target_sdf_batch)
            alpha_0 = c_batch_norm[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch_norm, x0_cond, t)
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


def evaluate_block_a_latent(unet, sampler, sdf_model, test_loader, device: str, spec, sdf_to_airfoil_points_xy, alpha_stats: dict):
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
    latent_dim = None
    all_alpha_true = []
    all_alpha_pred = []

    with torch.no_grad():
        for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            c_batch_norm = c_batch.clone()
            c_batch_norm[:, 3:4] = (c_batch_norm[:, 3:4] - alpha_stats["mean"]) / alpha_stats["std"]

            x0_cond = sdf_model.encode_sdf(init_sdf_batch)
            target_latent = sdf_model.encode_sdf(target_sdf_batch)
            alpha_true = c_batch[:, 3:4]

            gen_latent, alpha_final = sampler.sample(
                model=unet,
                x0_cond=x0_cond,
                c=c_batch_norm,
            )
            alpha_final = alpha_final * alpha_stats["std"] + alpha_stats["mean"]
            gen_sdf, _, _ = sdf_model.decode_z(gen_latent)

            bs = c_batch.shape[0]
            if sdf_numel is None:
                sdf_numel = int(target_sdf_batch[0].numel())
            if latent_dim is None:
                latent_dim = int(target_latent.shape[1])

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
                    gen_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=10,
                    upsample_factor=8,
                    return_all_contours=False,
                )
                pts_true = sdf_to_airfoil_points_xy(
                    true_sdf_np[i],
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

    if n_gen == 0 or sdf_numel is None:
        raise RuntimeError("No samples evaluated in latent Block A.")

    num_sdf_values = n_gen * sdf_numel
    alpha_true_all = np.concatenate(all_alpha_true, axis=0)
    alpha_pred_all = np.concatenate(all_alpha_pred, axis=0)
    alpha_corr = float(np.corrcoef(alpha_true_all, alpha_pred_all)[0, 1]) if n_gen > 1 else float("nan")
    metrics = {
        "generated_samples": int(n_gen),
        "sdf_mse": float(sdf_mse_sum / num_sdf_values),
        "sdf_mae": float(sdf_mae_sum / num_sdf_values),
        "latent_mse": float(latent_mse_sum / (n_gen * latent_dim)),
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
        "\nModel A New AoA diagnostics: "
        f"true mean={metrics['aoa_true_mean']:.3f}, true std={metrics['aoa_true_std']:.3f}, "
        f"pred mean={metrics['aoa_pred_mean']:.3f}, pred std={metrics['aoa_pred_std']:.3f}, "
        f"bias={metrics['aoa_bias']:.3f}, corr={metrics['aoa_corr']:.3f}"
    )
    return metrics, pd.DataFrame(rows)
