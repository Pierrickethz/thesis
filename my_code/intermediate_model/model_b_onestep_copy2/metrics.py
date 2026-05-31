from __future__ import annotations

from pathlib import Path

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


# ---------------------------------------------------------------------------
# Selected-case step metrics (hier, nicht in model.py, um zirkuläre Imports
# zu vermeiden: model als lokaler Import innerhalb der Funktion)
# ---------------------------------------------------------------------------

def collect_selected_case_step_metrics(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    csv_dir: Path,
    selected_specs,
):
    # Lokaler Import, da model.py seinerseits metrics.py importiert
    import model as _model

    _model.ensure_dir(csv_dir)
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)

    def _nanmean(rows_local, key):
        vals = [float(r[key]) for r in rows_local if key in r and np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    rows = []
    per_case = []
    for spec in selected_specs:
        case_num = int(spec["case_num"])
        case_rows = []
        for step_idx in spec["step_indices"]:
            pair_indices = np.where((pair_slice_curr == int(step_idx)) & (pair_case_nums == case_num))[0]
            if len(pair_indices) == 0:
                continue
            pair_idx = int(pair_indices[0])
            _model.set_seed(_model.SEED + case_num + int(step_idx))
            step_rows, _ = _model.evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device, [pair_idx])
            if not step_rows:
                continue
            row = dict(step_rows[0])
            row["requested_step_curr"] = int(step_idx)
            rows.append(row)
            case_rows.append(row)
        if case_rows:
            per_case.append(
                {
                    "case_num": case_num,
                    "step_indices": [int(r["step_curr"]) for r in case_rows],
                    "n_steps": int(len(case_rows)),
                    "xy_mse_mean": float(np.mean([r["xy_mse"] for r in case_rows])),
                    "xy_mae_mean": float(np.mean([r["xy_mae"] for r in case_rows])),
                    "latent_mse_mean": float(np.mean([r["latent_mse"] for r in case_rows])),
                    "delta_cosine_mean": float(np.mean([r["delta_cosine"] for r in case_rows])),
                    "aoa_abs_error_mean": float(np.mean([r["aoa_abs_error"] for r in case_rows])),
                    "shape_mse_mean": _nanmean(case_rows, "shape_mse"),
                    "shape_mae_mean": _nanmean(case_rows, "shape_mae"),
                    "gen_max_thickness_mean": _nanmean(case_rows, "gen_max_thickness"),
                    "true_max_thickness_mean": _nanmean(case_rows, "true_max_thickness"),
                    "gen_mean_thickness_mean": _nanmean(case_rows, "gen_mean_thickness"),
                    "true_mean_thickness_mean": _nanmean(case_rows, "true_mean_thickness"),
                    "gen_x_max_thickness_mean": _nanmean(case_rows, "gen_x_max_thickness"),
                    "true_x_max_thickness_mean": _nanmean(case_rows, "true_x_max_thickness"),
                    "gen_max_camber_abs_mean": _nanmean(case_rows, "gen_max_camber_abs"),
                    "true_max_camber_abs_mean": _nanmean(case_rows, "true_max_camber_abs"),
                    "gen_mean_camber_mean": _nanmean(case_rows, "gen_mean_camber"),
                    "true_mean_camber_mean": _nanmean(case_rows, "true_mean_camber"),
                    "gen_le_thickness_mean_mean": _nanmean(case_rows, "gen_le_thickness_mean"),
                    "true_le_thickness_mean_mean": _nanmean(case_rows, "true_le_thickness_mean"),
                    "gen_le_thickness_max_mean": _nanmean(case_rows, "gen_le_thickness_max"),
                    "true_le_thickness_max_mean": _nanmean(case_rows, "true_le_thickness_max"),
                    "gen_le_camber_mean_mean": _nanmean(case_rows, "gen_le_camber_mean"),
                    "true_le_camber_mean_mean": _nanmean(case_rows, "true_le_camber_mean"),
                }
            )

    csv_path = csv_dir / "selected_case_step_metrics.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    readable_path = csv_dir / "selected_case_step_metrics_readable.md"
    with open(readable_path, "w", encoding="utf-8") as f:
        f.write("# Selected One-Step Case Metrics\n\n")
        for case_summary in per_case:
            f.write(
                f"## Case {int(case_summary['case_num'])}\n"
                f"- Steps: {', '.join(str(int(s)) for s in case_summary['step_indices'])}\n"
                f"- Mean xy MSE: {case_summary['xy_mse_mean']:.2e}\n"
                f"- Mean xy MAE: {case_summary['xy_mae_mean']:.2e}\n"
                f"- Mean latent MSE: {case_summary['latent_mse_mean']:.2e}\n"
                f"- Mean delta cosine: {case_summary['delta_cosine_mean']:.3f}\n"
                f"- Mean |AoA error|: {case_summary['aoa_abs_error_mean']:.3f}\n\n"
                f"- Mean shape MSE: {case_summary['shape_mse_mean']:.2e}\n"
                f"- Mean shape MAE: {case_summary['shape_mae_mean']:.2e}\n"
                f"- Mean max thickness: gen={case_summary['gen_max_thickness_mean']:.4f}, true={case_summary['true_max_thickness_mean']:.4f}\n"
                f"- Mean thickness mean: gen={case_summary['gen_mean_thickness_mean']:.4f}, true={case_summary['true_mean_thickness_mean']:.4f}\n"
                f"- Mean x(max thickness): gen={case_summary['gen_x_max_thickness_mean']:.4f}, true={case_summary['true_x_max_thickness_mean']:.4f}\n"
                f"- Mean max |camber|: gen={case_summary['gen_max_camber_abs_mean']:.4f}, true={case_summary['true_max_camber_abs_mean']:.4f}\n"
                f"- Mean camber mean: gen={case_summary['gen_mean_camber_mean']:.4f}, true={case_summary['true_mean_camber_mean']:.4f}\n"
                f"- Mean LE thickness mean: gen={case_summary['gen_le_thickness_mean_mean']:.4f}, true={case_summary['true_le_thickness_mean_mean']:.4f}\n"
                f"- Mean LE thickness max: gen={case_summary['gen_le_thickness_max_mean']:.4f}, true={case_summary['true_le_thickness_max_mean']:.4f}\n"
                f"- Mean LE camber mean: gen={case_summary['gen_le_camber_mean_mean']:.4f}, true={case_summary['true_le_camber_mean_mean']:.4f}\n\n"
            )
            for row in [r for r in rows if int(r["case_num"]) == int(case_summary["case_num"])]:
                f.write(
                    f"- slice {int(row['step_curr'])} -> {int(row['step_next'])}: "
                    f"xy_mse={row['xy_mse']:.2e}, "
                    f"xy_mae={row['xy_mae']:.2e}, "
                    f"latent_mse={row['latent_mse']:.2e}, "
                    f"delta_cosine={row['delta_cosine']:.3f}, "
                    f"aoa_err={row['aoa_error']:.3f}, "
                    f"shape_mse={row['shape_mse']:.2e}, "
                    f"shape_mae={row['shape_mae']:.2e}, "
                    f"tmax(gen/true)={row['gen_max_thickness']:.4f}/{row['true_max_thickness']:.4f}, "
                    f"x_tmax(gen/true)={row['gen_x_max_thickness']:.4f}/{row['true_x_max_thickness']:.4f}, "
                    f"|camber|max(gen/true)={row['gen_max_camber_abs']:.4f}/{row['true_max_camber_abs']:.4f}, "
                    f"LE_tmax(gen/true)={row['gen_le_thickness_max']:.4f}/{row['true_le_thickness_max']:.4f}\n"
                )
            f.write("\n")

    return {
        "selected_cases": per_case,
        "csv": f"csv/{csv_path.name}",
        "readable_md": f"csv/{readable_path.name}",
        "rows": rows,
    }

