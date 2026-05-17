import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)
BOUNDARY_EPS = 0.01


def _plot_airfoil(ax, xy, color="black", linewidth=1.4):
    pts = np.asarray(xy, dtype=np.float32) if xy is not None else None
    if pts is None:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        if pts.ndim == 2 and pts.shape[1] == 2:
            pts = pts.T
        if pts.ndim != 2 or pts.shape[0] != 2:
            ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
        else:
            ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_near_zero_band(ax, sdf_img, spec):
    mask = np.abs(sdf_img) <= BOUNDARY_EPS
    if not np.any(mask):
        ax.text(0.5, 0.5, "no points", transform=ax.transAxes, ha="center", va="center")
        return

    ys, xs = np.where(mask)
    xs = spec.x_min + (xs / max(1, sdf_img.shape[1] - 1)) * (spec.x_max - spec.x_min)
    ys = spec.y_min + (ys / max(1, sdf_img.shape[0] - 1)) * (spec.y_max - spec.y_min)
    ax.scatter(xs, ys, s=3, color="#9467bd", alpha=0.8)


def plot_training_curves(history, test_total: float, plot_dir: Path, filename: str):
    if len(history.get("train_total", [])) == 0:
        return

    epochs = range(1, len(history["train_total"]) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_total"], label="train", linewidth=2)
    plt.plot(epochs, history["val_total"], label="val", linewidth=2)
    plt.axhline(test_total, linestyle="--", label="test", color="black")
    plt.yscale("log")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close()


def _plot_sdf_snapshot_row(ax_top, ax_bottom, sdf_img, spec, sdf_to_airfoil_points_xy, title, color="#9467bd"):
    im = ax_top.imshow(
        sdf_img,
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax_top.set_title(title)
    ax_top.axis("off")

    pts = sdf_to_airfoil_points_xy(
        sdf_img,
        spec=spec,
        level=0.0,
        min_points=10,
        upsample_factor=8,
        return_all_contours=False,
    )
    ax_bottom.axis("equal")
    ax_bottom.axis("off")
    ax_bottom.set_xlim(*AIRFOIL_XLIM)
    ax_bottom.set_ylim(*AIRFOIL_YLIM)
    if pts is not None:
        ax_bottom.plot(pts[0], pts[1], color=color, linewidth=2.0)
    else:
        plot_near_zero_band(ax_bottom, sdf_img, spec)
    return im


def plot_forward_diffusion_a(sdf_val, sampler, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, idx: int = 222,
                             snapshot_steps=(0, 10, 30, 50, 799, 999), seed: int = 0):
    idx = max(0, min(idx, len(sdf_val) - 1))
    sdf_sample = np.asarray(sdf_val[idx:idx + 1], dtype=np.float32)
    sdf_vis = torch.from_numpy(sdf_sample).to(device).float()

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(sdf_vis.shape, generator=g, device=device)

    fig, ax = plt.subplots(2, len(snapshot_steps), figsize=(20, 3.8))
    for i, step in enumerate(snapshot_steps):
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, sdf_vis.shape)
        x_noisy = torch.sqrt(alpha_bar_t) * sdf_vis + torch.sqrt(1.0 - alpha_bar_t) * eps
        sdf_img = x_noisy[0, 0].detach().cpu().numpy()
        im = _plot_sdf_snapshot_row(ax[0, i], ax[1, i], sdf_img, spec, sdf_to_airfoil_points_xy, f"t={step}")
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_reverse_diffusion_a(sdf_val, c_val, sampler, unet, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, idx: int = 222,
                             snapshot_steps=(999, 799, 50, 30, 10, 0)):
    idx = max(0, min(idx, len(sdf_val) - 1))
    sdf_sample = np.asarray(sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)

    x0_cond = torch.from_numpy(sdf_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    _, _, snapshots = sampler.sample(
        model=unet,
        x0_cond=x0_cond,
        c=c_tensor,
        snapshot_steps=snapshot_steps,
        return_snapshots=True,
    )

    fig, ax = plt.subplots(2, len(snapshot_steps), figsize=(20, 3.8))
    for i, step in enumerate(snapshot_steps):
        sdf_img = snapshots[step]["x"][0, 0].detach().cpu().numpy()
        im = _plot_sdf_snapshot_row(ax[0, i], ax[1, i], sdf_img, spec, sdf_to_airfoil_points_xy, f"t={step}")
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_forward_diffusion_b(next_sdf, sampler, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, idx: int = 222,
                             snapshot_steps=(0, 10, 30, 50, 79, 99), seed: int = 0):
    idx = max(0, min(idx, len(next_sdf) - 1))
    sdf_sample = np.asarray(next_sdf[idx:idx + 1], dtype=np.float32)
    next_sample = torch.from_numpy(sdf_sample).to(device).float()

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(next_sample.shape, generator=g, device=device)

    fig, ax = plt.subplots(2, len(snapshot_steps), figsize=(20, 3.8))
    for i, step in enumerate(snapshot_steps):
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, next_sample.shape)
        x_noisy = torch.sqrt(alpha_bar_t) * next_sample + torch.sqrt(1.0 - alpha_bar_t) * eps
        sdf_img = x_noisy[0, 0].detach().cpu().numpy()
        im = _plot_sdf_snapshot_row(ax[0, i], ax[1, i], sdf_img, spec, sdf_to_airfoil_points_xy, f"t={step}")
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_reverse_diffusion_b(x_curr, c_tensor, sampler, unet, spec, sdf_to_airfoil_points_xy,
                             step_scale: float, plot_dir: Path, filename: str,
                             snapshot_steps=(99, 50, 10, 0), max_outer_steps: int = 10,
                             stop_threshold: float = 1e-3, step_clip=None):
    alpha_curr = c_tensor[:, 3:4].clone()
    x_step = x_curr.clone()
    outer_snapshots = []

    for outer_step in range(max_outer_steps):
        x_next, alpha_next, snapshots = sampler.sample(
            model=unet,
            x_curr=x_step,
            c=c_tensor,
            alpha_start=alpha_curr,
            snapshot_steps=snapshot_steps,
            return_snapshots=True,
        )

        if step_clip is not None:
            x_next = torch.clamp(x_next, -step_clip, step_clip)

        outer_snapshots.append({
            "outer_step": outer_step,
            "snapshots": snapshots,
            "x_prev": x_step.clone(),
            "x_next": x_next.clone(),
        })

        step_norm = (x_next - x_step).flatten(1).norm(dim=1).mean().item()
        x_step = x_next
        alpha_curr = alpha_next
        if step_norm < stop_threshold:
            break

    n_outer = len(outer_snapshots)
    fig, ax = plt.subplots(2 * n_outer, len(snapshot_steps), figsize=(3.8 * len(snapshot_steps), 3.2 * n_outer))
    if n_outer == 1:
        ax = np.asarray([ax])

    colorbar_im = None
    for row_idx, outer_data in enumerate(outer_snapshots):
        for col_idx, step in enumerate(snapshot_steps):
            next_state = outer_data["snapshots"][step]["x"][0:1] * step_scale
            sdf_img = next_state[0, 0].detach().cpu().numpy()
            title = f"step {row_idx + 1} | t={step}"
            im = _plot_sdf_snapshot_row(
                ax[2 * row_idx, col_idx],
                ax[2 * row_idx + 1, col_idx],
                sdf_img,
                spec,
                sdf_to_airfoil_points_xy,
                title,
                color="#9467bd",
            )
            if colorbar_im is None:
                colorbar_im = im

        ax[2 * row_idx, 0].text(
            -0.18,
            0.5,
            f"outer {row_idx + 1}",
            transform=ax[2 * row_idx, 0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10,
        )

    if colorbar_im is not None:
        plt.colorbar(colorbar_im, ax=ax[:, -1], fraction=0.01, pad=0.01)

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def _plot_airfoil_columns(columns, titles, plot_dir: Path, filename: str, spec, sdf_to_airfoil_points_xy,
                          indices=None, text_overlays=None):
    n_samples = len(columns[0])
    n_cols = len(columns)
    fig, ax = plt.subplots(n_samples, n_cols, figsize=(6.4 * n_cols, 4.1 * n_samples))
    if n_samples == 1:
        ax = np.asarray([ax])

    for row in range(n_samples):
        for col, sdf_batch in enumerate(columns):
            sdf_img = sdf_batch[row]
            pts = sdf_to_airfoil_points_xy(
                sdf_img,
                spec=spec,
                level=0.0,
                min_points=10,
                upsample_factor=8,
                return_all_contours=False,
            )
            ax[row, col].axis("equal")
            ax[row, col].axis("off")
            ax[row, col].set_xlim(*AIRFOIL_XLIM)
            ax[row, col].set_ylim(*AIRFOIL_YLIM)
            if row == 0:
                ax[row, col].set_title(titles[col], fontsize=14)
            if pts is not None:
                title_l = titles[col].lower()
                color = "#9467bd" if any(key in title_l for key in ("generated", "reconstruction", "model_b final", "final reconstruction")) else "black"
                ax[row, col].plot(pts[0], pts[1], color=color, linewidth=2.0)
            else:
                plot_near_zero_band(ax[row, col], sdf_img[0] if sdf_img.ndim == 3 else sdf_img, spec)

            if text_overlays is not None and text_overlays[row][col]:
                ax[row, col].text(0.02, 0.94, text_overlays[row][col], transform=ax[row, col].transAxes, fontsize=10, va="top")

        if indices is not None:
            ax[row, 0].text(0.02, 0.82, f"i={indices[row]}", transform=ax[row, 0].transAxes, fontsize=10, va="top")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=240)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a(sdf_test, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                                      plot_dir: Path, device: str, filename: str, n_samples: int = 5, seed: int = 42,
                                      selected_indices=None):
    if selected_indices is None:
        n_samples = max(1, min(n_samples, len(sdf_test)))
        idx = np.random.RandomState(seed).choice(len(sdf_test), size=n_samples, replace=False)
    else:
        idx = np.asarray([int(i) for i in selected_indices if 0 <= int(i) < len(sdf_test)], dtype=np.int64)
        if len(idx) == 0:
            idx = np.arange(min(n_samples, len(sdf_test)), dtype=np.int64)
        n_samples = len(idx)

    sdf_sample = np.asarray(sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_cond = torch.from_numpy(sdf_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    gen_sdf, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor)
    gen_sdf_np = gen_sdf.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    text_overlays = []
    for row in range(n_samples):
        text_overlays.append([
            "",
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}",
        ])

    _plot_airfoil_columns(
        columns=[sdf_sample, gen_sdf_np],
        titles=["true", "generated"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )


def plot_sdf_ae_reconstruction_triptych(
    airfoils_xy,
    sdf_batch,
    recon_sdf_batch,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    filename: str,
    selected_indices=None,
):
    n_total = len(airfoils_xy)
    if selected_indices is None:
        selected_indices = [idx for idx in [108, 67, 139, 42, 13] if idx < n_total]
        if not selected_indices:
            selected_indices = list(range(min(5, n_total)))

    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < n_total]
    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(10.5, 2.8 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    for row, idx in enumerate(selected_indices):
        _plot_airfoil(ax[row, 0], airfoils_xy[idx], color="black", linewidth=1.2)
        ax[row, 0].set_title("initial xy")
        ax[row, 0].text(0.02, 0.92, f"i={idx}", transform=ax[row, 0].transAxes, fontsize=8, va="top")

        sdf_img = np.asarray(sdf_batch[idx], dtype=np.float32)
        if sdf_img.ndim == 3 and sdf_img.shape[0] == 1:
            sdf_img = sdf_img[0]
        ax[row, 1].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="plasma",
            aspect="auto",
        )
        ax[row, 1].set_title("sdf")
        ax[row, 1].axis("off")

        recon_sdf = np.asarray(recon_sdf_batch[idx], dtype=np.float32)
        recon_xy = sdf_to_airfoil_points_xy(
            recon_sdf,
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )
        _plot_airfoil(ax[row, 2], recon_xy, color="#9467bd", linewidth=1.2)
        ax[row, 2].set_title("reconst xy")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_true_vs_generated_airfoils_b(init_sdf, opt_sdf, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                                      plot_dir: Path, device: str, filename: str, iterative_optimizer,
                                      step_scale: float, max_steps: int, stop_threshold: float,
                                      step_clip=None, n_samples: int = 5, seed: int = 42,
                                      num_reference_steps: int = 10):
    n_samples = max(1, min(n_samples, len(init_sdf)))
    idx = np.random.RandomState(seed).choice(len(init_sdf), size=n_samples, replace=False)

    init_sample = np.asarray(init_sdf[idx], dtype=np.float32)
    opt_sample = np.asarray(opt_sdf[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x_init = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    final_pred, alpha_final, trajectory, _ = iterative_optimizer(
        model=unet,
        sampler=sampler,
        x_seed=x_init,
        c=c_tensor,
        step_scale=step_scale,
        max_steps=max_steps,
        stop_threshold=stop_threshold,
        step_clip=step_clip,
    )
    final_pred_np = final_pred.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    text_overlays = []
    for row in range(n_samples):
        text_overlays.append([
            "",
            "",
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}",
        ])

    _plot_airfoil_columns(
        columns=[init_sample, opt_sample, final_pred_np],
        titles=["initial noisy", "target", "generated final"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )


def plot_trajectory_airfoils_b(init_sdf, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                               plot_dir: Path, device: str, filename: str, iterative_optimizer,
                               step_scale: float, max_steps: int, stop_threshold: float,
                               step_clip=None, n_samples: int = 4, seed: int = 42):
    n_samples = max(1, min(n_samples, len(init_sdf)))
    idx = np.random.RandomState(seed).choice(len(init_sdf), size=n_samples, replace=False)

    init_sample = np.asarray(init_sdf[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x_init = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    _, alpha_final, trajectory, _ = iterative_optimizer(
        model=unet,
        sampler=sampler,
        x_seed=x_init,
        c=c_tensor,
        step_scale=step_scale,
        max_steps=max_steps,
        stop_threshold=stop_threshold,
        step_clip=step_clip,
    )
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    selected_outer_steps = [1, 4, 10]
    trajectory_columns = [init_sample]
    titles = ["initial"]
    text_overlays = []

    for outer_step in selected_outer_steps:
        traj_idx = min(outer_step, len(trajectory) - 1)
        next_state = trajectory[traj_idx].detach().cpu().numpy()
        trajectory_columns.append(np.asarray(next_state, dtype=np.float32))
        titles.append(f"{(outer_step - 1) * 10}->{outer_step * 10} (t=0)")

    for row in range(n_samples):
        row_overlays = [""]
        for outer_step in selected_outer_steps:
            row_overlays.append(
                f"x_curr={(outer_step - 1) * 10}%\nx_next={outer_step * 10}%"
            )
        row_overlays[-1] = (
            f"x_curr={(selected_outer_steps[-1] - 1) * 10}%\n"
            f"x_next={selected_outer_steps[-1] * 10}%\n"
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}"
        )
        text_overlays.append(row_overlays)

    _plot_airfoil_columns(
        columns=trajectory_columns,
        titles=titles,
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )
