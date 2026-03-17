import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)
BOUNDARY_EPS = 0.01


def plot_near_zero_band(ax, sdf_img, spec):
    mask = np.abs(sdf_img) <= BOUNDARY_EPS
    if not np.any(mask):
        ax.text(0.5, 0.5, 'no points', transform=ax.transAxes, ha='center', va='center')
        return

    ys, xs = np.where(mask)
    xs = spec.x_min + (xs / max(1, sdf_img.shape[1] - 1)) * (spec.x_max - spec.x_min)
    ys = spec.y_min + (ys / max(1, sdf_img.shape[0] - 1)) * (spec.y_max - spec.y_min)
    ax.scatter(xs, ys, s=3, color='#9467bd', alpha=0.8)


def plot_training_curves(history: Dict[str, List[float]], test_total: float, plot_dir: Path):
    if len(history.get('train_total', [])) == 0:
        return

    epochs = range(1, len(history['train_total']) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_total'], label='train', linewidth=2)
    plt.plot(epochs, history['val_total'], label='val', linewidth=2)
    plt.axhline(test_total, linestyle='--', label='test', color='black')
    plt.yscale('log')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / 'train_val_test_log.png', dpi=200)
    plt.close()


def plot_forward_diffusion(sdf_val, sampler, spec, sdf_to_airfoil_points_xy,
                           plot_dir: Path, device: str, idx: int = 222,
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
        im = ax[0, i].imshow(
            sdf_img,
            origin='lower',
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap='plasma',
            aspect='auto',
        )
        ax[0, i].set_title(f't={step}')
        ax[0, i].axis('off')
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location='left')

        pts = sdf_to_airfoil_points_xy(
            sdf_img,
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1, i].axis('equal')
        ax[1, i].axis('off')
        ax[1, i].set_xlim(*AIRFOIL_XLIM)
        ax[1, i].set_ylim(*AIRFOIL_YLIM)
        if pts is not None:
            ax[1, i].scatter(pts[0], pts[1], s=3, color='#9467bd')
        else:
            plot_near_zero_band(ax[1, i], sdf_img, spec)

    plt.tight_layout()
    plt.savefig(plot_dir / 'forward_diffusion_sdf.png', dpi=200)
    plt.close(fig)


def plot_reverse_diffusion(sdf_val, c_val, sampler, unet, spec, sdf_to_airfoil_points_xy,
                           plot_dir: Path, device: str, idx: int = 222,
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
        sdf_img = snapshots[step]['x'][0, 0].detach().cpu().numpy()
        im = ax[0, i].imshow(
            sdf_img,
            origin='lower',
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap='plasma',
            aspect='auto',
        )
        ax[0, i].set_title(f't={step}')
        ax[0, i].axis('off')
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location='left')

        pts = sdf_to_airfoil_points_xy(
            sdf_img,
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1, i].axis('equal')
        ax[1, i].axis('off')
        ax[1, i].set_xlim(*AIRFOIL_XLIM)
        ax[1, i].set_ylim(*AIRFOIL_YLIM)
        if pts is not None:
            ax[1, i].scatter(pts[0], pts[1], s=3, color='#9467bd')
        else:
            plot_near_zero_band(ax[1, i], sdf_img, spec)

    plt.tight_layout()
    plt.savefig(plot_dir / 'reverse_diffusion_sdf.png', dpi=200)
    plt.close(fig)


def plot_true_vs_generated_airfoils(sdf_test, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                                    plot_dir: Path, device: str, n_samples: int = 5, seed: int = 42):
    n_samples = max(1, min(n_samples, len(sdf_test)))
    idx = np.random.RandomState(seed).choice(len(sdf_test), size=n_samples, replace=False)

    sdf_sample = np.asarray(sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_cond = torch.from_numpy(sdf_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    gen_sdf, alpha_final = sampler.sample(
        model=unet,
        x0_cond=x0_cond,
        c=c_tensor,
    )

    gen_sdf_np = gen_sdf.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    fig, ax = plt.subplots(n_samples, 2, figsize=(10, 2.8 * n_samples))
    if n_samples == 1:
        ax = np.asarray([ax])

    for row in range(n_samples):
        true_pts = sdf_to_airfoil_points_xy(
            sdf_sample[row],
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )
        gen_pts = sdf_to_airfoil_points_xy(
            gen_sdf_np[row],
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )

        ax[row, 0].axis('equal')
        ax[row, 0].axis('off')
        ax[row, 0].set_xlim(*AIRFOIL_XLIM)
        ax[row, 0].set_ylim(*AIRFOIL_YLIM)
        if row == 0:
            ax[row, 0].set_title('true')
        if true_pts is not None:
            ax[row, 0].plot(true_pts[0], true_pts[1], color='black', linewidth=2.0)
        else:
            plot_near_zero_band(ax[row, 0], sdf_sample[row, 0], spec)

        ax[row, 1].axis('equal')
        ax[row, 1].axis('off')
        ax[row, 1].set_xlim(*AIRFOIL_XLIM)
        ax[row, 1].set_ylim(*AIRFOIL_YLIM)
        if row == 0:
            ax[row, 1].set_title('generated')
        if gen_pts is not None:
            ax[row, 1].plot(gen_pts[0], gen_pts[1], color='#9467bd', linewidth=2.0)
        else:
            plot_near_zero_band(ax[row, 1], gen_sdf_np[row, 0], spec)

        ax[row, 0].text(0.02, 0.92, f'i={idx[row]}', transform=ax[row, 0].transAxes, fontsize=8, va='top')
        ax[row, 1].text(
            0.02,
            0.92,
            f'alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}',
            transform=ax[row, 1].transAxes,
            fontsize=8,
            va='top',
        )

    plt.tight_layout()
    plt.savefig(plot_dir / 'true_vs_generated_airfoils.png', dpi=200)
    plt.close(fig)
