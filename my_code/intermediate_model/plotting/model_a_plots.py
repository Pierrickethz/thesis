import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List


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
            min_points=20,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1, i].axis('equal')
        ax[1, i].axis('off')
        ax[1, i].set_xlim(-0.005, 1.005)
        ax[1, i].set_ylim(-0.3, 0.3)
        if pts is not None:
            ax[1, i].scatter(pts[0], pts[1], s=2, color='#9467bd')
        else:
            ax[1, i].text(0.5, 0.5, 'no points', transform=ax[1, i].transAxes, ha='center', va='center')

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
            min_points=20,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1, i].axis('equal')
        ax[1, i].axis('off')
        ax[1, i].set_xlim(-0.005, 1.005)
        ax[1, i].set_ylim(-0.3, 0.3)
        if pts is not None:
            ax[1, i].scatter(pts[0], pts[1], s=2, color='#9467bd')
        else:
            ax[1, i].text(0.5, 0.5, 'no points', transform=ax[1, i].transAxes, ha='center', va='center')

    plt.tight_layout()
    plt.savefig(plot_dir / 'reverse_diffusion_sdf.png', dpi=200)
    plt.close(fig)

