import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


def _plot_airfoil(ax, xy, color="black", linewidth=1.5):
    if xy is None:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        ax.plot(xy[0], xy[1], color=color, linewidth=linewidth)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")


def _sample_with_snapshots(unet, sampler, c_scaled, init_latent, steps, device):
    x = torch.randn_like(init_latent)
    alpha = torch.randn(init_latent.shape[0], 1, device=device)
    snapshots = {}
    for i in range(sampler.T - 1, -1, -1):
        t = torch.full((init_latent.shape[0],), i, device=device, dtype=torch.long)
        x, alpha = sampler.sample_timestep(unet, x, alpha, c_scaled, init_latent, t)
        if i in steps:
            snapshots[i] = {"x": x.clone(), "alpha": alpha.clone()}
    return x, alpha, snapshots


def plot_training_curves(history, test_total: float, plot_dir, filename: str):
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


def plot_sdf_autoencoder_reconstructions(
    x_batch,
    bae_model,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    n_samples: int = 5,
):
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(x_batch))
    if n <= 0:
        return
    indices = rng.choice(len(x_batch), size=n, replace=False)
    x_tensor = torch.from_numpy(np.asarray(x_batch[indices], dtype=np.float32)).to(device)
    with torch.no_grad():
        z = bae_model.encode(x_tensor, z_ae_mode=True, scale_input=True)
        recon_xy, _, _ = bae_model.decode_z(z, z_ae_mode=True, denormalize_output=True, normalized_data=False)
    recon_np = recon_xy.detach().cpu().numpy()

    fig, ax = plt.subplots(n, 2, figsize=(8, 2.4 * n))
    if n == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(indices):
        _plot_airfoil(ax[row, 0], np.asarray(x_batch[idx], dtype=np.float32), color="black")
        ax[row, 0].set_title(f"target {int(idx)}")
        _plot_airfoil(ax[row, 1], recon_np[row], color="#9467bd")
        ax[row, 1].set_title("Bezier AE recon")
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_sdf_test_samples(
    x_batch,
    plot_dir,
    n_samples=5,
    seed: int = 42,
    prefix="target_sdf_test_a_new",
):
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(x_batch))
    if n <= 0:
        return
    indices = rng.choice(len(x_batch), size=n, replace=False)
    fig, ax = plt.subplots(1, n, figsize=(3.2 * n, 2.8))
    if n == 1:
        ax = [ax]
    for i, idx in enumerate(indices):
        _plot_airfoil(ax[i], np.asarray(x_batch[idx], dtype=np.float32), color="black")
        ax[i].set_title(f"idx {int(idx)}")
    plt.tight_layout()
    plt.savefig(plot_dir / f"{prefix}.png", dpi=200)
    plt.close(fig)


def plot_forward_diffusion_a_new(
    target_airfoils_xy,
    bae_model,
    sampler,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
    snapshot_steps=(0, 199, 399, 599, 799, 999),
):
    idx = max(0, min(idx, len(target_airfoils_xy) - 1))
    target = torch.from_numpy(np.asarray(target_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    with torch.no_grad():
        latent = bae_model.encode(target, z_ae_mode=True, scale_input=True)

    cols = []
    for step in snapshot_steps:
        step = int(step)
        if step < 0 or step >= sampler.T:
            continue
        t = torch.tensor([step], device=device, dtype=torch.long)
        noisy, _ = sampler.schedule_x.forward_diffusion_sample(latent, t, device=device)
        with torch.no_grad():
            xy, _, _ = bae_model.decode_z(noisy, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        cols.append((f"t={step}", xy[0].detach().cpu().numpy()))

    fig, ax = plt.subplots(1, len(cols) + 1, figsize=(3.2 * (len(cols) + 1), 3.0))
    _plot_airfoil(ax[0], target[0].detach().cpu().numpy(), color="black")
    ax[0].set_title("clean x0")
    for j, (title, xy) in enumerate(cols, start=1):
        _plot_airfoil(ax[j], xy, color="#9467bd")
        ax[j].set_title(title)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a_new(
    init_airfoils_xy,
    target_airfoils_xy,
    c_scaled_test,
    alpha_true_test,
    bae_model,
    sampler,
    unet,
    alpha_scaler,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    selected_indices=None,
):
    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n = min(5, len(target_airfoils_xy))
        selected_indices = rng.choice(len(target_airfoils_xy), size=n, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < len(target_airfoils_xy)]
    if not selected_indices:
        return

    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.5 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    with torch.no_grad():
        for row, idx in enumerate(selected_indices):
            init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
            c_scaled = torch.from_numpy(np.asarray(c_scaled_test[idx:idx + 1], dtype=np.float32)).to(device)
            init_latent = bae_model.encode(init_xy, z_ae_mode=True, scale_input=True)
            noise_x = torch.randn_like(init_latent)
            noise_alpha = torch.randn(1, 1, device=device)
            gen_latent, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_scaled, init_latent, T=sampler.T)
            gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)
            alpha_pred = alpha_scaler.inverse_transform(alpha_scaled)

            _plot_airfoil(ax[row, 0], np.asarray(init_airfoils_xy[idx], dtype=np.float32), color="black")
            ax[row, 0].set_title("initial")
            _plot_airfoil(ax[row, 1], np.asarray(target_airfoils_xy[idx], dtype=np.float32), color="black")
            ax[row, 1].set_title("target final")
            _plot_airfoil(ax[row, 2], gen_xy[0].detach().cpu().numpy(), color="#9467bd")
            ax[row, 2].set_title("generated final")
            ax[row, 2].text(
                0.02,
                0.95,
                f"alpha true={float(alpha_true_test[idx]):.3f}\nalpha gen={float(alpha_pred[0]):.3f}",
                transform=ax[row, 2].transAxes,
                ha="left",
                va="top",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_latent_chain_a_new(
    init_airfoils_xy,
    c_scaled_test,
    bae_model,
    sampler,
    unet,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
):
    idx = max(0, min(idx, len(init_airfoils_xy) - 1))
    init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    c_scaled = torch.from_numpy(np.asarray(c_scaled_test[idx:idx + 1], dtype=np.float32)).to(device)
    init_latent = bae_model.encode(init_xy, z_ae_mode=True, scale_input=True)
    steps = {sampler.T - 1, int(0.75 * sampler.T), int(0.5 * sampler.T), int(0.25 * sampler.T), 0}
    with torch.no_grad():
        _, _, snapshots = _sample_with_snapshots(unet, sampler, c_scaled, init_latent, steps, device)

    ordered = []
    for step in sorted(snapshots.keys(), reverse=True):
        xy, _, _ = bae_model.decode_z(snapshots[step]["x"], z_ae_mode=True, denormalize_output=True, normalized_data=False)
        ordered.append((f"t={step}", xy[0].detach().cpu().numpy()))

    fig, ax = plt.subplots(1, len(ordered) + 1, figsize=(3.2 * (len(ordered) + 1), 3.0))
    _plot_airfoil(ax[0], init_xy[0].detach().cpu().numpy(), color="black")
    ax[0].set_title("initial")
    for j, (title, xy) in enumerate(ordered, start=1):
        _plot_airfoil(ax[j], xy, color="#9467bd")
        ax[j].set_title(title)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_reverse_diffusion_a_new(
    init_airfoils_xy,
    target_airfoils_xy,
    c_scaled_val,
    bae_model,
    sampler,
    unet,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
):
    idx = max(0, min(idx, len(init_airfoils_xy) - 1))
    init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    c_scaled = torch.from_numpy(np.asarray(c_scaled_val[idx:idx + 1], dtype=np.float32)).to(device)
    init_latent = bae_model.encode(init_xy, z_ae_mode=True, scale_input=True)
    steps = {sampler.T - 1, int(0.8 * sampler.T), int(0.6 * sampler.T), int(0.4 * sampler.T), int(0.2 * sampler.T), 0}
    with torch.no_grad():
        _, _, snapshots = _sample_with_snapshots(unet, sampler, c_scaled, init_latent, steps, device)

    ordered = []
    for step in sorted(snapshots.keys(), reverse=True):
        xy, _, _ = bae_model.decode_z(snapshots[step]["x"], z_ae_mode=True, denormalize_output=True, normalized_data=False)
        ordered.append((f"t={step}", xy[0].detach().cpu().numpy()))

    fig, ax = plt.subplots(1, len(ordered) + 2, figsize=(3.0 * (len(ordered) + 2), 3.0))
    _plot_airfoil(ax[0], np.asarray(init_airfoils_xy[idx], dtype=np.float32), color="black")
    ax[0].set_title("initial")
    for j, (title, xy) in enumerate(ordered, start=1):
        _plot_airfoil(ax[j], xy, color="#9467bd")
        ax[j].set_title(title)
    _plot_airfoil(ax[-1], np.asarray(target_airfoils_xy[idx], dtype=np.float32), color="black")
    ax[-1].set_title("target")
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)
