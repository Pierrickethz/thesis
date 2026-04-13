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
    cst_model,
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
        z = cst_model.encode(x_tensor)
        recon_xy, _, _ = cst_model.decode_z(z)
    recon_np = recon_xy.detach().cpu().numpy()

    fig, ax = plt.subplots(n, 2, figsize=(8, 2.4 * n))
    if n == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(indices):
        _plot_airfoil(ax[row, 0], np.asarray(x_batch[idx], dtype=np.float32), color="black")
        ax[row, 0].set_title(f"target {int(idx)}")
        _plot_airfoil(ax[row, 1], recon_np[row], color="#9467bd")
        ax[row, 1].set_title("AE recon")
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
    cst_model,
    sampler,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
    snapshot_steps=(0, 30, 60, 90, 120, 149),
    latent_repeat_dim: int = 32,
    seed: int = 42,
):
    idx = max(0, min(idx, len(target_airfoils_xy) - 1))
    target = torch.from_numpy(np.asarray(target_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    with torch.no_grad():
        latent = cst_model.encode_ddm(target).unsqueeze(-1).repeat(1, 1, latent_repeat_dim)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    eps = torch.randn(latent.shape, generator=generator, device=device)

    cols = []
    for step in snapshot_steps:
        step = int(step)
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, latent.shape)
        noisy = torch.sqrt(alpha_bar_t) * latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        latent_step = noisy.mean(dim=-1)
        with torch.no_grad():
            xy, _, _ = cst_model.decode_z(latent_step)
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
    c_test,
    cst_model,
    sampler,
    unet,
    plot_dir,
    device: str,
    filename: str,
    seed: int = 42,
    selected_indices=None,
    latent_repeat_dim: int = 32,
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
            c = torch.from_numpy(np.asarray(c_test[idx:idx + 1], dtype=np.float32)).to(device)
            init_latent = cst_model.encode_ddm(init_xy).unsqueeze(-1).repeat(1, 1, latent_repeat_dim)
            gen_latent, alpha_final = sampler.sample(model=unet, x0_cond=init_latent, c=c)
            gen_xy, _, _ = cst_model.decode_z(gen_latent.mean(dim=-1))

            _plot_airfoil(ax[row, 0], np.asarray(init_airfoils_xy[idx], dtype=np.float32), color="black")
            ax[row, 0].set_title("initial")
            _plot_airfoil(ax[row, 1], np.asarray(target_airfoils_xy[idx], dtype=np.float32), color="black")
            ax[row, 1].set_title("target final")
            _plot_airfoil(ax[row, 2], gen_xy[0].detach().cpu().numpy(), color="#9467bd")
            ax[row, 2].set_title("generated final")
            ax[row, 2].text(
                0.02,
                0.95,
                f"alpha true={float(c[0, 3]):.3f}\nalpha gen={float(alpha_final[0]):.3f}",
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
    c_test,
    cst_model,
    sampler,
    unet,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
    latent_repeat_dim: int = 32,
):
    idx = max(0, min(idx, len(init_airfoils_xy) - 1))
    init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    c = torch.from_numpy(np.asarray(c_test[idx:idx + 1], dtype=np.float32)).to(device)
    x0_cond = cst_model.encode_ddm(init_xy).unsqueeze(-1).repeat(1, 1, latent_repeat_dim)
    snapshot_steps = [sampler.T - 1, int(0.75 * sampler.T), int(0.5 * sampler.T), int(0.25 * sampler.T), 0]
    with torch.no_grad():
        _, _, snapshots = sampler.sample(
            model=unet,
            x0_cond=x0_cond,
            c=c,
            snapshot_steps=snapshot_steps,
            return_snapshots=True,
        )

    ordered = []
    for step in sorted(snapshots.keys(), reverse=True):
        latent = snapshots[step]["x"].mean(dim=-1)
        xy, _, _ = cst_model.decode_z(latent)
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
    c_val,
    cst_model,
    sampler,
    unet,
    plot_dir,
    device: str,
    filename: str,
    idx: int = 0,
    latent_repeat_dim: int = 32,
):
    idx = max(0, min(idx, len(init_airfoils_xy) - 1))
    init_xy = torch.from_numpy(np.asarray(init_airfoils_xy[idx:idx + 1], dtype=np.float32)).to(device)
    c = torch.from_numpy(np.asarray(c_val[idx:idx + 1], dtype=np.float32)).to(device)
    x0_cond = cst_model.encode_ddm(init_xy).unsqueeze(-1).repeat(1, 1, latent_repeat_dim)
    snapshot_steps = [sampler.T - 1, int(0.8 * sampler.T), int(0.6 * sampler.T), int(0.4 * sampler.T), int(0.2 * sampler.T), 0]
    with torch.no_grad():
        _, _, snapshots = sampler.sample(
            model=unet,
            x0_cond=x0_cond,
            c=c,
            snapshot_steps=snapshot_steps,
            return_snapshots=True,
        )

    ordered = []
    for step in sorted(snapshots.keys(), reverse=True):
        latent = snapshots[step]["x"].mean(dim=-1)
        xy, _, _ = cst_model.decode_z(latent)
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
