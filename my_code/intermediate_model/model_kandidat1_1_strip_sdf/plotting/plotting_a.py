
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path

AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


def _plot_xy(ax, pts, color="black", title=None):
    ax.axis("equal")
    ax.axis("off")
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    if title is not None:
        ax.set_title(title)
    if pts is None:
        ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", va="center")
        return
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    ax.plot(arr[0], arr[1], color=color, linewidth=1.8)


def _decode_strip_batch(ae, latent):
    with torch.no_grad():
        out, _, _ = ae.decode_z(latent)
    return out.detach().cpu().numpy()


def _plot_airfoil_columns(columns, titles, plot_dir: Path, filename: str, indices=None, text_overlays=None):
    n_samples = len(columns[0])
    n_cols = len(columns)
    fig, ax = plt.subplots(n_samples, n_cols, figsize=(5.2 * n_cols, 3.5 * n_samples))
    if n_samples == 1:
        ax = np.asarray([ax])

    for row in range(n_samples):
        for col in range(n_cols):
            pts = columns[col][row]
            title = titles[col] if row == 0 else None
            color = "#9467bd" if "generated" in titles[col].lower() else "black"
            _plot_xy(ax[row, col], pts, color=color, title=title)
            if text_overlays is not None and text_overlays[row][col]:
                ax[row, col].text(0.02, 0.94, text_overlays[row][col], transform=ax[row, col].transAxes, fontsize=9, va="top")
        if indices is not None:
            ax[row, 0].text(0.02, 0.84, f"i={indices[row]}", transform=ax[row, 0].transAxes, fontsize=9, va="top")
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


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


def plot_strip_autoencoder_reconstructions(
    strip_batch,
    airfoil_xy_batch,
    sdf_model,
    spec,
    strip_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    n_samples: int = 5,
    seed: int = 42,
):
    n_samples = max(1, min(n_samples, len(strip_batch)))
    idx = np.random.RandomState(seed).choice(len(strip_batch), size=n_samples, replace=False)
    strip_sample = np.asarray(strip_batch[idx], dtype=np.float32)
    strip_tensor = torch.from_numpy(strip_sample).to(device).float()
    with torch.no_grad():
        latent = sdf_model.encode_sdf(strip_tensor)
        recon_strip, _, _ = sdf_model.decode_z(latent)
    recon_np = recon_strip.detach().cpu().numpy()
    recon_xy = [strip_to_airfoil_points_xy(recon_np[i], spec) for i in range(n_samples)]
    true_xy = [airfoil_xy_batch[i] for i in idx]
    overlays = [[f"latent norm={np.linalg.norm(latent[i].detach().cpu().numpy()):.3f}", ""] for i in range(n_samples)]
    _plot_airfoil_columns([true_xy, recon_xy], ["target strip", "AE reconstruction"], plot_dir, filename, indices=idx, text_overlays=overlays)


def plot_strip_test_samples(strip_batch, spec, strip_to_airfoil_points_xy, plot_dir: Path, n_samples: int = 5, seed: int = 42, prefix: str = "strip_test"):
    plot_dir.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, min(n_samples, len(strip_batch)))
    idx = np.random.RandomState(seed).choice(len(strip_batch), size=n_samples, replace=False)
    for row_idx, sample_idx in enumerate(idx):
        strip = np.asarray(strip_batch[sample_idx], dtype=np.float32)
        pts = strip_to_airfoil_points_xy(strip, spec)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        x = np.linspace(spec.x_min, spec.x_max, strip.shape[1], dtype=np.float32)
        ax[0].plot(x, strip[0], label="upper")
        ax[0].plot(x, strip[1], label="lower")
        ax[0].set_title(f"strip #{sample_idx}")
        ax[0].grid(alpha=0.3)
        ax[0].legend()
        _plot_xy(ax[1], pts, color="#9467bd", title=f"airfoil #{sample_idx}")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{prefix}_{row_idx:02d}_idx{sample_idx}.png", dpi=220)
        plt.close(fig)


def plot_forward_diffusion_a_new(
    target_sdf_val,
    sdf_model,
    sampler,
    spec,
    strip_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 222,
    snapshot_steps=(150, 60, 30, 20, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(target_sdf_val) - 1))
    strip_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    strip_tensor = torch.from_numpy(strip_sample).to(device).float()
    with torch.no_grad():
        latent = sdf_model.encode_sdf(strip_tensor)

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(latent.shape, generator=g, device=device)
    valid_steps = []
    labels = {}
    for step in snapshot_steps:
        s = min(max(int(step), 0), sampler.T - 1)
        if s not in valid_steps:
            valid_steps.append(s)
        labels[s] = int(step)

    cols = [("clean x0", strip_to_airfoil_points_xy(strip_sample[0], spec))]
    for step in valid_steps:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, latent.shape)
        noisy_latent = torch.sqrt(alpha_bar_t) * latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        noisy_strip = _decode_strip_batch(sdf_model, noisy_latent)[0]
        cols.append((f"latent t={labels.get(step, step)}", strip_to_airfoil_points_xy(noisy_strip, spec)))

    fig, ax = plt.subplots(1, len(cols), figsize=(4.0 * len(cols), 3.6))
    if len(cols) == 1:
        ax = [ax]
    for i, (title, pts) in enumerate(cols):
        _plot_xy(ax[i], pts, color="#9467bd" if i > 0 else "black", title=title)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_reverse_diffusion_a_new(
    init_sdf_val,
    target_sdf_val,
    c_val,
    sdf_model,
    sampler,
    unet,
    spec,
    strip_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 222,
    snapshot_steps=(150, 60, 30, 20, 0),
):
    idx = max(0, min(idx, len(init_sdf_val) - 1))
    init_sample = np.asarray(init_sdf_val[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)
    x0 = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        x0_cond = sdf_model.encode_sdf(x0)

    valid_steps = []
    labels = {}
    for step in snapshot_steps:
        s = min(max(int(step), 0), sampler.T - 1)
        if s not in valid_steps:
            valid_steps.append(s)
        labels[s] = int(step)

    _, _, snapshots = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor, snapshot_steps=valid_steps, return_snapshots=True)
    cols = [("clean target", strip_to_airfoil_points_xy(target_sample[0], spec))]
    for step in valid_steps:
        strip_img = _decode_strip_batch(sdf_model, snapshots[step]["x"])[0]
        cols.append((f"latent reverse t={labels.get(step, step)}", strip_to_airfoil_points_xy(strip_img, spec)))

    fig, ax = plt.subplots(1, len(cols), figsize=(4.0 * len(cols), 3.6))
    if len(cols) == 1:
        ax = [ax]
    for i, (title, pts) in enumerate(cols):
        _plot_xy(ax[i], pts, color="#9467bd" if i > 0 else "black", title=title)
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a_new(
    init_airfoils_xy,
    target_airfoils_xy,
    init_sdf_test,
    target_sdf_test,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    strip_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    n_samples: int = 5,
    seed: int = 42,
    selected_indices=None,
):
    if selected_indices is not None:
        idx = np.asarray(selected_indices, dtype=np.int64).reshape(-1)
        idx = np.clip(idx, 0, len(target_sdf_test) - 1)
        idx = np.unique(idx)
        n_samples = len(idx)
    else:
        n_samples = max(1, min(n_samples, len(target_sdf_test)))
        idx = np.random.RandomState(seed).choice(len(target_sdf_test), size=n_samples, replace=False)

    init_xy_sample = np.asarray(init_airfoils_xy[idx], dtype=np.float32)
    target_xy_sample = np.asarray(target_airfoils_xy[idx], dtype=np.float32)
    init_sample = np.asarray(init_sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_strip = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        x0_cond = sdf_model.encode_sdf(x0_strip)
        gen_latent, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor)
        gen_strip, _, _ = sdf_model.decode_z(gen_latent)
    gen_np = gen_strip.detach().cpu().numpy()
    gen_xy = [strip_to_airfoil_points_xy(gen_np[i], spec) for i in range(n_samples)]
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    text_overlays = []
    for row in range(n_samples):
        text_overlays.append(["", "", f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}"])

    _plot_airfoil_columns(
        [init_xy_sample, target_xy_sample, gen_xy],
        ["initial", "target final", "generated final"],
        plot_dir,
        filename,
        indices=idx,
        text_overlays=text_overlays,
    )


def plot_latent_chain_a_new(
    init_airfoils_xy,
    init_sdf,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    strip_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 0,
    forward_steps=(0, 20, 30, 60, 150),
    reverse_steps=(150, 60, 30, 20, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(init_sdf) - 1))
    init_xy = np.asarray(init_airfoils_xy[idx], dtype=np.float32)
    init_strip = np.asarray(init_sdf[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_test[idx:idx + 1], dtype=np.float32)

    strip_tensor = torch.from_numpy(init_strip).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        latent = sdf_model.encode_sdf(strip_tensor)

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(latent.shape, generator=g, device=device)

    valid_forward, f_labels = [], {}
    for step in forward_steps:
        s = min(max(int(step), 0), sampler.T - 1)
        if s not in valid_forward:
            valid_forward.append(s)
        f_labels[s] = int(step)

    valid_reverse, r_labels = [], {}
    for step in reverse_steps:
        s = min(max(int(step), 0), sampler.T - 1)
        if s not in valid_reverse:
            valid_reverse.append(s)
        r_labels[s] = int(step)

    cols = [("initial", init_xy)]
    for step in valid_forward:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, latent.shape)
        noisy_latent = torch.sqrt(alpha_bar_t) * latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        noisy_strip = _decode_strip_batch(sdf_model, noisy_latent)[0]
        cols.append((f"fwd {f_labels.get(step, step)}", strip_to_airfoil_points_xy(noisy_strip, spec)))

    gen_latent, _, snapshots = sampler.sample(model=unet, x0_cond=latent, c=c_tensor, snapshot_steps=valid_reverse, return_snapshots=True)
    for step in valid_reverse:
        strip_img = _decode_strip_batch(sdf_model, snapshots[step]["x"])[0]
        cols.append((f"rev {r_labels.get(step, step)}", strip_to_airfoil_points_xy(strip_img, spec)))

    final_strip = _decode_strip_batch(sdf_model, gen_latent)[0]
    cols.append(("final", strip_to_airfoil_points_xy(final_strip, spec)))

    fig, ax = plt.subplots(1, len(cols), figsize=(3.5 * len(cols), 3.6))
    if len(cols) == 1:
        ax = [ax]
    for i, (title, pts) in enumerate(cols):
        _plot_xy(ax[i], pts, color="#9467bd" if i > 0 else "black", title=title)
        if i == 0:
            ax[i].text(0.02, 0.92, f"idx={idx}", transform=ax[i].transAxes, fontsize=9, va="top")
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)
