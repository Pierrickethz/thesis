from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


def _plot_airfoil(ax, xy, color="black", linewidth=1.4):
    pts = np.asarray(xy, dtype=np.float32)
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


def _latent_to_2d(latent):
    arr = np.asarray(latent, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3:
        arr = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
    elif arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 0:
        arr = arr.reshape(1, 1)
    return arr


def _plot_latent_heatmap(ax, latent, title="latent map"):
    arr = _latent_to_2d(latent)
    vmax = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
    if vmax < 1e-8:
        vmax = 1.0
    ax.imshow(arr, aspect="auto", cmap="plasma", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_model_b_loss_history(history, plot_dir: Path, ensure_dir_fn, title: str = "Bezier Model B Train vs Test Loss"):
    ensure_dir_fn(plot_dir)
    if not history:
        return
    n_points = max(len(history.get("train_total", [])), len(history.get("val_total", [])), len(history.get("epoch", [])))
    if n_points <= 0:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.asarray(history.get("epoch") or list(range(1, n_points + 1)), dtype=np.float32)
    if "train_total" in history:
        ax.plot(epochs, history["train_total"], label="train", color="#1f77b4", linewidth=1.6)
    if "val_total" in history:
        ax.plot(epochs, history["val_total"], label="test", color="#d62728", linewidth=1.6)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "train_test_loss_plot_ddm.png", dpi=200)
    plt.close(fig)


def plot_candidate_selector_loss_history(history, plot_dir: Path, ensure_dir_fn, title: str = "Candidate Selector Train vs Val Loss"):
    ensure_dir_fn(plot_dir)
    if not history:
        return
    n_points = max(len(history.get("train_loss", [])), len(history.get("val_loss", [])), len(history.get("epoch", [])))
    if n_points <= 0:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.asarray(history.get("epoch") or list(range(1, n_points + 1)), dtype=np.float32)
    if "train_loss" in history:
        ax.plot(epochs, history["train_loss"], label="train", color="#2ca02c", linewidth=1.6)
    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], label="val", color="#ff7f0e", linewidth=1.6)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "train_val_loss_plot_candidate_selector.png", dpi=200)
    plt.close(fig)


def plot_combined_training_histories(ddm_history, scorer_history, plot_dir: Path, ensure_dir_fn):
    ensure_dir_fn(plot_dir)
    if not ddm_history and not scorer_history:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if ddm_history and max(len(ddm_history.get("train_total", [])), len(ddm_history.get("val_total", []))) > 0:
        ddm_epochs = np.asarray(ddm_history.get("epoch") or list(range(1, max(len(ddm_history.get("train_total", [])), len(ddm_history.get("val_total", []))) + 1)), dtype=np.float32)
        if "train_total" in ddm_history:
            axes[0].plot(ddm_epochs, ddm_history["train_total"], label="train", color="#1f77b4", linewidth=1.6)
        if "val_total" in ddm_history:
            axes[0].plot(ddm_epochs, ddm_history["val_total"], label="val", color="#d62728", linewidth=1.6)
        axes[0].legend()
    axes[0].set_title("DDM Train vs Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.25)

    if scorer_history and max(len(scorer_history.get("train_loss", [])), len(scorer_history.get("val_loss", []))) > 0:
        scorer_epochs = np.asarray(scorer_history.get("epoch") or list(range(1, max(len(scorer_history.get("train_loss", [])), len(scorer_history.get("val_loss", []))) + 1)), dtype=np.float32)
        if "train_loss" in scorer_history:
            axes[1].plot(scorer_epochs, scorer_history["train_loss"], label="train", color="#2ca02c", linewidth=1.6)
        if "val_loss" in scorer_history:
            axes[1].plot(scorer_epochs, scorer_history["val_loss"], label="val", color="#ff7f0e", linewidth=1.6)
        axes[1].legend()
    axes[1].set_title("Candidate Selector Train vs Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(plot_dir / "combined_training_loss_plots.png", dpi=200)
    plt.close(fig)


def _sample_delta_chain_snapshots(unet, sampler, c, z_curr, requested_steps, device, delta_init=None, alpha_init=None):
    requested = {int(s) for s in requested_steps}
    delta = torch.randn_like(z_curr) if delta_init is None else delta_init.clone()
    alpha = torch.randn(z_curr.shape[0], 1, device=device) if alpha_init is None else alpha_init.clone()
    snapshots = {}
    with torch.no_grad():
        for i in range(sampler.T - 1, -1, -1):
            if i in requested:
                snapshots[i] = {"delta": delta.clone(), "alpha": alpha.clone()}
            t = torch.full((z_curr.shape[0],), i, device=device, dtype=torch.long)
            delta, alpha = sampler.sample_timestep(unet, delta, alpha, c, z_curr, t)
        snapshots[0] = {"delta": delta.clone(), "alpha": alpha.clone()}
    return delta, alpha, snapshots


def _find_pair_index_for_step(trajectory, step_idx: int):
    slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    hits = np.where(slice_curr == int(step_idx))[0]
    if len(hits):
        return int(hits[0])
    return int(max(0, min(int(step_idx), len(trajectory["pair_curr_airfoils_np"]) - 1)))


def plot_model_b_step_chain(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    *,
    ensure_dir_fn,
    normalize_conditions_fn,
    build_condition_tensor_fn,
    normalize_delta_fn,
    denormalize_delta_fn,
    decode_latents_fn,
    warm_start_head,
    predict_warm_start_initial_state_fn,
    renorm_airfoil_fn,
    step_compression: int,
    filename: str = "bezier_model_b_step_chain.png",
    forward_title_prefix: str = "forward",
    backward_title_prefix: str = "reverse",
    step_indices=(0, 5),
    forward_steps=(0, 25, 100, 299),
    backward_steps=(299, 100, 25, 0),
):
    ensure_dir_fn(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    columns_per_row = 2 + len(forward_steps) + len(backward_steps) + 2
    fig, ax = plt.subplots(
        2 * len(step_indices),
        columns_per_row,
        figsize=(2.55 * columns_per_row, 4.7 * len(step_indices)),
    )
    if len(step_indices) == 1:
        ax = np.asarray(ax).reshape(2, columns_per_row)

    unet.eval()
    bae_model.eval()
    for row_idx, step_idx in enumerate(step_indices):
        pair_idx = _find_pair_index_for_step(trajectory, step_idx)
        curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
        next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
        c_curr = normalize_conditions_fn(trajectory["pair_conditions_np"][pair_idx:pair_idx + 1])
        c_next = normalize_conditions_fn(trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1])
        c = torch.from_numpy(build_condition_tensor_fn(c_curr, c_next)).to(device).float()

        with torch.no_grad():
            old_auto_batch = getattr(bae_model, "auto_batch", False)
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(True)
            curr_xy = torch.from_numpy(curr_xy_np).to(device)
            next_xy = torch.from_numpy(next_xy_np).to(device)
            z_curr = bae_model.encode(curr_xy, z_ae_mode=True, scale_input=True)
            z_next = bae_model.encode(next_xy, z_ae_mode=True, scale_input=True)
            curr_recon, _, _ = bae_model.decode_z(z_curr, z_ae_mode=True, denormalize_output=True, normalized_data=False)
            delta_true_norm = normalize_delta_fn(z_next - z_curr, delta_mean_t, delta_scale_t)
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(old_auto_batch)

        forward_items = []
        for t_value in forward_steps:
            t_i = min(max(int(t_value), 0), sampler.T - 1)
            t = torch.tensor([t_i], device=device, dtype=torch.long)
            with torch.no_grad():
                noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(
                    delta_true_norm,
                    t,
                    device=device,
                    noise_std=sampler.noise_std_x,
                )
                noisy_latent = z_curr + denormalize_delta_fn(torch.clamp(noisy_delta, 0.0, 1.0), delta_mean_t, delta_scale_t)
            noisy_xy = decode_latents_fn(bae_model, noisy_latent.detach().cpu().numpy(), device=device)
            forward_items.append(
                (f"{forward_title_prefix} t={int(t_value)}", renorm_airfoil_fn(noisy_xy[0]), noisy_delta[0].detach().cpu().numpy())
            )

        with torch.no_grad():
            delta_init, alpha_init = predict_warm_start_initial_state_fn(
                warm_start_head=warm_start_head,
                z_curr=z_curr,
                c=c,
                sampler=sampler,
                rng=None,
            )
            delta_pred_norm, _, reverse_snapshots = _sample_delta_chain_snapshots(
                unet=unet,
                sampler=sampler,
                c=c,
                z_curr=z_curr,
                requested_steps=backward_steps,
                device=device,
                delta_init=delta_init,
                alpha_init=alpha_init,
            )
            z_generated = z_curr + denormalize_delta_fn(torch.clamp(delta_pred_norm, 0.0, 1.0), delta_mean_t, delta_scale_t)

        backward_items = []
        for t_value in backward_steps:
            t_i = min(max(int(t_value), 0), sampler.T - 1)
            snap = reverse_snapshots.get(t_i)
            if snap is None:
                continue
            delta_snap = snap["delta"]
            z_snap = z_curr + denormalize_delta_fn(torch.clamp(delta_snap, 0.0, 1.0), delta_mean_t, delta_scale_t)
            snap_xy = decode_latents_fn(bae_model, z_snap.detach().cpu().numpy(), device=device)
            backward_items.append(
                (f"{backward_title_prefix} t={int(t_value)}", renorm_airfoil_fn(snap_xy[0]), delta_snap[0].detach().cpu().numpy())
            )

        generated_xy = decode_latents_fn(bae_model, z_generated.detach().cpu().numpy(), device=device)
        delta_generated_norm = normalize_delta_fn(z_generated - z_curr, delta_mean_t, delta_scale_t)
        row_title = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx]) if "pair_slice_curr_np" in trajectory else int(step_idx)
        next_title = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx]) if "pair_slice_next_np" in trajectory else row_title + step_compression
        columns = [
            (f"x_{row_title} current", renorm_airfoil_fn(curr_xy_np[0]), z_curr[0].detach().cpu().numpy(), "black"),
            ("encoded", renorm_airfoil_fn(curr_recon[0].detach().cpu().numpy()), delta_true_norm[0].detach().cpu().numpy(), "#9467bd"),
        ]
        columns.extend([(title, xy, heat, "#9467bd") for title, xy, heat in forward_items])
        columns.extend([(title, xy, heat, "#9467bd") for title, xy, heat in backward_items])
        columns.extend(
            [
                (f"generated x_{next_title}", renorm_airfoil_fn(generated_xy[0]), delta_generated_norm[0].detach().cpu().numpy(), "#9467bd"),
                (f"target next x_{next_title}", renorm_airfoil_fn(next_xy_np[0]), delta_true_norm[0].detach().cpu().numpy(), "black"),
            ]
        )

        airfoil_row = 2 * row_idx
        heatmap_row = airfoil_row + 1
        for col_idx, (title, xy, heatmap, color) in enumerate(columns):
            _plot_airfoil(ax[airfoil_row, col_idx], xy, color=color)
            ax[airfoil_row, col_idx].set_title(title)
            _plot_latent_heatmap(ax[heatmap_row, col_idx], heatmap, title="gradient map")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_true_vs_generated(
    init_xy,
    target_xy,
    gen_xy,
    alpha_true,
    alpha_pred,
    plot_dir: Path,
    ensure_dir_fn,
    *,
    filename: str = "true_vs_generated_bezier_model_b.png",
    selected_indices=None,
    titles=("initial", "target final", "generated final"),
):
    ensure_dir_fn(plot_dir)
    if selected_indices is None:
        selected_indices = [idx for idx in [108, 67, 139, 42, 13] if idx < len(target_xy)]
        if not selected_indices:
            selected_indices = list(range(min(5, len(target_xy))))
    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.4 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(selected_indices):
        for col, (xy, title, color) in enumerate(
            [
                (init_xy[idx], str(titles[0]), "black"),
                (target_xy[idx], str(titles[1]), "black"),
                (gen_xy[idx], str(titles[2]), "#9467bd"),
            ]
        ):
            axis = ax[row, col]
            axis.plot(xy[0], xy[1], color=color, linewidth=1.2)
            axis.set_title(title)
            axis.set_aspect("equal", adjustable="box")
            axis.axis("off")
        ax[row, 2].text(
            0.02,
            0.95,
            f"alpha true={float(alpha_true[idx]):.3f}\nalpha gen={float(alpha_pred[idx]):.3f}",
            transform=ax[row, 2].transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)
