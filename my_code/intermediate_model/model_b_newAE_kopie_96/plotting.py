"""
plotting.py — Alle Plot-Funktionen für model_b_onestep
=======================================================

'import model as M' erscheint NICHT auf Modul-Ebene, weil model.py seinerseits
plotting importiert (zirkulärer Import wäre unvermeidbar). Stattdessen importiert
jede Plot-Funktion model als ersten Schritt — Python's sys.modules-Cache macht
das nach dem ersten Import praktisch kostenfrei (nur ein Dict-Lookup).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from metrics import renorm_airfoil


# ---------------------------------------------------------------------------
# Lokale Plot-Konstanten (gehören zum Plotting, nicht zu model.py)
# ---------------------------------------------------------------------------

AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


# ---------------------------------------------------------------------------
# Private Helpers (kein M-Import nötig)
# ---------------------------------------------------------------------------

def _latent_to_2d(latent):
    """Reshape a latent tensor/array to 2D for imshow (identical to model_a)."""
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
    """Plasma latent heatmap — same colormap/normalization as model_a_newAE_kopie_new_96."""
    arr = _latent_to_2d(latent)
    vmax = float(np.max(np.abs(arr))) if arr.size > 0 else 1.0
    if vmax < 1e-8:
        vmax = 1.0
    im = ax.imshow(arr, aspect="auto", cmap="plasma", vmin=-vmax, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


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


def _airfoil_rmse(xy_a, xy_b) -> float:
    a = renorm_airfoil(np.asarray(xy_a, dtype=np.float32))
    b = renorm_airfoil(np.asarray(xy_b, dtype=np.float32))
    if a is None or b is None or a.shape != b.shape:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------------------
# Loss-History Plot
# ---------------------------------------------------------------------------

def plot_model_b_loss_history(history, plot_dir: Path):
    import model as M  # lazy: sys.modules-Cache nach erstem Import
    M.ensure_dir(plot_dir)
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
    ax.set_title("Bezier Model B Train vs Test Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "train_test_loss_plot_ddm.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Case-Step Debug Plot (ohne Heatmaps — _plot_latent_heatmap entfernt)
# ---------------------------------------------------------------------------

def plot_case_step_debug(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int,
    step_indices=(0, 5, 10, 15),
    filename: str | None = None,
):
    import model as M  # lazy: sys.modules-Cache nach erstem Import
    M.ensure_dir(plot_dir)
    filename = filename or f"case{int(case_num)}_step_debug.png"
    pair_slice_curr = np.asarray(trajectory.get("pair_slice_curr_np", []), dtype=np.int64)
    pair_case_nums = np.asarray(trajectory.get("pair_case_nums_np", []), dtype=np.int64)
    row_payloads = []
    for step_idx in step_indices:
        pair_indices = np.where((pair_slice_curr == int(step_idx)) & (pair_case_nums == int(case_num)))[0]
        if len(pair_indices) == 0:
            continue
        pair_idx = int(pair_indices[0])
        M.set_seed(M.SEED + int(case_num) + int(step_idx))
        rows, arrays = M.evaluate_pair_indices(bae_model, unet, sampler, trajectory, norm_stats, device, [pair_idx])

        curr_xy = renorm_airfoil(trajectory["pair_curr_airfoils_np"][pair_idx])
        target_xy = arrays["target_xy"][0]
        gen_xy = arrays["gen_xy"][0]
        row_payloads.append((rows[0], curr_xy, target_xy, gen_xy))

    if not row_payloads:
        return None

    col_titles = ["current", "target next", "generated next"]
    fig, ax = plt.subplots(len(row_payloads), len(col_titles), figsize=(9, 2.7 * len(row_payloads)))
    if len(row_payloads) == 1:
        ax = np.asarray([ax])

    for row_idx, (row, curr_xy, target_xy, gen_xy) in enumerate(row_payloads):
        row_label = (
            f"x_{int(row['step_curr'])}->x_{int(row['step_next'])} | "
            f"xy={row['xy_mse']:.2e}, base={row['xy_baseline_mse']:.2e}, "
            f"impr={100.0 * row['xy_improvement_ratio']:.1f}%, "
            f"dcos={row['delta_cosine']:.2f}, dmag={row['delta_norm_l2_ratio']:.2f}, "
            f"aoa_err={row['aoa_error']:.2f}"
        )
        airfoil_items = [
            (curr_xy, "black"),
            (target_xy, "black"),
            (gen_xy, "#9467bd"),
        ]
        for col_idx, (xy, color) in enumerate(airfoil_items):
            _plot_airfoil(ax[row_idx, col_idx], xy, color=color, linewidth=1.6)
            ax[row_idx, col_idx].set_title(col_titles[col_idx])
        ax[row_idx, 0].text(
            -0.02,
            1.18,
            row_label,
            transform=ax[row_idx, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            color="black",
        )

    plt.tight_layout()
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return str(out_path)


# ---------------------------------------------------------------------------
# Training-Chain Plot (forward diffusion + reverse von q(true delta))
# ---------------------------------------------------------------------------

def plot_step_chain(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int | None = None,
    step_indices=(0, 5, 10),
    forward_steps=None,
    reverse_steps=None,
    filename: str = "chainplot_training.png",
):
    import model as M  # lazy: sys.modules-Cache nach erstem Import
    M.ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return None

    step_indices = tuple(step_indices)[:3]
    if not step_indices:
        return None

    T = int(sampler.T)
    if forward_steps is None:
        forward_steps = (0, T // 3, 2 * T // 3, T - 1)
    if reverse_steps is None:
        reverse_steps = (T - 1, 2 * T // 3, T // 3)
    fwd_list = M._resolve_chain_step_list(forward_steps, T)
    rev_list = M._resolve_chain_step_list(reverse_steps, T)

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    n_cols = 1 + len(fwd_list) + len(rev_list) + 2
    n_rows = len(step_indices)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        ax = np.asarray(ax).reshape(1, n_cols)

    unet.eval()
    bae_model.eval()
    chain_index_rows = []
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = M._find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            sc_arr_cp = trajectory.get("pair_step_compressions_np")
            sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
            c_np = M.build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
                step_compressions_np=sc_cp,
            )
            c = torch.from_numpy(c_np).to(device).float()
            slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
            slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])

            with torch.no_grad():
                z_curr_np = M.encode_airfoils(bae_model, curr_xy_np, device=device)
                z_next_np = M.encode_airfoils(bae_model, next_xy_np, device=device)
                z_curr = torch.from_numpy(z_curr_np).to(device).float()
                z_next = torch.from_numpy(z_next_np).to(device).float()
                reference_xys = M.decode_latents(
                    bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device
                )
                curr_ae_xy = reference_xys[0]
                target_ae_xy = reference_xys[1]
                target_true_norm = M.normalize_delta(M.true_delta_from_z(z_curr, z_next), delta_mean_t, delta_scale_t)

                fwd_xys = {}
                fwd_noisy_targets = {}
                for t_value in fwd_list:
                    if int(t_value) == 0:
                        noisy_target = target_true_norm.detach().clone()
                    else:
                        t = torch.tensor([t_value], device=device, dtype=torch.long)
                        noisy_target, _ = sampler.schedule_x.forward_diffusion_sample(
                            target_true_norm, t, device=device, noise_std=sampler.noise_std_x,
                        )
                    fwd_noisy_targets[int(t_value)] = noisy_target.detach().clone()
                    z_noisy = M.predicted_delta_to_z_next(noisy_target, z_curr, delta_mean_t, delta_scale_t)
                    fwd_xys[t_value] = M.decode_latents(bae_model, z_noisy.detach().cpu().numpy(), device=device)[0]

                start_t = T - 1
                if start_t not in fwd_noisy_targets:
                    t = torch.tensor([start_t], device=device, dtype=torch.long)
                    fwd_noisy_targets[start_t], _ = sampler.schedule_x.forward_diffusion_sample(
                        target_true_norm, t, device=device, noise_std=sampler.noise_std_x,
                    )
                inference_init = fwd_noisy_targets[start_t]
                pred_norm, _, snapshots = M._sample_chain_snapshots(
                    unet=unet, sampler=sampler, c=c, z_curr=z_curr,
                    requested_steps=rev_list, device=device,
                    start_from=inference_init, init_noise_std=0.0,
                )
                z_gen = M.predicted_delta_to_z_next(pred_norm, z_curr, delta_mean_t, delta_scale_t)
                gen_xy = M.decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                delta_true_raw = z_next - z_curr
                delta_pred_raw = z_gen - z_curr
                latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                real_start = M._build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                real_alpha_start = sampler.noise_std_alpha * torch.randn((1, 1), device=device)
                real_pred_norm, _ = M._sample_reverse(
                    unet, sampler, real_start, real_alpha_start, c, z_curr, T=sampler.T
                )
                real_z_gen = M.predicted_delta_to_z_next(real_pred_norm, z_curr, delta_mean_t, delta_scale_t)
                real_delta_pred_raw = real_z_gen - z_curr
                real_latent_mse = torch.mean((real_z_gen - z_next) ** 2).item()
                real_deltazmse = torch.mean((real_delta_pred_raw - delta_true_raw) ** 2).item()
                target_delta_clamp_frac = (
                    ((target_true_norm <= 0.0) | (target_true_norm >= 1.0)).float().mean().item()
                )
                chain_index_rows.append(
                    {
                        "row_index": int(row_idx),
                        "case_num": None if case_num is None else int(case_num),
                        "pair_index": int(pair_idx),
                        "step_curr": int(slice_curr_actual),
                        "step_next": int(slice_next_actual),
                        "current_plot_source": "AE decode(encode(pair_curr_airfoils_np[pair_index]))",
                        "generated_plot_source": "AE decode(z_curr + predicted_delta)",
                        "target_plot_source": "AE decode(encode(pair_next_airfoils_np[pair_index]))",
                        "generated_label": f"AE generated x_{slice_next_actual}",
                        "target_label": f"AE target x_{slice_next_actual}",
                        "raw_current_to_ae_current_rmse": _airfoil_rmse(curr_xy_np[0], curr_ae_xy),
                        "raw_target_to_ae_target_rmse": _airfoil_rmse(next_xy_np[0], target_ae_xy),
                        "fwd_t0_to_ae_target_rmse": (
                            _airfoil_rmse(fwd_xys[0], target_ae_xy) if 0 in fwd_xys else float("nan")
                        ),
                        "target_delta_norm_clamp_frac": float(target_delta_clamp_frac),
                        "visible_chain_start_mode": "debug_forward_noised_true_delta",
                        "latent_mse": float(latent_mse),
                        "deltazmse": float(deltazmse),
                        "real_inference_start_mode": "random_delta_noise",
                        "real_inference_latent_mse": float(real_latent_mse),
                        "real_inference_deltazmse": float(real_deltazmse),
                    }
                )

                rev_xys = {}
                for t_value in rev_list:
                    snap = snapshots.get(int(t_value))
                    if snap is None:
                        rev_xys[t_value] = None
                        continue
                    z_snap = M.predicted_delta_to_z_next(snap["delta"], z_curr, delta_mean_t, delta_scale_t)
                    rev_xys[t_value] = M.decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)[0]

            columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
            for t_value in fwd_list:
                fwd_label = "model target t=0" if int(t_value) == 0 else f"fwd t={t_value}"
                columns.append((fwd_label, renorm_airfoil(fwd_xys[t_value]), "#9467bd"))
            for t_value in rev_list:
                xy = rev_xys[t_value]
                rev_label = f"rev start t={t_value}" if int(t_value) == sampler.T - 1 else f"rev t={t_value}"
                columns.append((rev_label, renorm_airfoil(xy) if xy is not None else None, "#9467bd"))
            columns.append((f"AE generated x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
            columns.append((f"AE target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))

            for col_idx, (title, xy, color) in enumerate(columns):
                axis = ax[row_idx, col_idx]
                if xy is not None:
                    axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                axis.set_title(title, fontsize=9)
                axis.set_aspect("equal", adjustable="box")
                axis.axis("off")
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    fig.suptitle(
        f"Latent debug chain from q(true delta), not inference | {M.RUN_VARIANT_TAG} | case {case_num}",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    chain_index_path = plot_dir / "chainplot_index_training.json"
    M.save_json(
        {
            "metric_definition": (
                "Per visible chain-plot row. latent_mse and deltazmse measure the plotted debug "
                "denoising chain, which starts from q(true_delta_z, T-1). real_inference_* uses "
                "the actual random-delta-noise start used by normal one-step evaluation."
            ),
            "run_variant_tag": M.RUN_VARIANT_TAG,
            "visible_airfoil_space": (
                "AE-decoded latent geometry. Current, intermediate, generated, and target panels "
                "are all decoded from latent values; raw-data reconstruction RMSE is recorded per row."
            ),
            "plot": str(out_path.name),
            "rows": chain_index_rows,
        },
        chain_index_path,
    )
    return out_path


# ---------------------------------------------------------------------------
# Inference-Chain Plot (echte Reverse Diffusion / DDIM)
# ---------------------------------------------------------------------------

def plot_step_chain_inference(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int | None = None,
    step_indices=(0, 5, 10),
    reverse_steps=None,
    forward_steps=None,
    ddim_steps=None,
    filename: str = "chainplot_inference.png",
):
    """Real inference chain in AE-decoded latent geometry: random prior -> generated next."""
    import model as M  # lazy: sys.modules-Cache nach erstem Import
    M.ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return None

    step_indices = tuple(step_indices)[:3]
    if not step_indices:
        return None

    T = int(sampler.T)
    if forward_steps is None:
        forward_steps = (0, 5, 350, 999)   # uniform layout with model_a chainplot (forward 0,5,350,999)
    fwd_list = M._resolve_chain_step_list(forward_steps, T)

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    if M.AOA_TARGET_MODE == "delta_x0":
        if ddim_steps is None:
            ddim_steps = M.ROLLOUT_DDIM_CANDIDATE_STEPS
        ddim_steps = int(ddim_steps)
        alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
        alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
        n_rev = 3
        n_cols_d = 1 + len(fwd_list) + n_rev + 2
        n_rows = len(step_indices)
        # 2 rows per step: airfoils on top, latent heatmaps below (uniform with model_a)
        fig, ax = plt.subplots(2 * n_rows, n_cols_d, figsize=(2.4 * n_cols_d, 2.6 * 2 * n_rows))
        ax = np.asarray(ax).reshape(2 * n_rows, n_cols_d)
        inference_index_rows = []
        unet.eval()
        bae_model.eval()
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(True)
        try:
            for row_idx, step_idx in enumerate(step_indices):
                pair_idx = M._find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
                curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
                next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
                sc_arr_cp = trajectory.get("pair_step_compressions_np")
                sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
                c_np = M.build_condition_inputs(
                    trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                    trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                    trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                    trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                    max_slice=max_slice,
                    step_compressions_np=sc_cp,
                )
                c = torch.from_numpy(c_np).to(device).float()
                slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
                slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])
                alpha_curr_raw = torch.from_numpy(
                    np.asarray(trajectory["pair_alpha_np"][pair_idx:pair_idx + 1], dtype=np.float32).reshape(1, 1)
                ).to(device)
                alpha_input_d = M.normalize_alpha_tensor(alpha_curr_raw, alpha_mean_t, alpha_scale_t)
                with torch.no_grad():
                    z_curr_np = M.encode_airfoils(bae_model, curr_xy_np, device=device)
                    z_next_np = M.encode_airfoils(bae_model, next_xy_np, device=device)
                    z_curr = torch.from_numpy(z_curr_np).to(device).float()
                    z_next = torch.from_numpy(z_next_np).to(device).float()
                    reference_xys = M.decode_latents(bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device)
                    curr_ae_xy = reference_xys[0]
                    target_ae_xy = reference_xys[1]
                    delta_true_norm = M.normalize_delta(M.true_delta_from_z(z_curr, z_next), delta_mean_t, delta_scale_t)
                    fwd_xys = {}
                    fwd_zs = {}
                    for t_value in fwd_list:
                        if int(t_value) == 0:
                            noisy_delta = delta_true_norm.detach().clone()
                        else:
                            t_ten = torch.tensor([t_value], device=device, dtype=torch.long)
                            noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(
                                delta_true_norm, t_ten, device=device, noise_std=sampler.noise_std_x,
                            )
                        z_noisy = M.predicted_delta_to_z_next(noisy_delta, z_curr, delta_mean_t, delta_scale_t)
                        z_noisy_np = z_noisy.detach().cpu().numpy()
                        fwd_xys[t_value] = M.decode_latents(bae_model, z_noisy_np, device=device)[0]
                        fwd_zs[t_value] = z_noisy_np[0]
                    noise_delta = M._build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                    # Run DDIM and capture intermediate x snapshots (start, 1/3, 2/3 of chain)
                    ddim_pred_norm, _, ddim_snapshots = M._sample_ddim_x0(
                        unet, sampler, noise_delta, alpha_input_d, c, z_curr,
                        num_steps=ddim_steps, return_snapshots=True,
                    )
                    # Decode snapshots: noisy delta state at those timesteps
                    rev_t_list = sorted(ddim_snapshots.keys(), reverse=True)  # high t → low t
                    rev_xys = {}
                    rev_zs = {}
                    for t_val in rev_t_list:
                        snap_x = ddim_snapshots[t_val]
                        z_snap = M.predicted_delta_to_z_next(snap_x, z_curr, delta_mean_t, delta_scale_t)
                        z_snap_np = z_snap.detach().cpu().numpy()
                        rev_xys[t_val] = M.decode_latents(bae_model, z_snap_np, device=device)[0]
                        rev_zs[t_val] = z_snap_np[0]
                    z_gen = M.predicted_delta_to_z_next(ddim_pred_norm, z_curr, delta_mean_t, delta_scale_t)
                    z_gen_np = z_gen.detach().cpu().numpy()
                    gen_xy = M.decode_latents(bae_model, z_gen_np, device=device)
                    delta_true_raw = z_next - z_curr
                    delta_pred_raw = z_gen - z_curr
                    latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                    deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                    pred_delta_l2 = torch.linalg.vector_norm(delta_pred_raw.flatten(1), dim=1)
                    true_delta_l2 = torch.linalg.vector_norm(delta_true_raw.flatten(1), dim=1)
                    delta_cosine = torch.sum(
                        delta_pred_raw.flatten(1) * delta_true_raw.flatten(1), dim=1
                    ) / torch.clamp(pred_delta_l2 * true_delta_l2, min=1e-12)
                    pred_clamp_frac = ((ddim_pred_norm < 0.0) | (ddim_pred_norm > 1.0)).float().mean().item()
                    inference_index_rows.append({
                        "row_index": int(row_idx),
                        "case_num": None if case_num is None else int(case_num),
                        "pair_index": int(pair_idx),
                        "step_curr": int(slice_curr_actual),
                        "step_next": int(slice_next_actual),
                        "inference_mode": f"ddim_x0_{ddim_steps}steps",
                        "rev_snapshot_timesteps": rev_t_list,
                        "latent_mse": float(latent_mse),
                        "deltazmse": float(deltazmse),
                        "true_delta_raw_l2": float(true_delta_l2.item()),
                        "pred_delta_raw_l2": float(pred_delta_l2.item()),
                        "delta_raw_l2_ratio": float((pred_delta_l2 / torch.clamp(true_delta_l2, min=1e-12)).item()),
                        "delta_cosine": float(delta_cosine.item()),
                        "pred_norm_clamp_frac": float(pred_clamp_frac),
                    })
                columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black", z_curr_np[0])]
                for t_value in fwd_list:
                    fwd_label = "delta t=0" if int(t_value) == 0 else f"fwd t={t_value}"
                    columns.append((fwd_label, renorm_airfoil(fwd_xys[t_value]), "#2ca02c", fwd_zs[t_value]))
                for t_val in rev_t_list:
                    rev_label = f"rev start t={t_val}" if t_val == max(rev_t_list) else f"rev t={t_val}"
                    columns.append((rev_label, renorm_airfoil(rev_xys[t_val]), "#9467bd", rev_zs[t_val]))
                columns.append((f"ddim_{ddim_steps}s x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd", z_gen_np[0]))
                columns.append((f"target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black", z_next_np[0]))
                air_row = 2 * row_idx
                heat_row = 2 * row_idx + 1
                for col_idx, (title, xy, color, latent) in enumerate(columns):
                    axis = ax[air_row, col_idx]
                    if xy is not None:
                        axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                    axis.set_title(title, fontsize=9)
                    axis.set_aspect("equal", adjustable="box")
                    axis.axis("off")
                    _plot_latent_heatmap(ax[heat_row, col_idx], latent, title="latent map")
        finally:
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(old_auto_batch)
        fig.suptitle(f"DDIM reverse diffusion ({ddim_steps} steps) | {M.RUN_VARIANT_TAG} | case {case_num}", fontsize=10)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        out_path = plot_dir / filename
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
        M.save_json(
            {
                "metric_definition": f"DDIM iterative chain ({ddim_steps} steps). Green=fwd diffusion of true delta; red=DDIM noise start; purple=generated.",
                "run_variant_tag": M.RUN_VARIANT_TAG,
                "ddim_steps": ddim_steps,
                "plot": str(out_path.name),
                "rows": inference_index_rows,
            },
            plot_dir / "chainplot_inference_index.json",
        )
        return out_path

    if reverse_steps is None:
        reverse_steps = (T - 1, 2 * T // 3, T // 3)
    rev_list = M._resolve_chain_step_list(reverse_steps, T)

    n_cols = 1 + len(rev_list) + 2
    n_rows = len(step_indices)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        ax = np.asarray(ax).reshape(1, n_cols)

    inference_index_rows = []
    unet.eval()
    bae_model.eval()
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = M._find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            sc_arr_cp = trajectory.get("pair_step_compressions_np")
            sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
            c_np = M.build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
                step_compressions_np=sc_cp,
            )
            c = torch.from_numpy(c_np).to(device).float()
            slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
            slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])

            with torch.no_grad():
                z_curr_np = M.encode_airfoils(bae_model, curr_xy_np, device=device)
                z_next_np = M.encode_airfoils(bae_model, next_xy_np, device=device)
                z_curr = torch.from_numpy(z_curr_np).to(device).float()
                z_next = torch.from_numpy(z_next_np).to(device).float()
                reference_xys = M.decode_latents(
                    bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device
                )
                curr_ae_xy = reference_xys[0]
                target_ae_xy = reference_xys[1]
                start_delta = M._build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                pred_norm, _, snapshots = M._sample_chain_snapshots(
                    unet=unet,
                    sampler=sampler,
                    c=c,
                    z_curr=z_curr,
                    requested_steps=rev_list,
                    device=device,
                    start_from=start_delta,
                    init_noise_std=0.0,
                )
                z_gen = M.predicted_delta_to_z_next(pred_norm, z_curr, delta_mean_t, delta_scale_t)
                gen_xy = M.decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                delta_true_raw = z_next - z_curr
                delta_pred_raw = z_gen - z_curr
                true_delta_l2 = torch.linalg.vector_norm(delta_true_raw.flatten(1), dim=1)
                pred_delta_l2 = torch.linalg.vector_norm(delta_pred_raw.flatten(1), dim=1)
                delta_raw_l2_ratio = pred_delta_l2 / torch.clamp(true_delta_l2, min=1e-12)
                delta_cosine = torch.sum(
                    delta_pred_raw.flatten(1) * delta_true_raw.flatten(1), dim=1
                ) / torch.clamp(pred_delta_l2 * true_delta_l2, min=1e-12)
                latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                pred_clamp_frac = ((pred_norm < 0.0) | (pred_norm > 1.0)).float().mean().item()

                rev_xys = {}
                for t_value in rev_list:
                    snap = snapshots.get(int(t_value))
                    if snap is None:
                        rev_xys[t_value] = None
                        continue
                    z_snap = M.predicted_delta_to_z_next(snap["delta"], z_curr, delta_mean_t, delta_scale_t)
                    rev_xys[t_value] = M.decode_latents(bae_model, z_snap.detach().cpu().numpy(), device=device)[0]

                inference_index_rows.append(
                    {
                        "row_index": int(row_idx),
                        "case_num": None if case_num is None else int(case_num),
                        "pair_index": int(pair_idx),
                        "step_curr": int(slice_curr_actual),
                        "step_next": int(slice_next_actual),
                        "current_plot_source": "AE decode(encode(pair_curr_airfoils_np[pair_index]))",
                        "generated_plot_source": "AE decode(z_curr + predicted_delta)",
                        "target_plot_source": "AE decode(encode(pair_next_airfoils_np[pair_index]))",
                        "raw_current_to_ae_current_rmse": _airfoil_rmse(curr_xy_np[0], curr_ae_xy),
                        "raw_target_to_ae_target_rmse": _airfoil_rmse(next_xy_np[0], target_ae_xy),
                        "start_mode": f"{sampler.noise_std_x} * N(0,1)",
                        "latent_mse": float(latent_mse),
                        "deltazmse": float(deltazmse),
                        "true_delta_raw_l2": float(true_delta_l2.item()),
                        "pred_delta_raw_l2": float(pred_delta_l2.item()),
                        "delta_raw_l2_ratio": float(delta_raw_l2_ratio.item()),
                        "delta_cosine": float(delta_cosine.item()),
                        "pred_norm_clamp_frac": float(pred_clamp_frac),
                    }
                )

            columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
            for t_value in rev_list:
                xy = rev_xys[t_value]
                rev_label = f"rev start t={t_value}" if int(t_value) == sampler.T - 1 else f"rev t={t_value}"
                columns.append((rev_label, renorm_airfoil(xy) if xy is not None else None, "#9467bd"))
            columns.append((f"AE generated x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
            columns.append((f"AE target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))

            for col_idx, (title, xy, color) in enumerate(columns):
                axis = ax[row_idx, col_idx]
                if xy is not None:
                    axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                axis.set_title(title, fontsize=9)
                axis.set_aspect("equal", adjustable="box")
                axis.axis("off")
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    fig.suptitle(f"Real inference chain | {M.RUN_VARIANT_TAG} | case {case_num}", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    M.save_json(
        {
            "metric_definition": "Real inference chain plot: reverse starts from random delta prior, not noised true delta.",
            "run_variant_tag": M.RUN_VARIANT_TAG,
            "visible_airfoil_space": (
                "AE-decoded latent geometry. Current, generated, and target panels are decoded "
                "from latent values; raw-data reconstruction RMSE is recorded per row."
            ),
            "plot": str(out_path.name),
            "rows": inference_index_rows,
        },
        plot_dir / "chainplot_inference_index.json",
    )
    return out_path


# ---------------------------------------------------------------------------
# Direct-Jump Plot (terminal_x0, kein Reverse-Chain)
# ---------------------------------------------------------------------------

def plot_step_chain_direct_jump(
    bae_model,
    unet,
    sampler,
    trajectory,
    norm_stats,
    device: str,
    plot_dir: Path,
    case_num: int | None = None,
    step_indices=(0, 5, 10),
    forward_steps=None,
    filename: str = "chainplot_direct_jump.png",
):
    """Direct-jump inference: initial | fwd... | [empty×3] | generated | target.

    Single terminal x0 call (no reverse diffusion). Only defined for delta_x0 mode.
    """
    import model as M  # lazy: sys.modules-Cache nach erstem Import
    if M.AOA_TARGET_MODE != "delta_x0":
        return None
    M.ensure_dir(plot_dir)
    if len(trajectory["pair_curr_airfoils_np"]) == 0:
        return None
    step_indices = tuple(step_indices)[:3]
    if not step_indices:
        return None

    T = int(sampler.T)
    if forward_steps is None:
        forward_steps = (0, 100, 350, 500, 750)   # t=100 leicht verrauscht; t=750 ≈ DDIM-Startpunkt
    fwd_list = M._resolve_chain_step_list(forward_steps, T)

    delta_mean_t = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale_t = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean_t = torch.from_numpy(np.asarray(norm_stats["alpha_mean"], dtype=np.float32)).to(device).view(1, 1)
    alpha_scale_t = torch.from_numpy(np.asarray(norm_stats["alpha_scale"], dtype=np.float32)).to(device).view(1, 1)
    max_slice = int(np.max(trajectory.get("pair_slice_next_np", trajectory.get("pair_slice_curr_np", np.asarray([1], dtype=np.int64)))))

    n_empty = 3
    n_cols = 1 + len(fwd_list) + n_empty + 2
    n_rows = len(step_indices)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    if n_rows == 1:
        ax = np.asarray(ax).reshape(1, n_cols)

    index_rows = []
    unet.eval()
    bae_model.eval()
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    try:
        for row_idx, step_idx in enumerate(step_indices):
            pair_idx = M._find_pair_index_for_step(trajectory, step_idx, case_num=case_num)
            curr_xy_np = np.asarray(trajectory["pair_curr_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            next_xy_np = np.asarray(trajectory["pair_next_airfoils_np"][pair_idx:pair_idx + 1], dtype=np.float32)
            sc_arr_cp = trajectory.get("pair_step_compressions_np")
            sc_cp = None if sc_arr_cp is None else np.asarray(sc_arr_cp)[pair_idx:pair_idx + 1]
            c_np = M.build_condition_inputs(
                trajectory["pair_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_next_conditions_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_curr_np"][pair_idx:pair_idx + 1],
                trajectory["pair_slice_next_np"][pair_idx:pair_idx + 1],
                max_slice=max_slice,
                step_compressions_np=sc_cp,
            )
            c = torch.from_numpy(c_np).to(device).float()
            slice_curr_actual = int(np.asarray(trajectory["pair_slice_curr_np"])[pair_idx])
            slice_next_actual = int(np.asarray(trajectory["pair_slice_next_np"])[pair_idx])
            alpha_curr_raw = torch.from_numpy(
                np.asarray(trajectory["pair_alpha_np"][pair_idx:pair_idx + 1], dtype=np.float32).reshape(1, 1)
            ).to(device)
            alpha_input = M.normalize_alpha_tensor(alpha_curr_raw, alpha_mean_t, alpha_scale_t)
            with torch.no_grad():
                z_curr_np = M.encode_airfoils(bae_model, curr_xy_np, device=device)
                z_next_np = M.encode_airfoils(bae_model, next_xy_np, device=device)
                z_curr = torch.from_numpy(z_curr_np).to(device).float()
                z_next = torch.from_numpy(z_next_np).to(device).float()
                reference_xys = M.decode_latents(bae_model, np.concatenate([z_curr_np, z_next_np], axis=0), device=device)
                curr_ae_xy = reference_xys[0]
                target_ae_xy = reference_xys[1]
                delta_true_norm = M.normalize_delta(M.true_delta_from_z(z_curr, z_next), delta_mean_t, delta_scale_t)
                fwd_xys = {}
                for t_value in fwd_list:
                    if int(t_value) == 0:
                        noisy_delta = delta_true_norm.detach().clone()
                    else:
                        t_ten = torch.tensor([t_value], device=device, dtype=torch.long)
                        noisy_delta, _ = sampler.schedule_x.forward_diffusion_sample(
                            delta_true_norm, t_ten, device=device, noise_std=sampler.noise_std_x,
                        )
                    z_noisy = M.predicted_delta_to_z_next(noisy_delta, z_curr, delta_mean_t, delta_scale_t)
                    fwd_xys[t_value] = M.decode_latents(bae_model, z_noisy.detach().cpu().numpy(), device=device)[0]
                noise_delta = M._build_initial_noise(sampler, z_curr, delta_mean_t, delta_scale_t, device)
                terminal_t = torch.full((1,), sampler.T - 1, device=device, dtype=torch.long)
                pred_norm, _ = unet.infer(noise_delta, alpha_input, c, z_curr, terminal_t)
                z_gen = M.predicted_delta_to_z_next(pred_norm, z_curr, delta_mean_t, delta_scale_t)
                gen_xy = M.decode_latents(bae_model, z_gen.detach().cpu().numpy(), device=device)
                delta_true_raw = z_next - z_curr
                delta_pred_raw = z_gen - z_curr
                latent_mse = torch.mean((z_gen - z_next) ** 2).item()
                deltazmse = torch.mean((delta_pred_raw - delta_true_raw) ** 2).item()
                pred_delta_l2 = torch.linalg.vector_norm(delta_pred_raw.flatten(1), dim=1)
                true_delta_l2 = torch.linalg.vector_norm(delta_true_raw.flatten(1), dim=1)
                delta_cosine = torch.sum(
                    delta_pred_raw.flatten(1) * delta_true_raw.flatten(1), dim=1
                ) / torch.clamp(pred_delta_l2 * true_delta_l2, min=1e-12)
                pred_clamp_frac = ((pred_norm < 0.0) | (pred_norm > 1.0)).float().mean().item()
                index_rows.append({
                    "row_index": int(row_idx),
                    "case_num": None if case_num is None else int(case_num),
                    "pair_index": int(pair_idx),
                    "step_curr": int(slice_curr_actual),
                    "step_next": int(slice_next_actual),
                    "inference_mode": "terminal_x0_direct_jump",
                    "latent_mse": float(latent_mse),
                    "deltazmse": float(deltazmse),
                    "true_delta_raw_l2": float(true_delta_l2.item()),
                    "pred_delta_raw_l2": float(pred_delta_l2.item()),
                    "delta_raw_l2_ratio": float((pred_delta_l2 / torch.clamp(true_delta_l2, min=1e-12)).item()),
                    "delta_cosine": float(delta_cosine.item()),
                    "pred_norm_clamp_frac": float(pred_clamp_frac),
                })
            columns = [(f"AE current x_{slice_curr_actual}", renorm_airfoil(curr_ae_xy), "black")]
            for t_value in fwd_list:
                fwd_label = "delta t=0" if int(t_value) == 0 else f"fwd t={t_value}"
                columns.append((fwd_label, renorm_airfoil(fwd_xys[t_value]), "#2ca02c"))
            for _ in range(n_empty):
                columns.append(("", None, "black"))
            columns.append((f"direct x_{slice_next_actual}", renorm_airfoil(gen_xy[0]), "#9467bd"))
            columns.append((f"target x_{slice_next_actual}", renorm_airfoil(target_ae_xy), "black"))
            for col_idx, (title, xy, color) in enumerate(columns):
                axis = ax[row_idx, col_idx]
                if xy is not None:
                    axis.plot(xy[0], xy[1], color=color, linewidth=1.4)
                axis.set_title(title, fontsize=9)
                axis.set_aspect("equal", adjustable="box")
                axis.axis("off")
    finally:
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    fig.suptitle(f"Direct-jump inference (terminal x0) | {M.RUN_VARIANT_TAG} | case {case_num}", fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path = plot_dir / filename
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    M.save_json(
        {
            "metric_definition": "Terminal x0 direct-jump. Green=fwd diffusion of true delta; empty=no reverse chain; purple=generated (single pass at t=T-1).",
            "run_variant_tag": M.RUN_VARIANT_TAG,
            "plot": str(out_path.name),
            "rows": index_rows,
        },
        plot_dir / "chainplot_direct_jump_index.json",
    )
    return out_path


# ---------------------------------------------------------------------------
# Rollout: True vs Generated
# ---------------------------------------------------------------------------

def plot_true_vs_generated(init_xy, target_xy, gen_xy, alpha_true, alpha_pred, plot_dir: Path, selected_indices=None, case_nums=None, seed=42):
    import model as M  # lazy: sys.modules-Cache nach erstem Import
    M.ensure_dir(plot_dir)
    n_avail = len(target_xy)
    if n_avail == 0:
        return
    if selected_indices is None:
        rng = np.random.default_rng(seed)
        n_select = min(5, n_avail)
        selected_indices = rng.choice(n_avail, size=n_select, replace=False).tolist()
    selected_indices = [int(i) for i in selected_indices if 0 <= int(i) < n_avail]
    if not selected_indices:
        return

    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.5 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])

    for row, idx in enumerate(selected_indices):
        case_label = f"case {int(case_nums[idx])}" if case_nums is not None else f"idx {idx}"

        init_r = renorm_airfoil(np.asarray(init_xy[idx], dtype=np.float32))
        _plot_airfoil(ax[row, 0], init_r, color="black", linewidth=1.2)
        ax[row, 0].set_title(f"initial  [{case_label}]")

        tgt_r = renorm_airfoil(np.asarray(target_xy[idx], dtype=np.float32))
        _plot_airfoil(ax[row, 1], tgt_r, color="black", linewidth=1.2)
        ax[row, 1].set_title("target final")

        gen_raw = np.asarray(gen_xy[idx], dtype=np.float32)
        gen_r = renorm_airfoil(gen_raw) if np.all(np.isfinite(gen_raw)) else None
        _plot_airfoil(ax[row, 2], gen_r, color="#9467bd", linewidth=1.2)
        if gen_r is None:
            ax[row, 2].text(0.5, 0.5, "invalid", transform=ax[row, 2].transAxes,
                            ha="center", va="center", fontsize=9, color="#d62728")
        ax[row, 2].set_title("generated final")

        try:
            a_true_val = float(np.asarray(alpha_true).flat[idx])
        except Exception:
            a_true_val = float("nan")
        try:
            a_pred_val = np.asarray(alpha_pred).flat[idx]
            alpha_txt = (
                f"alpha true={a_true_val:.3f}\nalpha gen={float(a_pred_val):.3f}"
                if np.isfinite(float(a_pred_val))
                else f"alpha true={a_true_val:.3f}\nalpha gen=n/a"
            )
        except Exception:
            alpha_txt = f"alpha true={a_true_val:.3f}\nalpha gen=n/a"
        ax[row, 2].text(0.02, 0.95, alpha_txt,
                        transform=ax[row, 2].transAxes, ha="left", va="top", fontsize=8)

    plt.tight_layout()
    plt.savefig(plot_dir / "true_vs_generated_bezier_model_b.png", dpi=200)
    plt.close(fig)
