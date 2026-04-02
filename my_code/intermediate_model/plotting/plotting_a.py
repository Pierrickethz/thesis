import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging
import numpy as np
import torch
import warnings
from pathlib import Path
from scipy.ndimage import zoom
from components import SDF
from metrics.model_b_metrics import predict_delta_transition_b

try:
    from skimage.measure import find_contours as _skimage_find_contours
except Exception:
    _skimage_find_contours = None


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)
BOUNDARY_EPS = 0.02

warnings.filterwarnings(
    "ignore",
    message="Ignoring fixed .* limits to fulfill fixed data aspect with adjustable data limits\\.",
)
logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)


def plot_near_zero_band(ax, sdf_img, spec):
    mask = np.abs(sdf_img) <= BOUNDARY_EPS
    if not np.any(mask):
        ax.text(0.5, 0.5, "no points", transform=ax.transAxes, ha="center", va="center")
        return

    ys, xs = np.where(mask)
    xs = spec.x_min + (xs / max(1, sdf_img.shape[1] - 1)) * (spec.x_max - spec.x_min)
    ys = spec.y_min + (ys / max(1, sdf_img.shape[0] - 1)) * (spec.y_max - spec.y_min)
    ax.scatter(xs, ys, s=3, color="#9467bd", alpha=0.8)


def _near_zero_points_xy(sdf_img, spec, eps=BOUNDARY_EPS):
    mask = np.abs(np.asarray(sdf_img, dtype=np.float32)) <= eps
    if not np.any(mask):
        return None
    ys, xs = np.where(mask)
    xs = spec.x_min + (xs / max(1, sdf_img.shape[1] - 1)) * (spec.x_max - spec.x_min)
    ys = spec.y_min + (ys / max(1, sdf_img.shape[0] - 1)) * (spec.y_max - spec.y_min)
    return np.stack([xs, ys], axis=0).astype(np.float32)


def _all_contours_xy(
    sdf_img,
    spec,
    level=0.0,
    min_points=3,
    upsample_factor=1,
    max_contours=None,
    sdf_to_airfoil_points_xy=None,
):
    sdf_img = np.asarray(sdf_img, dtype=np.float32)
    sdf_hi = zoom(sdf_img, zoom=upsample_factor, order=3) if upsample_factor and upsample_factor > 1 else sdf_img
    contour_fn = sdf_to_airfoil_points_xy or SDF.sdf_to_airfoil_points_xy
    contour_levels = [level]
    if np.isclose(level, 0.0):
        contour_levels.extend([-BOUNDARY_EPS, BOUNDARY_EPS])

    if _skimage_find_contours is None:
        contours_xy = []
        for contour_level in contour_levels:
            pts = contour_fn(
                sdf_img,
                spec=spec,
                level=contour_level,
                min_points=min_points,
                upsample_factor=upsample_factor,
                return_all_contours=True,
            )
            if pts is not None:
                contours_xy.append(pts)
        return contours_xy

    contours = []
    for contour_level in contour_levels:
        contours.extend(_skimage_find_contours(sdf_hi, level=contour_level))
    contours = [c for c in contours if len(c) >= min_points]
    if not contours:
        return []

    contours = sorted(contours, key=len, reverse=True)
    if max_contours is not None:
        contours = contours[:max_contours]

    hh, ww = sdf_hi.shape
    contours_xy = []
    for pts in contours:
        rows = pts[:, 0]
        cols = pts[:, 1]
        xs = spec.x_min + (cols / max(1, ww - 1)) * (spec.x_max - spec.x_min)
        ys = spec.y_min + (rows / max(1, hh - 1)) * (spec.y_max - spec.y_min)
        contours_xy.append(np.stack([xs, ys], axis=0).astype(np.float32))
    return contours_xy


def _select_display_contours(contours_xy, max_contours=5, dominance_ratio=3.0, dominance_share=0.7):
    if not contours_xy:
        return []

    lengths = [int(contour.shape[1]) for contour in contours_xy]
    total_len = max(1, sum(lengths))
    largest_len = lengths[0]
    second_len = lengths[1] if len(lengths) > 1 else 0

    largest_dominates = (
        (second_len == 0)
        or (largest_len >= dominance_ratio * max(1, second_len))
        or ((largest_len / total_len) >= dominance_share)
    )
    if largest_dominates:
        return [contours_xy[0]]

    return contours_xy[:max_contours]


def _plot_sdf_contours_panel(
    ax,
    sdf_img,
    spec,
    sdf_to_airfoil_points_xy=None,
    color="#9467bd",
    contour_points_only=False,
    max_contours=5,
    show_near_zero_xy=True,
):
    sdf_img = np.asarray(sdf_img, dtype=np.float32)
    ax.axis("equal")
    ax.axis("off")
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)

    contours_xy = _all_contours_xy(
        sdf_img,
        spec=spec,
        min_points=4,
        upsample_factor=8,
        max_contours=max_contours,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
    )
    display_contours = _select_display_contours(contours_xy, max_contours=max_contours)
    if display_contours:
        for contour_xy in display_contours:
            if contour_points_only:
                ax.scatter(contour_xy[0], contour_xy[1], s=5, color=color, alpha=0.9)
            else:
                ax.plot(contour_xy[0], contour_xy[1], color=color, linewidth=1.7, alpha=0.95)
    if show_near_zero_xy:
        near_xy = _near_zero_points_xy(sdf_img, spec)
        if near_xy is not None:
            ax.scatter(near_xy[0], near_xy[1], s=4, color=color, alpha=0.35)
    if not display_contours:
        plot_near_zero_band(ax, sdf_img, spec)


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


def _plot_sdf_snapshot_row(
    ax_top,
    ax_bottom,
    sdf_img,
    spec,
    sdf_to_airfoil_points_xy,
    title,
    color="#9467bd",
    show_all_contours=False,
    overlay_near_zero=False,
    contour_points_only=False,
    show_near_zero_xy=False,
    max_contours=5,
):
    im = ax_top.imshow(
        sdf_img,
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax_top.set_title(title)
    ax_top.axis("off")
    _plot_sdf_contours_panel(
        ax_bottom,
        sdf_img,
        spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        color=color,
        contour_points_only=False,
        max_contours=max_contours,
        show_near_zero_xy=False,
    )
    return im


def plot_forward_diffusion_a(target_sdf_val, sampler, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, idx: int = 222,
                             snapshot_steps=(0, 5, 10, 20, 30, 49), seed: int = 0):
    idx = max(0, min(idx, len(target_sdf_val) - 1))
    sdf_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    sdf_vis = torch.from_numpy(sdf_sample).to(device).float()

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(sdf_vis.shape, generator=g, device=device)

    valid_steps = []
    for step in snapshot_steps:
        step_i = int(step)
        if 0 <= step_i < sampler.T and step_i not in valid_steps:
            valid_steps.append(step_i)

    columns = [("clean x0", sdf_vis[0, 0].detach().cpu().numpy())]
    for step in valid_steps:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, sdf_vis.shape)
        x_noisy = torch.sqrt(alpha_bar_t) * sdf_vis + torch.sqrt(1.0 - alpha_bar_t) * eps
        columns.append((f"t={step}", x_noisy[0, 0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = _plot_sdf_snapshot_row(
            ax[0, i],
            ax[1, i],
            sdf_img,
            spec,
            sdf_to_airfoil_points_xy,
            title,
            show_all_contours=(i > 0),
            overlay_near_zero=(i > 0),
            contour_points_only=(i > 0),
            show_near_zero_xy=(i > 0),
            max_contours=5,
        )
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_reverse_diffusion_a(init_sdf_val, target_sdf_val, c_val, sampler, unet, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, idx: int = 222,
                             snapshot_steps=(49, 30, 20, 10, 5, 0)):
    idx = max(0, min(idx, len(init_sdf_val) - 1))
    init_sample = np.asarray(init_sdf_val[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)

    x0_cond = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    valid_steps = []
    for step in snapshot_steps:
        step_i = int(step)
        if 0 <= step_i < sampler.T and step_i not in valid_steps:
            valid_steps.append(step_i)

    _, _, snapshots = sampler.sample(
        model=unet,
        x0_cond=x0_cond,
        c=c_tensor,
        snapshot_steps=valid_steps,
        return_snapshots=True,
    )

    columns = [("clean target", target_sample[0, 0])]
    for step in valid_steps:
        columns.append((f"t={step}", snapshots[step]["x"][0, 0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = _plot_sdf_snapshot_row(
            ax[0, i],
            ax[1, i],
            sdf_img,
            spec,
            sdf_to_airfoil_points_xy,
            title,
            show_all_contours=(i > 0),
            overlay_near_zero=(i > 0),
            contour_points_only=(i > 0),
            show_near_zero_xy=(i > 0),
            max_contours=5,
        )
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_forward_diffusion_b(current_sdf, next_sdf, sdf_model, sampler, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, idx: int = 222,
                             snapshot_steps=(0, 20, 30, 60, 150), seed: int = 0,
                             delta_scale: float = 1.0):
    idx = max(0, min(idx, len(next_sdf) - 1))
    curr_sample = np.asarray(current_sdf[idx:idx + 1], dtype=np.float32)
    next_sample = np.asarray(next_sdf[idx:idx + 1], dtype=np.float32)
    curr_tensor = torch.from_numpy(curr_sample).to(device).float()
    next_tensor = torch.from_numpy(next_sample).to(device).float()

    with torch.no_grad():
        curr_latent = sdf_model.encode_sdf(curr_tensor)
        next_latent = sdf_model.encode_sdf(next_tensor)
        delta_latent = (next_latent - curr_latent) / delta_scale

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(delta_latent.shape, generator=g, device=device)

    valid_steps = []
    step_labels = {}
    for step in snapshot_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_steps:
            valid_steps.append(step_i)
        step_labels[step_i] = requested

    columns = [("current", curr_sample[0, 0], "sdf")]
    for step in valid_steps:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, delta_latent.shape)
        noisy_delta = torch.sqrt(alpha_bar_t) * delta_latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        noisy_next_latent = curr_latent + noisy_delta * delta_scale
        noisy_next_sdf = _decode_latent_batch(sdf_model, noisy_next_latent)[0, 0]
        columns.append((f"fwd delta t={step_labels.get(step, step)}", noisy_next_sdf - curr_sample[0, 0], "delta"))
    columns.append(("next", next_sample[0, 0], "sdf"))

    delta_abs = max(
        1e-6,
        max(float(np.max(np.abs(col[1]))) for col in columns if col[2] == "delta"),
    )
    fig, ax = plt.subplots(2, len(columns), figsize=(4.1 * len(columns), 4.0), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.05, wspace=0.06, hspace=0.04)
    colorbar_im = None
    for i, (title, sdf_img, mode) in enumerate(columns):
        if mode == "sdf":
            im = ax[0, i].imshow(
                sdf_img,
                origin="lower",
                extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
                cmap="plasma",
                aspect="auto",
            )
            ax[0, i].axis("off")
            ax[0, i].set_title(title)
            _plot_sdf_contours_panel(ax[1, i], sdf_img, spec, color="black")
            if i == 0:
                ax[0, i].text(0.02, 0.98, f"idx={idx}", transform=ax[0, i].transAxes, va="top", fontsize=10)
        else:
            im = ax[0, i].imshow(
                sdf_img,
                origin="lower",
                extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
                cmap="coolwarm",
                aspect="auto",
                vmin=-delta_abs,
                vmax=delta_abs,
            )
            ax[0, i].axis("off")
            ax[0, i].set_title(title)
            ax[1, i].axis("equal")
            ax[1, i].axis("off")
            ax[1, i].set_xlim(*AIRFOIL_XLIM)
            ax[1, i].set_ylim(*AIRFOIL_YLIM)
            near_xy = _near_zero_points_xy(sdf_img, spec)
            if near_xy is not None:
                ax[1, i].scatter(near_xy[0], near_xy[1], s=4, color="#9467bd", alpha=0.45)
        if colorbar_im is None or mode == "delta":
            colorbar_im = im

    if colorbar_im is not None:
        plt.colorbar(colorbar_im, ax=ax[:, -1], fraction=0.018, pad=0.01)
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_reverse_diffusion_b(x_curr, x_next_true, c_tensor, sdf_model, sampler, unet, spec, sdf_to_airfoil_points_xy,
                             step_scale: float, plot_dir: Path, filename: str,
                             snapshot_steps=(150, 60, 20, 0), step_clip=None,
                             delta_scale: float = 1.0):
    with torch.no_grad():
        x_curr_latent = sdf_model.encode_sdf(x_curr)
        x_next_latent = sdf_model.encode_sdf(x_next_true)
        delta_true_norm = (x_next_latent - x_curr_latent) / delta_scale
        alpha_target = c_tensor[:, 7:8] if c_tensor.shape[1] >= 8 else c_tensor[:, 3:4]

    valid_steps = []
    step_labels = {}
    for step in snapshot_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_steps:
            valid_steps.append(step_i)
        step_labels[step_i] = requested

    curr_sdf = x_curr.detach().cpu().numpy()[0, 0]
    next_true_sdf = x_next_true.detach().cpu().numpy()[0, 0]

    g = torch.Generator(device=x_curr.device)
    g.manual_seed(0)
    eps = torch.randn(delta_true_norm.shape, generator=g, device=x_curr.device)

    columns = [("current", curr_sdf, "sdf")]
    for step in valid_steps:
        t = torch.tensor([step], device=x_curr.device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, delta_true_norm.shape)
        noisy_delta_norm = torch.sqrt(alpha_bar_t) * delta_true_norm + torch.sqrt(1.0 - alpha_bar_t) * eps
        noisy_next_latent = x_curr_latent + noisy_delta_norm * delta_scale
        noisy_next_state = torch.from_numpy(_decode_latent_batch(sdf_model, noisy_next_latent)).to(x_curr.device)
        if step_clip is not None:
            noisy_next_state = torch.clamp(noisy_next_state, -step_clip, step_clip)
        columns.append(
            (
                f"true noisy t={step_labels.get(step, step)}",
                noisy_next_state.detach().cpu().numpy()[0, 0] - curr_sdf,
                "delta",
            )
        )

        delta_z_pred_norm, _, _ = predict_delta_transition_b(
            unet=unet,
            sampler=sampler,
            z_curr=x_curr_latent,
            c_transition=c_tensor,
            alpha_target=alpha_target,
            t_index=step,
        )
        next_latent = x_curr_latent[0:1] + delta_z_pred_norm[0:1] * step_scale * delta_scale
        next_state = torch.from_numpy(_decode_latent_batch(sdf_model, next_latent)).to(x_curr.device)
        if step_clip is not None:
            next_state = torch.clamp(next_state, -step_clip, step_clip)
        columns.append(
            (
                f"pred delta t={step_labels.get(step, step)}",
                next_state.detach().cpu().numpy()[0, 0] - curr_sdf,
                "delta",
            )
        )
    columns.append(("next", next_true_sdf, "sdf"))

    delta_abs = max(
        1e-6,
        max(float(np.max(np.abs(col[1]))) for col in columns if col[2] == "delta"),
    )
    fig, ax = plt.subplots(2, len(columns), figsize=(3.0 * len(columns), 4.0), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.05, wspace=0.06, hspace=0.04)
    colorbar_im = None
    for col_idx, (title, sdf_img, mode) in enumerate(columns):
        if mode == "sdf":
            im = ax[0, col_idx].imshow(
                sdf_img,
                origin="lower",
                extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
                cmap="plasma",
                aspect="auto",
            )
            ax[0, col_idx].axis("off")
            ax[0, col_idx].set_title(title)
            _plot_sdf_contours_panel(
                ax[1, col_idx],
                sdf_img,
                spec,
                color="black" if col_idx in (0, len(columns) - 1) else "#9467bd",
            )
        else:
            im = ax[0, col_idx].imshow(
                sdf_img,
                origin="lower",
                extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
                cmap="coolwarm",
                aspect="auto",
                vmin=-delta_abs,
                vmax=delta_abs,
            )
            ax[0, col_idx].axis("off")
            ax[0, col_idx].set_title(title)
            ax[1, col_idx].axis("equal")
            ax[1, col_idx].axis("off")
            ax[1, col_idx].set_xlim(*AIRFOIL_XLIM)
            ax[1, col_idx].set_ylim(*AIRFOIL_YLIM)
            near_xy = _near_zero_points_xy(sdf_img, spec)
            if near_xy is not None:
                ax[1, col_idx].scatter(near_xy[0], near_xy[1], s=4, color="#9467bd", alpha=0.45)
        if colorbar_im is None or mode == "delta":
            colorbar_im = im

    if colorbar_im is not None:
        plt.colorbar(colorbar_im, ax=ax[:, -1], fraction=0.018, pad=0.01)
    fig.suptitle("B delta time debug", fontsize=13)
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_latent_chain_b(
    current_sdf,
    next_sdf,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 0,
    delta_scale: float = 1.0,
    forward_steps=(0, 20, 30, 60, 150),
    reverse_steps=(150, 60, 30, 20, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(next_sdf) - 1))
    curr_sample = np.asarray(current_sdf[idx:idx + 1], dtype=np.float32)
    next_sample = np.asarray(next_sdf[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_test[idx:idx + 1], dtype=np.float32)

    curr_tensor = torch.from_numpy(curr_sample).to(device).float()
    next_tensor = torch.from_numpy(next_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    with torch.no_grad():
        curr_latent = sdf_model.encode_sdf(curr_tensor)
        next_latent = sdf_model.encode_sdf(next_tensor)
        delta_latent = (next_latent - curr_latent) / delta_scale

    delta_np = delta_latent[0].detach().cpu().numpy()
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(delta_latent.shape, generator=g, device=device)

    valid_forward = []
    forward_labels = {}
    for step in forward_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_forward:
            valid_forward.append(step_i)
        forward_labels[step_i] = requested

    forward_latents = []
    forward_decoded = []
    for step in valid_forward:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, delta_latent.shape)
        noisy_delta = torch.sqrt(alpha_bar_t) * delta_latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        forward_latents.append((f"fwd {forward_labels.get(step, step)}", noisy_delta[0].detach().cpu().numpy()))
        noisy_next_latent = curr_latent + noisy_delta * delta_scale
        noisy_next_sdf = _decode_latent_batch(sdf_model, noisy_next_latent)[0, 0]
        forward_decoded.append((f"fwd {forward_labels.get(step, step)}", noisy_next_sdf))

    valid_reverse = []
    reverse_labels = {}
    for step in reverse_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_reverse:
            valid_reverse.append(step_i)
        reverse_labels[step_i] = requested

    gen_delta_latent, _, snapshots = sampler.sample(
        model=unet,
        x0_cond=curr_latent,
        c=c_tensor,
        alpha_start=None,
        snapshot_steps=valid_reverse,
        return_snapshots=True,
    )
    gen_next_latent = curr_latent + gen_delta_latent * delta_scale
    gen_next_sdf = _decode_latent_batch(sdf_model, gen_next_latent)[0, 0]

    chain_titles = []
    chain_latents = []
    chain_sdfs = []
    for (title, latent_img), (_, sdf_img) in zip(forward_latents, forward_decoded):
        chain_titles.append(title)
        chain_latents.append(latent_img)
        chain_sdfs.append(sdf_img)
    for step in valid_reverse:
        title = f"rev {reverse_labels.get(step, step)}"
        chain_titles.append(title)
        chain_latents.append(snapshots[step]["x"][0].detach().cpu().numpy())
        step_next_latent = curr_latent + snapshots[step]["x"] * delta_scale
        chain_sdfs.append(_decode_latent_batch(sdf_model, step_next_latent)[0, 0])

    n_latent_rows = int(delta_np.shape[0])
    total_rows = n_latent_rows + 2
    n_chain_cols = len(chain_titles)
    n_cols = 5 + n_chain_cols

    fig, ax = plt.subplots(
        total_rows,
        n_cols,
        figsize=(2.9 * n_cols, 2.0 * total_rows),
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.08, hspace=0.06)
    if total_rows == 1:
        ax = np.asarray([ax])

    for row in range(total_rows):
        for col in range(n_cols):
            ax[row, col].axis("off")

    sdf_row = 1 if total_rows > 1 else 0
    contour_sdf_row = n_latent_rows
    contour_xy_row = n_latent_rows + 1

    _plot_sdf_contours_panel(ax[sdf_row, 0], curr_sample[0], spec, color="black")
    ax[sdf_row, 0].set_title("current")

    sdf_im = ax[sdf_row, 1].imshow(
        next_sample[0, 0],
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax[sdf_row, 1].set_title("next sdf")
    ax[sdf_row, 1].axis("off")
    ax[sdf_row, 1].text(0.02, 0.98, f"idx={idx}", transform=ax[sdf_row, 1].transAxes, va="top", fontsize=10)

    for row in range(n_latent_rows):
        latent_ax = ax[row, 2]
        latent_ax.imshow(delta_np[row], origin="lower", cmap="plasma", aspect="auto")
        latent_ax.set_title(f"l{row + 1}")
        latent_ax.axis("off")

    first_chain_col = 3
    for i, (title, latent_img, sdf_img) in enumerate(zip(chain_titles, chain_latents, chain_sdfs)):
        col = first_chain_col + i
        for row in range(n_latent_rows):
            ax[row, col].imshow(latent_img[row], origin="lower", cmap="plasma", aspect="auto")
            if row == 0:
                ax[row, col].set_title(title)
            ax[row, col].axis("off")

        step_sdf_im = ax[contour_sdf_row, col].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="plasma",
            aspect="auto",
        )
        ax[contour_sdf_row, col].axis("off")
        if i == 0:
            plt.colorbar(step_sdf_im, ax=ax[contour_sdf_row, :], fraction=0.018, pad=0.01, location="left")

        ax[contour_xy_row, col].axis("equal")
        ax[contour_xy_row, col].axis("off")
        ax[contour_xy_row, col].set_xlim(*AIRFOIL_XLIM)
        ax[contour_xy_row, col].set_ylim(*AIRFOIL_YLIM)
        _plot_sdf_contours_panel(
            ax[contour_xy_row, col],
            sdf_img,
            spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            color="#9467bd",
            contour_points_only=False,
            max_contours=5,
            show_near_zero_xy=False,
        )

    decoded_col = first_chain_col + n_chain_cols
    for row in range(n_latent_rows):
        ax[row, decoded_col].imshow(gen_delta_latent[0, row].detach().cpu().numpy(), origin="lower", cmap="plasma", aspect="auto")
        if row == 0:
            ax[row, decoded_col].set_title("final latent")
        ax[row, decoded_col].axis("off")

    decoded_sdf_im = ax[contour_sdf_row, decoded_col].imshow(
        gen_next_sdf,
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax[contour_sdf_row, decoded_col].axis("off")
    ax[contour_sdf_row, decoded_col].set_title("decoded sdf")
    plt.colorbar(decoded_sdf_im, ax=ax[contour_sdf_row, decoded_col], fraction=0.018, pad=0.01)

    ax[contour_xy_row, decoded_col].axis("equal")
    ax[contour_xy_row, decoded_col].axis("off")
    ax[contour_xy_row, decoded_col].set_xlim(*AIRFOIL_XLIM)
    ax[contour_xy_row, decoded_col].set_ylim(*AIRFOIL_YLIM)
    _plot_sdf_contours_panel(ax[contour_xy_row, decoded_col], gen_next_sdf, spec, color="#9467bd")

    final_col = decoded_col + 1
    _plot_sdf_contours_panel(ax[sdf_row, final_col], gen_next_sdf, spec, color="#9467bd")
    ax[sdf_row, final_col].set_title("final")

    fig.suptitle(f"latent chain idx={idx}", fontsize=14)
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_step_debug_b(
    current_sdf,
    next_sdf,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 0,
    step_scale: float = 1.0,
    step_clip=None,
    delta_scale: float = 1.0,
):
    idx = max(0, min(idx, len(next_sdf) - 1))
    curr_sample = np.asarray(current_sdf[idx:idx + 1], dtype=np.float32)
    next_sample = np.asarray(next_sdf[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_test[idx:idx + 1], dtype=np.float32)

    curr_tensor = torch.from_numpy(curr_sample).to(device).float()
    next_tensor = torch.from_numpy(next_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    with torch.no_grad():
        z_curr = sdf_model.encode_sdf(curr_tensor)
        z_next = sdf_model.encode_sdf(next_tensor)
        delta_z_true = (z_next - z_curr) / delta_scale
        alpha_target = c_tensor[:, 7:8] if c_tensor.shape[1] >= 8 else c_tensor[:, 3:4]
        delta_z_pred_norm, alpha_next, _ = predict_delta_transition_b(
            unet=unet,
            sampler=sampler,
            z_curr=z_curr,
            c_transition=c_tensor,
            alpha_target=alpha_target,
        )
        delta_z_pred = delta_z_pred_norm * delta_scale
        if step_clip is not None:
            delta_z_pred = torch.clamp(delta_z_pred, -step_clip, step_clip)

        pred_next_latent = z_curr + step_scale * delta_z_pred
        pred_next_sdf, _, _ = sdf_model.decode_z(pred_next_latent)

    curr_sdf_img = curr_sample[0, 0]
    next_sdf_img = next_sample[0, 0]
    pred_sdf_img = pred_next_sdf.detach().cpu().numpy()[0, 0]
    true_delta_sdf = next_sdf_img - curr_sdf_img
    pred_delta_sdf = pred_sdf_img - curr_sdf_img

    delta_abs = max(
        1e-6,
        float(np.max(np.abs(true_delta_sdf))),
        float(np.max(np.abs(pred_delta_sdf))),
    )

    columns = [
        ("current", curr_sdf_img, "plasma", None),
        ("true next", next_sdf_img, "plasma", None),
        ("pred next", pred_sdf_img, "plasma", None),
        ("true delta effect", true_delta_sdf, "coolwarm", delta_abs),
        ("pred delta effect", pred_delta_sdf, "coolwarm", delta_abs),
    ]

    fig, ax = plt.subplots(2, len(columns), figsize=(4.2 * len(columns), 4.0), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.05, wspace=0.06, hspace=0.04)

    for col_idx, (title, sdf_img, cmap, delta_vmax) in enumerate(columns):
        kwargs = {}
        if delta_vmax is not None:
            kwargs["vmin"] = -delta_vmax
            kwargs["vmax"] = delta_vmax
        im = ax[0, col_idx].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap=cmap,
            aspect="auto",
            **kwargs,
        )
        ax[0, col_idx].set_title(title)
        ax[0, col_idx].axis("off")
        if col_idx == 0:
            ax[0, col_idx].text(0.02, 0.98, f"idx={idx}", transform=ax[0, col_idx].transAxes, va="top", fontsize=10)
        if col_idx in (0, 3):
            plt.colorbar(im, ax=ax[:, col_idx], fraction=0.018, pad=0.01)

        ax[1, col_idx].axis("equal")
        ax[1, col_idx].axis("off")
        ax[1, col_idx].set_xlim(*AIRFOIL_XLIM)
        ax[1, col_idx].set_ylim(*AIRFOIL_YLIM)

        if col_idx == 0:
            _plot_sdf_contours_panel(ax[1, col_idx], curr_sdf_img, spec, color="black")
        elif col_idx == 1:
            _plot_sdf_contours_panel(ax[1, col_idx], next_sdf_img, spec, color="black")
        elif col_idx == 2:
            _plot_sdf_contours_panel(ax[1, col_idx], pred_sdf_img, spec, color="#9467bd")
        else:
            near_xy = _near_zero_points_xy(sdf_img, spec)
            if near_xy is not None:
                ax[1, col_idx].scatter(near_xy[0], near_xy[1], s=4, color="#9467bd", alpha=0.45)

    alpha_true = float(c_sample[0, 3])
    alpha_pred = float(alpha_next.detach().cpu().view(-1)[0].item())
    delta_true_norm = float(torch.norm(delta_z_true).item())
    delta_pred_norm = float(torch.norm(delta_z_pred).item())
    delta_ratio = delta_pred_norm / max(delta_true_norm, 1e-8)
    fig.suptitle(
        f"step debug idx={idx} | alpha true={alpha_true:.3f} alpha pred={alpha_pred:.3f} | "
        f"delta ratio={delta_ratio:.3f}",
        fontsize=13,
    )
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def _plot_airfoil_columns(columns, titles, plot_dir: Path, filename: str, spec, sdf_to_airfoil_points_xy,
                          indices=None, text_overlays=None, use_chain_contours: bool = True):
    n_samples = len(columns[0])
    n_cols = len(columns)
    fig, ax = plt.subplots(n_samples, n_cols, figsize=(6.4 * n_cols, 4.1 * n_samples))
    if n_samples == 1:
        ax = np.asarray([ax])

    for row in range(n_samples):
        for col, sdf_batch in enumerate(columns):
            sdf_img = sdf_batch[row]
            ax[row, col].axis("equal")
            ax[row, col].axis("off")
            ax[row, col].set_xlim(*AIRFOIL_XLIM)
            ax[row, col].set_ylim(*AIRFOIL_YLIM)
            if row == 0:
                ax[row, col].set_title(titles[col], fontsize=14)
            title_l = titles[col].lower()
            color = "#9467bd" if any(key in title_l for key in ("generated", "reconstruction", "model_b final", "final reconstruction")) else "black"
            if use_chain_contours:
                sdf_2d = sdf_img[0] if sdf_img.ndim == 3 else sdf_img
                _plot_sdf_contours_panel(ax[row, col], sdf_2d, spec, color=color)
            else:
                _plot_sdf_contours_panel(ax[row, col], sdf_img[0] if sdf_img.ndim == 3 else sdf_img, spec, color=color)

            if text_overlays is not None and text_overlays[row][col]:
                ax[row, col].text(0.02, 0.94, text_overlays[row][col], transform=ax[row, col].transAxes, fontsize=10, va="top")

        if indices is not None:
            ax[row, 0].text(0.02, 0.82, f"i={indices[row]}", transform=ax[row, 0].transAxes, fontsize=10, va="top")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=240)
    plt.close(fig)


def _plot_xy_panel(ax, airfoil_xy, title, color="black"):
    ax.axis("equal")
    ax.axis("off")
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_title(title)
    if airfoil_xy is None:
        ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", va="center")
        return
    pts = np.asarray(airfoil_xy, dtype=np.float32)
    if pts.ndim == 3:
        pts = pts[0]
    ax.plot(pts[0], pts[1], color=color, linewidth=2.0)


def _plot_text_panel(ax, title, text=""):
    ax.axis("off")
    ax.set_title(title)
    if text:
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center")


def _latent_montage(latent_img):
    latent_img = np.asarray(latent_img, dtype=np.float32)
    if latent_img.ndim != 3:
        raise ValueError(f"Expected latent_img [C,H,W], got {latent_img.shape}")
    channels, h, w = latent_img.shape
    if channels == 1:
        return latent_img[0]
    tiles = []
    for ch in range(channels):
        tiles.append(latent_img[ch])
    while len(tiles) < 4:
        tiles.append(np.zeros((h, w), dtype=np.float32))
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bottom = np.concatenate([tiles[2], tiles[3]], axis=1)
    return np.concatenate([top, bottom], axis=0)


def plot_latent_chain_a_new(
    init_airfoils_xy,
    init_sdf,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 0,
    forward_steps=(0, 50, 200, 300, 499),
    reverse_steps=(499, 300, 200, 50, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(init_sdf) - 1))
    init_xy = np.asarray(init_airfoils_xy[idx], dtype=np.float32)
    init_sdf_sample = np.asarray(init_sdf[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_test[idx:idx + 1], dtype=np.float32)

    sdf_tensor = torch.from_numpy(init_sdf_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        latent = sdf_model.encode_sdf(sdf_tensor)

    latent_np = latent[0].detach().cpu().numpy()
    print(
        f"[latent_chain] idx={idx} latent_norm={torch.norm(latent).item():.6e} "
        f"latent_mean={latent.mean().item():.6e} latent_std={latent.std().item():.6e}"
    )
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(latent.shape, generator=g, device=device)

    valid_forward = []
    forward_labels = {}
    for step in forward_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_forward:
            valid_forward.append(step_i)
        forward_labels[step_i] = requested

    forward_latents = []
    forward_decoded = []
    for step in valid_forward:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, latent.shape)
        noisy_latent = torch.sqrt(alpha_bar_t) * latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        print(
            f"[latent_chain][forward] idx={idx} t={step} "
            f"alpha_bar={alpha_bar_t.view(-1)[0].item():.6e} "
            f"noisy_norm={torch.norm(noisy_latent).item():.6e}"
        )
        forward_latents.append((f"fwd {forward_labels.get(step, step)}", noisy_latent[0].detach().cpu().numpy()))
        noisy_sdf = _decode_latent_batch(sdf_model, noisy_latent)[0, 0]
        forward_decoded.append((f"fwd {forward_labels.get(step, step)}", noisy_sdf))

    valid_reverse = []
    reverse_labels = {}
    for step in reverse_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_reverse:
            valid_reverse.append(step_i)
        reverse_labels[step_i] = requested

    gen_latent, _, snapshots = sampler.sample(
        model=unet,
        x0_cond=latent,
        c=c_tensor,
        snapshot_steps=valid_reverse,
        return_snapshots=True,
        debug=True,
        debug_label=f"latent_chain idx={idx}",
        debug_steps=valid_reverse,
    )
    gen_sdf = _decode_latent_batch(sdf_model, gen_latent)[0, 0]
    print(
        f"[latent_chain][final] idx={idx} gen_latent_norm={torch.norm(gen_latent).item():.6e} "
        f"gen_sdf_min={float(np.min(gen_sdf)):.6e} gen_sdf_max={float(np.max(gen_sdf)):.6e}"
    )

    chain_titles = []
    chain_latents = []
    chain_sdfs = []
    for (title, latent_img), (_, sdf_img) in zip(forward_latents, forward_decoded):
        chain_titles.append(title)
        chain_latents.append(latent_img)
        chain_sdfs.append(sdf_img)
    for step in valid_reverse:
        title = f"rev {reverse_labels.get(step, step)}"
        chain_titles.append(title)
        chain_latents.append(snapshots[step]["x"][0].detach().cpu().numpy())
        chain_sdfs.append(_decode_latent_batch(sdf_model, snapshots[step]["x"])[0, 0])

    n_latent_rows = int(latent_np.shape[0])
    total_rows = n_latent_rows + 2
    n_chain_cols = len(chain_titles)
    n_cols = 5 + n_chain_cols

    fig, ax = plt.subplots(
        total_rows,
        n_cols,
        figsize=(2.9 * n_cols, 2.0 * total_rows),
        constrained_layout=True,
    )
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.08, hspace=0.06)
    if total_rows == 1:
        ax = np.asarray([ax])

    for row in range(total_rows):
        for col in range(n_cols):
            ax[row, col].axis("off")

    sdf_row = 1 if total_rows > 1 else 0
    contour_sdf_row = n_latent_rows
    contour_xy_row = n_latent_rows + 1

    _plot_xy_panel(ax[sdf_row, 0], init_xy, "initial", color="black")

    sdf_im = ax[sdf_row, 1].imshow(
        init_sdf_sample[0, 0],
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax[sdf_row, 1].set_title("sdf")
    ax[sdf_row, 1].axis("off")
    ax[sdf_row, 1].text(0.02, 0.98, f"idx={idx}", transform=ax[sdf_row, 1].transAxes, va="top", fontsize=10)
    for row in range(n_latent_rows):
        latent_ax = ax[row, 2]
        latent_ax.imshow(latent_np[row], origin="lower", cmap="plasma", aspect="auto")
        latent_ax.set_title(f"l{row + 1}")
        latent_ax.axis("off")

    first_chain_col = 3
    n_forward_cols = len(forward_decoded)
    for i, (title, latent_img, sdf_img) in enumerate(zip(chain_titles, chain_latents, chain_sdfs)):
        col = first_chain_col + i
        for row in range(n_latent_rows):
            ax[row, col].imshow(
                latent_img[row],
                origin="lower",
                cmap="plasma",
                aspect="auto",
            )
            if row == 0:
                ax[row, col].set_title(title)
            ax[row, col].axis("off")

        step_sdf_im = ax[contour_sdf_row, col].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="plasma",
            aspect="auto",
        )
        ax[contour_sdf_row, col].axis("off")
        if i == 0:
            plt.colorbar(step_sdf_im, ax=ax[contour_sdf_row, :], fraction=0.018, pad=0.01, location="left")

        ax[contour_xy_row, col].axis("equal")
        ax[contour_xy_row, col].axis("off")
        ax[contour_xy_row, col].set_xlim(*AIRFOIL_XLIM)
        ax[contour_xy_row, col].set_ylim(*AIRFOIL_YLIM)
        _plot_sdf_contours_panel(
            ax[contour_xy_row, col],
            sdf_img,
            spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            color="#9467bd",
            contour_points_only=False,
            max_contours=5,
            show_near_zero_xy=False,
        )

    decoded_col = first_chain_col + n_chain_cols
    for row in range(n_latent_rows):
        ax[row, decoded_col].imshow(
            gen_latent[0, row].detach().cpu().numpy(),
            origin="lower",
            cmap="plasma",
            aspect="auto",
        )
        if row == 0:
            ax[row, decoded_col].set_title("final latent")
        ax[row, decoded_col].axis("off")

    decoded_sdf_im = ax[contour_sdf_row, decoded_col].imshow(
        gen_sdf,
        origin="lower",
        extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
        cmap="plasma",
        aspect="auto",
    )
    ax[contour_sdf_row, decoded_col].axis("off")
    ax[contour_sdf_row, decoded_col].set_title("decoded sdf")
    plt.colorbar(decoded_sdf_im, ax=ax[contour_sdf_row, decoded_col], fraction=0.018, pad=0.01)

    ax[contour_xy_row, decoded_col].axis("equal")
    ax[contour_xy_row, decoded_col].axis("off")
    ax[contour_xy_row, decoded_col].set_xlim(*AIRFOIL_XLIM)
    ax[contour_xy_row, decoded_col].set_ylim(*AIRFOIL_YLIM)
    _plot_sdf_contours_panel(
        ax[contour_xy_row, decoded_col],
        gen_sdf,
        spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        color="#9467bd",
        contour_points_only=False,
        max_contours=5,
        show_near_zero_xy=False,
    )

    final_col = decoded_col + 1
    _plot_sdf_contours_panel(
        ax[sdf_row, final_col],
        gen_sdf,
        spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        color="#9467bd",
        contour_points_only=False,
        max_contours=5,
        show_near_zero_xy=False,
    )
    ax[sdf_row, final_col].set_title("final")

    fig.suptitle(f"latent chain idx={idx}", fontsize=14)
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a(init_sdf_test, target_sdf_test, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                                      plot_dir: Path, device: str, filename: str, n_samples: int = 5, seed: int = 42):
    n_samples = max(1, min(n_samples, len(target_sdf_test)))
    idx = np.random.RandomState(seed).choice(len(target_sdf_test), size=n_samples, replace=False)

    init_sample = np.asarray(init_sdf_test[idx], dtype=np.float32)
    target_sample = np.asarray(target_sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_cond = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    gen_sdf, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor)
    gen_sdf_np = gen_sdf.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    text_overlays = []
    for row in range(n_samples):
        text_overlays.append([
            "",
            "",
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}",
        ])

    _plot_airfoil_columns(
        columns=[init_sample, target_sample, gen_sdf_np],
        titles=["initial", "target final", "generated final"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
        use_chain_contours=True,
    )


def plot_true_vs_generated_airfoils_b(init_sdf, opt_sdf, c_test, c_true, sampler, unet, spec, sdf_to_airfoil_points_xy,
                                      plot_dir: Path, device: str, filename: str, iterative_optimizer,
                                      sdf_model,
                                      step_scale: float, max_steps: int, stop_threshold: float,
                                      step_clip=None, n_samples: int = 5, seed: int = 42,
                                      delta_scale: float = 1.0, intermediate_steps=(), selected_indices=None):
    if selected_indices is not None:
        idx = np.asarray(selected_indices, dtype=np.int64).reshape(-1)
        idx = np.clip(idx, 0, len(init_sdf) - 1)
        idx = np.unique(idx)
        n_samples = len(idx)
    else:
        n_samples = max(1, min(n_samples, len(init_sdf)))
        idx = np.random.RandomState(seed).choice(len(init_sdf), size=n_samples, replace=False)

    init_sample = np.asarray(init_sdf[idx], dtype=np.float32)
    opt_sample = np.asarray(opt_sdf[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)
    c_true_sample = np.asarray(c_true[idx], dtype=np.float32)

    x_init = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    c_true_tensor = torch.from_numpy(c_true_sample).to(device).float()
    final_pred, alpha_final, trajectory, _ = iterative_optimizer(
        model=unet,
        sampler=sampler,
        x_seed=x_init,
        c=c_tensor,
        c_next=c_true_tensor,
        step_scale=step_scale,
        max_steps=max_steps,
        stop_threshold=stop_threshold,
        step_clip=step_clip,
        delta_scale=delta_scale,
    )
    final_pred_np = final_pred.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
    columns = [init_sample]
    titles = ["initial"]
    for step in intermediate_steps:
        traj_idx = min(step, len(trajectory) - 1)
        columns.append(trajectory[traj_idx].detach().cpu().numpy())
        titles.append(f"gen step {step}")
    columns.extend([opt_sample, final_pred_np])
    titles.extend(["target final", "generated final"])

    text_overlays = []
    for row in range(n_samples):
        row_overlays = [""]
        for step in intermediate_steps:
            row_overlays.append(f"generated rollout {step}")
        row_overlays.append("")
        row_overlays.append(
            f"alpha true={c_true_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}"
        )
        text_overlays.append(row_overlays)

    _plot_airfoil_columns(
        columns=columns,
        titles=titles,
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )


def _decode_latent_batch(sdf_model, latent_tensor):
    with torch.no_grad():
        sdf_tensor, _, _ = sdf_model.decode_z(latent_tensor)
    return sdf_tensor.detach().cpu().numpy()


def plot_sdf_autoencoder_reconstructions(
    sdf_batch,
    sdf_model,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    n_samples: int = 5,
    seed: int = 42,
):
    n_samples = max(1, min(n_samples, len(sdf_batch)))
    idx = np.random.RandomState(seed).choice(len(sdf_batch), size=n_samples, replace=False)
    sdf_sample = np.asarray(sdf_batch[idx], dtype=np.float32)
    sdf_tensor = torch.from_numpy(sdf_sample).to(device).float()

    with torch.no_grad():
        latent = sdf_model.encode_sdf(sdf_tensor)
        recon_sdf, _, _ = sdf_model.decode_z(latent)

    recon_np = recon_sdf.detach().cpu().numpy()
    text_overlays = []
    latent_np = latent.detach().cpu().numpy()
    for row in range(n_samples):
        text_overlays.append([
            f"latent norm={np.linalg.norm(latent_np[row]):.3f}",
            "",
        ])

    _plot_airfoil_columns(
        columns=[sdf_sample, recon_np],
        titles=["target SDF decode", "AE reconstruction"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )


def plot_sdf_test_samples(
    sdf_batch,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    n_samples: int = 5,
    seed: int = 42,
    prefix: str = "sdf_test",
):
    plot_dir.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, min(n_samples, len(sdf_batch)))
    idx = np.random.RandomState(seed).choice(len(sdf_batch), size=n_samples, replace=False)

    for row_idx, sample_idx in enumerate(idx):
        sdf_img = np.asarray(sdf_batch[sample_idx, 0], dtype=np.float32)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

        im = ax[0].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="plasma",
            aspect="auto",
        )
        ax[0].set_title(f"test sdf #{sample_idx}")
        ax[0].set_xlabel("x")
        ax[0].set_ylabel("y")
        plt.colorbar(im, ax=ax[0], location="left")

        pts = sdf_to_airfoil_points_xy(
            sdf_img,
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1].axis("equal")
        ax[1].set_xlim(*AIRFOIL_XLIM)
        ax[1].set_ylim(*AIRFOIL_YLIM)
        ax[1].axis("off")
        ax[1].set_title(f"contour #{sample_idx}")
        if pts is not None:
            ax[1].plot(pts[0], pts[1], color="#9467bd", linewidth=2.0)
        else:
            plot_near_zero_band(ax[1], sdf_img, spec)

        plt.tight_layout()
        plt.savefig(plot_dir / f"{prefix}_{row_idx:02d}_idx{sample_idx}.png", dpi=220)
        plt.close(fig)


def plot_forward_diffusion_a_new(
    target_sdf_val,
    sdf_model,
    sampler,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 222,
    snapshot_steps=None,
    seed: int = 0,
):
    idx = max(0, min(idx, len(target_sdf_val) - 1))
    sdf_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    sdf_tensor = torch.from_numpy(sdf_sample).to(device).float()
    clean_sdf = sdf_sample[0, 0]

    with torch.no_grad():
        latent = sdf_model.encode_sdf(sdf_tensor)
    print(
        f"[forward_diffusion] idx={idx} latent_norm={torch.norm(latent).item():.6e} "
        f"latent_mean={latent.mean().item():.6e} latent_std={latent.std().item():.6e}"
    )
    print(
        f"[forward_diffusion] schedule T={sampler.T} "
        f"gamma_x_start={sampler.schedule_x.gammas[0].item():.6e} "
        f"gamma_x_end={sampler.schedule_x.gammas[-1].item():.6e}"
    )

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(latent.shape, generator=g, device=device)

    if snapshot_steps is None:
        snapshot_steps = (
            sampler.T - 1,
            min(300, sampler.T - 1),
            min(200, sampler.T - 1),
            min(50, sampler.T - 1),
            0,
        )

    valid_steps = []
    step_labels = {}
    for step in snapshot_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_steps:
            valid_steps.append(step_i)
        step_labels[step_i] = requested

    columns = [("clean x0", sdf_sample[0, 0])]
    for step in valid_steps:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, latent.shape)
        noisy_latent = torch.sqrt(alpha_bar_t) * latent + torch.sqrt(1.0 - alpha_bar_t) * eps
        noisy_sdf = _decode_latent_batch(sdf_model, noisy_latent)[0, 0]
        delta_norm = torch.norm(noisy_latent - latent).item()
        rel_delta = delta_norm / max(torch.norm(latent).item(), 1e-12)
        sdf_mse = float(np.mean((noisy_sdf - clean_sdf) ** 2))
        sdf_mae = float(np.mean(np.abs(noisy_sdf - clean_sdf)))
        print(
            f"[forward_diffusion] idx={idx} t={step} "
            f"alpha_bar={alpha_bar_t.view(-1)[0].item():.6e} "
            f"noisy_norm={torch.norm(noisy_latent).item():.6e} "
            f"delta_norm={delta_norm:.6e} rel_delta={rel_delta:.6e} "
            f"sdf_mse_to_clean={sdf_mse:.6e} sdf_mae_to_clean={sdf_mae:.6e} "
            f"decoded_sdf_min={float(np.min(noisy_sdf)):.6e} decoded_sdf_max={float(np.max(noisy_sdf)):.6e}"
        )
        columns.append((f"latent t={step_labels.get(step, step)}", noisy_sdf))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = _plot_sdf_snapshot_row(
            ax[0, i],
            ax[1, i],
            sdf_img,
            spec,
            sdf_to_airfoil_points_xy,
            title,
            show_all_contours=False,
            overlay_near_zero=False,
            contour_points_only=False,
            show_near_zero_xy=False,
            max_contours=5,
        )
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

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
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    idx: int = 222,
    snapshot_steps=None,
):
    idx = max(0, min(idx, len(init_sdf_val) - 1))
    init_sample = np.asarray(init_sdf_val[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)
    init_sdf_np = init_sample[0, 0]
    target_sdf_np = target_sample[0, 0]

    x0_sdf = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        x0_cond = sdf_model.encode_sdf(x0_sdf)
    print(
        f"[reverse_diffusion] idx={idx} cond_norm={torch.norm(x0_cond).item():.6e} "
        f"target_sdf_min={float(np.min(target_sample[0, 0])):.6e} target_sdf_max={float(np.max(target_sample[0, 0])):.6e}"
    )
    print(
        f"[reverse_diffusion] schedule T={sampler.T} "
        f"gamma_x_start={sampler.schedule_x.gammas[0].item():.6e} "
        f"gamma_x_end={sampler.schedule_x.gammas[-1].item():.6e} "
        f"gamma_alpha_start={sampler.schedule_alpha.gammas[0].item():.6e} "
        f"gamma_alpha_end={sampler.schedule_alpha.gammas[-1].item():.6e}"
    )
    print(
        f"[reverse_diffusion] init_to_target_sdf_mse={float(np.mean((init_sdf_np - target_sdf_np) ** 2)):.6e} "
        f"init_to_target_sdf_mae={float(np.mean(np.abs(init_sdf_np - target_sdf_np))):.6e}"
    )

    if snapshot_steps is None:
        snapshot_steps = (
            sampler.T - 1,
            min(300, sampler.T - 1),
            min(200, sampler.T - 1),
            min(50, sampler.T - 1),
            0,
        )

    valid_steps = []
    step_labels = {}
    for step in snapshot_steps:
        requested = int(step)
        step_i = min(max(requested, 0), sampler.T - 1)
        if step_i not in valid_steps:
            valid_steps.append(step_i)
        step_labels[step_i] = requested

    gen_latent, _, snapshots = sampler.sample(
        model=unet,
        x0_cond=x0_cond,
        c=c_tensor,
        snapshot_steps=valid_steps,
        return_snapshots=True,
        debug=True,
        debug_label=f"reverse_diffusion idx={idx}",
        debug_steps=valid_steps,
    )
    _ = gen_latent
    print(f"[reverse_diffusion][final] idx={idx} gen_latent_norm={torch.norm(gen_latent).item():.6e}")

    columns = [("clean target", target_sample[0, 0])]
    for step in valid_steps:
        sdf_img = _decode_latent_batch(sdf_model, snapshots[step]["x"])[0, 0]
        delta_norm = torch.norm(snapshots[step]["x"] - x0_cond).item()
        rel_delta = delta_norm / max(torch.norm(x0_cond).item(), 1e-12)
        sdf_mse_target = float(np.mean((sdf_img - target_sdf_np) ** 2))
        sdf_mae_target = float(np.mean(np.abs(sdf_img - target_sdf_np)))
        sdf_mse_init = float(np.mean((sdf_img - init_sdf_np) ** 2))
        print(
            f"[reverse_diffusion] idx={idx} t={step} "
            f"snapshot_norm={torch.norm(snapshots[step]['x']).item():.6e} "
            f"delta_from_cond={delta_norm:.6e} rel_delta={rel_delta:.6e} "
            f"sdf_mse_to_target={sdf_mse_target:.6e} sdf_mae_to_target={sdf_mae_target:.6e} "
            f"sdf_mse_to_init={sdf_mse_init:.6e} "
            f"decoded_sdf_min={float(np.min(sdf_img)):.6e} decoded_sdf_max={float(np.max(sdf_img)):.6e}"
        )
        columns.append((f"latent reverse t={step_labels.get(step, step)}", sdf_img))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = _plot_sdf_snapshot_row(
            ax[0, i],
            ax[1, i],
            sdf_img,
            spec,
            sdf_to_airfoil_points_xy,
            title,
            show_all_contours=False,
            overlay_near_zero=False,
            contour_points_only=False,
            show_near_zero_xy=False,
            max_contours=5,
        )
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a_new(
    init_sdf_test,
    target_sdf_test,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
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

    init_sample = np.asarray(init_sdf_test[idx], dtype=np.float32)
    target_sample = np.asarray(target_sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_sdf = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        x0_cond = sdf_model.encode_sdf(x0_sdf)
        gen_latent, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor)
        gen_sdf, _, _ = sdf_model.decode_z(gen_latent)

    gen_sdf_np = gen_sdf.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    text_overlays = []
    for row in range(n_samples):
        text_overlays.append([
            "",
            "",
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}",
        ])

    _plot_airfoil_columns(
        columns=[init_sample, target_sample, gen_sdf_np],
        titles=["initial", "target final", "generated final"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
        use_chain_contours=True,
    )


def plot_trajectory_airfoils_b(init_sdf, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                               plot_dir: Path, device: str, filename: str, iterative_optimizer, sdf_model,
                               step_scale: float, max_steps: int, stop_threshold: float,
                               step_clip=None, n_samples: int = 4, seed: int = 42,
                               step_compression: int = 3,
                               delta_scale: float = 1.0):
    n_samples = max(1, min(n_samples, len(init_sdf)))
    idx = np.random.RandomState(seed).choice(len(init_sdf), size=n_samples, replace=False)

    init_sample = np.asarray(init_sdf[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x_init = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    _, alpha_final, trajectory, _ = iterative_optimizer(
        model=unet,
        sampler=sampler,
        sdf_model=sdf_model,
        x_seed=x_init,
        c=c_tensor,
        c_next=c_tensor,
        step_scale=step_scale,
        max_steps=max_steps,
        stop_threshold=stop_threshold,
        step_clip=step_clip,
        delta_scale=delta_scale,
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
        titles.append(f"step {outer_step}")

    for row in range(n_samples):
        row_overlays = [""]
        for outer_step in selected_outer_steps:
            row_overlays.append(
                f"slice +{(outer_step - 1) * step_compression}\nslice +{outer_step * step_compression}"
            )
        row_overlays[-1] = (
            f"slice +{(selected_outer_steps[-1] - 1) * step_compression}\n"
            f"slice +{selected_outer_steps[-1] * step_compression}\n"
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
