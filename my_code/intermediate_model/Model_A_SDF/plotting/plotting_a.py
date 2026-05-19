import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from scipy.ndimage import zoom
try:
    if __package__:
        from ..metrics import canonicalize_airfoil_loop
    else:
        raise ImportError
except Exception:
    try:
        from metrics import canonicalize_airfoil_loop
    except Exception:
        canonicalize_airfoil_loop = None
try:
    from ..components import SDF
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _ROOT_DIR = _THIS_DIR.parent
    if str(_ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(_ROOT_DIR))
    from components import SDF

try:
    from metrics.model_b_metrics import predict_delta_transition_b
except Exception:
    def predict_delta_transition_b(*args, **kwargs):
        raise RuntimeError("Model-B plotting helper is unavailable in isolated model_kandidat1_1 plotting.")

try:
    from skimage.measure import find_contours as _skimage_find_contours
except Exception:
    _skimage_find_contours = None


AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)
BOUNDARY_EPS = 0.01


def normalize_delta01_torch(x: torch.Tensor, delta_clamp: float) -> torch.Tensor:
    return torch.clamp((x + delta_clamp) / (2.0 * delta_clamp), 0.0, 1.0)


def denormalize_delta01_torch(x01: torch.Tensor, delta_clamp: float) -> torch.Tensor:
    return torch.clamp(x01, 0.0, 1.0) * (2.0 * delta_clamp) - delta_clamp


def _normalize_xy(xy):
    pts = np.asarray(xy, dtype=np.float32)
    if pts.ndim != 2:
        return None
    if pts.shape[0] == 2:
        return pts
    if pts.shape[1] == 2:
        return pts.T
    return None


def _plot_airfoil(ax, xy, color="black", linewidth=1.5, canonicalize=True):
    pts = _normalize_xy(xy)
    if pts is None:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        if canonicalize and canonicalize_airfoil_loop is not None and pts.shape[1] >= 8:
            canon = canonicalize_airfoil_loop(pts)
            if canon is not None:
                pts = canon
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal")
    ax.axis("off")


def _sdf_to_main_airfoil_xy(sdf_img, spec, sdf_to_airfoil_points_xy):
    sdf_2d = np.asarray(sdf_img, dtype=np.float32)
    if sdf_2d.ndim == 3:
        sdf_2d = sdf_2d[0]
    pts = sdf_to_airfoil_points_xy(
        sdf_2d,
        spec=spec,
        level=0.0,
        min_points=10,
        upsample_factor=8,
        return_all_contours=False,
    )
    if pts is None:
        return None
    return np.asarray(pts, dtype=np.float32)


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


def _all_contours_xy(sdf_img, spec, level=0.0, min_points=3, upsample_factor=1, max_contours=None):
    sdf_img = np.asarray(sdf_img, dtype=np.float32)
    sdf_hi = zoom(sdf_img, zoom=upsample_factor, order=3) if upsample_factor and upsample_factor > 1 else sdf_img
    if _skimage_find_contours is None:
        pts = SDF.sdf_to_airfoil_points_xy(
            sdf_img,
            spec=spec,
            level=level,
            min_points=min_points,
            upsample_factor=upsample_factor,
            return_all_contours=True,
        )
        return [] if pts is None else [pts]

    contours = _skimage_find_contours(sdf_hi, level=level)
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


def _plot_sdf_contours_panel(
    ax,
    sdf_img,
    spec,
    color="#9467bd",
    contour_points_only=False,
    max_contours=5,
    show_near_zero_xy=True,
):
    sdf_img = np.asarray(sdf_img, dtype=np.float32)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    pts = SDF.sdf_to_airfoil_points_xy(
        sdf_img,
        spec=spec,
        level=0.0,
        min_points=10,
        upsample_factor=8,
        return_all_contours=False,
    )
    if pts is not None:
        if contour_points_only:
            ax.scatter(pts[0], pts[1], s=5, color=color, alpha=0.9)
        else:
            ax.plot(pts[0], pts[1], color=color, linewidth=1.7, alpha=0.95)
        return

    contours_xy = _all_contours_xy(
        sdf_img,
        spec=spec,
        min_points=3,
        upsample_factor=1,
        max_contours=max_contours,
    )
    if contours_xy:
        for contour_xy in contours_xy:
            if contour_points_only:
                ax.scatter(contour_xy[0], contour_xy[1], s=5, color=color, alpha=0.9)
            else:
                ax.plot(contour_xy[0], contour_xy[1], color=color, linewidth=1.7, alpha=0.95)
    if show_near_zero_xy:
        near_xy = _near_zero_points_xy(sdf_img, spec)
        if near_xy is not None:
            ax.scatter(near_xy[0], near_xy[1], s=4, color=color, alpha=0.35)
    if not contours_xy:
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
        color=color,
        contour_points_only=False,
        max_contours=max_contours,
        show_near_zero_xy=False,
    )
    return im


def plot_forward_diffusion_a(init_sdf_val, target_sdf_val, sampler, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, delta_clamp: float, idx: int = 222,
                             snapshot_steps=(0, 5, 10, 20, 30, 49), seed: int = 0):
    idx = max(0, min(idx, len(target_sdf_val) - 1))
    init_sample = np.asarray(init_sdf_val[idx:idx + 1], dtype=np.float32)
    sdf_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    init_vis = torch.from_numpy(init_sample).to(device).float()
    sdf_vis = torch.from_numpy(sdf_sample).to(device).float()
    delta_vis_raw = torch.clamp(sdf_vis - init_vis, -delta_clamp, delta_clamp)
    delta_vis = normalize_delta01_torch(delta_vis_raw, delta_clamp=delta_clamp)

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = sampler.noise_std_x * torch.randn(delta_vis.shape, generator=g, device=device)

    valid_steps = []
    for step in snapshot_steps:
        step_i = int(step)
        if 0 <= step_i < sampler.T and step_i not in valid_steps:
            valid_steps.append(step_i)

    columns = [("target delta", delta_vis[0, 0].detach().cpu().numpy())]
    for step in valid_steps:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, delta_vis.shape)
        x_noisy = torch.sqrt(alpha_bar_t) * delta_vis + torch.sqrt(1.0 - alpha_bar_t) * eps
        columns.append((f"delta t={step}", x_noisy[0, 0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = ax[0, i].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="coolwarm",
            aspect="auto",
            vmin=0.0,
            vmax=1.0,
        )
        ax[0, i].set_title(title)
        ax[0, i].axis("off")
        delta_raw_np = (np.asarray(sdf_img, dtype=np.float32) * (2.0 * delta_clamp) - delta_clamp).astype(np.float32)
        composed_sdf = _compose_final_np_from_delta(init_sample[0, 0], delta_raw_np, clamp=float(spec.clamp))
        _plot_sdf_contours_panel(
            ax[1, i],
            composed_sdf,
            spec,
            color="#9467bd",
        )
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def _compose_final_from_delta(init_sdf_tensor, delta_tensor, clamp: float):
    return torch.clamp(init_sdf_tensor + delta_tensor, -clamp, clamp)


def _compose_final_np_from_delta(init_sdf_np, delta_sdf_np, clamp: float):
    init_sdf_np = np.asarray(init_sdf_np, dtype=np.float32)
    delta_sdf_np = np.asarray(delta_sdf_np, dtype=np.float32)
    return np.clip(init_sdf_np + delta_sdf_np, -clamp, clamp).astype(np.float32)


def _teacher_forced_delta_chain(
    delta_target: torch.Tensor,
    alpha_target: torch.Tensor,
    x0_cond: torch.Tensor,
    c_tensor: torch.Tensor,
    sampler,
    unet,
    forward_steps,
    reverse_steps,
    seed: int,
):
    device = delta_target.device
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps_x = sampler.noise_std_x * torch.randn(delta_target.shape, generator=g, device=device)
    eps_alpha = sampler.noise_std_alpha * torch.randn(alpha_target.shape, generator=g, device=device)

    valid_forward = []
    for step in forward_steps:
        step_i = min(max(int(step), 0), sampler.T - 1)
        if step_i not in valid_forward:
            valid_forward.append(step_i)

    valid_reverse = []
    for step in reverse_steps:
        step_i = min(max(int(step), 0), sampler.T - 1)
        if step_i not in valid_reverse:
            valid_reverse.append(step_i)

    start_t = max(valid_reverse) if valid_reverse else (max(valid_forward) if valid_forward else sampler.T - 1)
    t_start = torch.tensor([start_t], device=device, dtype=torch.long)

    alpha_bar_x = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t_start, delta_target.shape)
    delta_target_norm = delta_target
    delta_start = torch.sqrt(alpha_bar_x) * delta_target_norm + torch.sqrt(1.0 - alpha_bar_x) * eps_x

    alpha_bar_a = sampler.schedule_alpha.get(sampler.schedule_alpha.alpha_bars, t_start, alpha_target.shape)
    alpha_start = torch.sqrt(alpha_bar_a) * alpha_target + torch.sqrt(1.0 - alpha_bar_a) * eps_alpha

    forward_items = []
    for step in valid_forward:
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, delta_target.shape)
        x_noisy = torch.sqrt(alpha_bar_t) * delta_target_norm + torch.sqrt(1.0 - alpha_bar_t) * eps_x
        forward_items.append((f"delta forward t={step}", x_noisy[0, 0].detach().cpu().numpy()))

    gen_delta, alpha_final, snapshots = sampler.sample_from_state(
        model=unet,
        x_start=delta_start,
        x0_cond=x0_cond,
        c=c_tensor,
        start_t=start_t,
        alpha_start=alpha_start,
        snapshot_steps=valid_reverse,
        return_snapshots=True,
    )
    return forward_items, valid_reverse, gen_delta, alpha_final, snapshots


def plot_reverse_diffusion_a(init_sdf_val, target_sdf_val, c_val, sampler, unet, spec, sdf_to_airfoil_points_xy,
                             plot_dir: Path, device: str, filename: str, delta_clamp: float, idx: int = 222,
                             snapshot_steps=(49, 30, 20, 10, 5, 0)):
    idx = max(0, min(idx, len(init_sdf_val) - 1))
    init_sample = np.asarray(init_sdf_val[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)

    x0_cond_raw = torch.from_numpy(init_sample).to(device).float()
    target_tensor = torch.from_numpy(target_sample).to(device).float()
    target_delta_raw = torch.clamp(target_tensor - x0_cond_raw, -delta_clamp, delta_clamp)
    x0_cond = x0_cond_raw
    target_delta = normalize_delta01_torch(target_delta_raw, delta_clamp=delta_clamp)
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    _, valid_steps, _, _, snapshots = _teacher_forced_delta_chain(
        delta_target=target_delta,
        alpha_target=c_tensor[:, 3:4],
        x0_cond=x0_cond,
        c_tensor=c_tensor,
        sampler=sampler,
        unet=unet,
        forward_steps=(),
        reverse_steps=snapshot_steps,
        seed=0,
    )

    columns = [("target delta", target_delta[0, 0].detach().cpu().numpy())]
    for step in valid_steps:
        columns.append((f"delta reverse t={step}", snapshots[step]["x"][0, 0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = ax[0, i].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="coolwarm",
            aspect="auto",
            vmin=0.0,
            vmax=1.0,
        )
        ax[0, i].set_title(title)
        ax[0, i].axis("off")
        ax[1, i].axis("off")
        ax[1, i].text(0.5, 0.5, "delta field", ha="center", va="center", fontsize=10)
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location="left")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_sdf_chain_direct_a(
    init_sdf,
    target_sdf,
    c_test,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    delta_clamp: float,
    idx: int = 0,
    forward_steps=(0, 10, 40, 99),
    reverse_steps=(99, 40, 10, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(target_sdf) - 1))
    init_sample = np.asarray(init_sdf[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_test[idx:idx + 1], dtype=np.float32)

    x0_cond_raw = torch.from_numpy(init_sample).to(device).float()
    x_target = torch.from_numpy(target_sample).to(device).float()
    x_delta_target_raw = torch.clamp(x_target - x0_cond_raw, -delta_clamp, delta_clamp)
    x0_cond = x0_cond_raw
    x_delta_target = normalize_delta01_torch(x_delta_target_raw, delta_clamp=delta_clamp)
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    forward_items, valid_reverse, gen_delta, alpha_final, snapshots = _teacher_forced_delta_chain(
        delta_target=x_delta_target,
        alpha_target=c_tensor[:, 3:4],
        x0_cond=x0_cond,
        c_tensor=c_tensor,
        sampler=sampler,
        unet=unet,
        forward_steps=forward_steps,
        reverse_steps=reverse_steps,
        seed=seed,
    )
    gen_delta_raw = denormalize_delta01_torch(gen_delta, delta_clamp=delta_clamp)
    gen_sdf = _compose_final_from_delta(x0_cond_raw, gen_delta_raw, clamp=float(spec.clamp))

    columns = [
        ("x_0 current", init_sample[0, 0]),
        ("target delta", x_delta_target[0, 0].detach().cpu().numpy()),
    ]
    columns.extend(forward_items)
    for step in valid_reverse:
        columns.append((f"delta reverse t={step}", snapshots[step]["x"][0, 0].detach().cpu().numpy()))
    columns.extend(
        [
            ("generated delta", gen_delta[0, 0].detach().cpu().numpy()),
            ("generated final", gen_sdf[0, 0].detach().cpu().numpy()),
            ("target final", target_sample[0, 0]),
        ]
    )

    fig, ax = plt.subplots(3, len(columns), figsize=(3.5 * len(columns), 5.8), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.05, wspace=0.06, hspace=0.04)
    for i, (title, sdf_img) in enumerate(columns):
        is_delta = "delta" in title
        if is_delta:
            delta_raw_np = (np.asarray(sdf_img, dtype=np.float32) * (2.0 * delta_clamp) - delta_clamp).astype(np.float32)
            composed_sdf = _compose_final_np_from_delta(init_sample[0, 0], delta_raw_np, clamp=float(spec.clamp))
        else:
            composed_sdf = np.asarray(sdf_img, dtype=np.float32)

        im = ax[0, i].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="coolwarm" if is_delta else "plasma",
            aspect="auto",
            vmin=(0.0 if is_delta else -float(spec.clamp)),
            vmax=(1.0 if is_delta else float(spec.clamp)),
        )
        ax[0, i].set_title(title)
        ax[0, i].axis("off")
        if i == 0:
            ax[0, i].text(0.02, 0.98, f"idx={idx}", transform=ax[0, i].transAxes, va="top", fontsize=10)
            plt.colorbar(im, ax=ax[:, i], fraction=0.018, pad=0.01)

        sdf_im = ax[1, i].imshow(
            composed_sdf,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="plasma",
            aspect="auto",
            vmin=-float(spec.clamp),
            vmax=float(spec.clamp),
        )
        ax[1, i].axis("off")
        if i == 0:
            ax[1, i].set_title("composed sdf", fontsize=9)
        else:
            ax[1, i].set_title("sdf", fontsize=9)

        _plot_sdf_contours_panel(
            ax[2, i],
            composed_sdf,
            spec,
            color="#9467bd" if ("generated" in title or "forward" in title or "reverse" in title or is_delta) else "black",
        )

    ax[2, len(columns) - 2].text(
        0.02,
        0.95,
        f"alpha true={float(c_sample[0, 3]):.3f}\nalpha gen={float(alpha_final.detach().cpu().view(-1)[0]):.3f}",
        transform=ax[2, len(columns) - 2].transAxes,
        ha="left",
        va="top",
        fontsize=8,
    )
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


def plot_training_chain_direct_a(
    init_sdf_train,
    target_sdf_train,
    c_train,
    sampler,
    unet,
    spec,
    plot_dir: Path,
    device: str,
    filename: str,
    delta_clamp: float,
    idx: int = 0,
    forward_steps=(0, 10, 40, 99),
    reverse_steps=(99, 40, 10, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(target_sdf_train) - 1))
    init_sample = np.asarray(init_sdf_train[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf_train[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_train[idx:idx + 1], dtype=np.float32)

    x0_cond_raw = torch.from_numpy(init_sample).to(device).float()
    x_target = torch.from_numpy(target_sample).to(device).float()
    x_delta_target_raw = torch.clamp(x_target - x0_cond_raw, -delta_clamp, delta_clamp)
    x0_cond = x0_cond_raw
    x_delta_target = normalize_delta01_torch(x_delta_target_raw, delta_clamp=delta_clamp)
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    forward_items, valid_reverse, gen_delta, alpha_final, snapshots = _teacher_forced_delta_chain(
        delta_target=x_delta_target,
        alpha_target=c_tensor[:, 3:4],
        x0_cond=x0_cond,
        c_tensor=c_tensor,
        sampler=sampler,
        unet=unet,
        forward_steps=forward_steps,
        reverse_steps=reverse_steps,
        seed=seed,
    )

    columns = [("train target delta", x_delta_target[0, 0].detach().cpu().numpy())]
    columns.extend(forward_items)
    for step in valid_reverse:
        columns.append((f"train delta reverse t={step}", snapshots[step]["x"][0, 0].detach().cpu().numpy()))
    columns.append(("train generated delta", gen_delta[0, 0].detach().cpu().numpy()))

    fig, ax = plt.subplots(2, len(columns), figsize=(3.8 * len(columns), 3.8))
    for i, (title, sdf_img) in enumerate(columns):
        im = ax[0, i].imshow(
            sdf_img,
            origin="lower",
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap="coolwarm",
            aspect="auto",
            vmin=0.0,
            vmax=1.0,
        )
        ax[0, i].set_title(title)
        ax[0, i].axis("off")
        delta_raw_np = (np.asarray(sdf_img, dtype=np.float32) * (2.0 * delta_clamp) - delta_clamp).astype(np.float32)
        composed_sdf = _compose_final_np_from_delta(init_sample[0, 0], delta_raw_np, clamp=float(spec.clamp))
        _plot_sdf_contours_panel(
            ax[1, i],
            composed_sdf,
            spec,
            color="#9467bd",
        )
        if i == 0:
            ax[0, i].text(0.02, 0.98, f"train idx={idx}", transform=ax[0, i].transAxes, va="top", fontsize=10)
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
        _plot_sdf_contours_panel(ax[contour_xy_row, col], sdf_img, spec, color="#9467bd")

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
                          indices=None, text_overlays=None, use_chain_contours: bool = True, column_kinds=None):
    n_samples = len(columns[0])
    n_cols = len(columns)
    if column_kinds is None:
        column_kinds = ["sdf"] * n_cols
    fig, ax = plt.subplots(n_samples, n_cols, figsize=(6.4 * n_cols, 4.1 * n_samples))
    if n_samples == 1:
        ax = np.asarray([ax])

    for row in range(n_samples):
        for col, batch in enumerate(columns):
            item = batch[row]
            ax[row, col].set_xlim(*AIRFOIL_XLIM)
            ax[row, col].set_ylim(*AIRFOIL_YLIM)
            ax[row, col].set_aspect("equal", adjustable="box")
            ax[row, col].axis("off")
            if row == 0:
                ax[row, col].set_title(titles[col], fontsize=14)
            title_l = titles[col].lower()
            color = "#9467bd" if any(key in title_l for key in ("generated", "reconstruction", "model_b final", "final reconstruction")) else "black"
            if column_kinds[col] == "xy":
                pts = np.asarray(item, dtype=np.float32)
                if pts.ndim == 3:
                    pts = pts[0]
                ax[row, col].plot(pts[0], pts[1], color=color, linewidth=1.7, alpha=0.95)
            else:
                sdf_img = item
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
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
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
    forward_steps=(0, 20, 30, 60, 150),
    reverse_steps=(150, 60, 30, 20, 0),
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
    )
    gen_sdf = _decode_latent_batch(sdf_model, gen_latent)[0, 0]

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
        _plot_sdf_contours_panel(ax[contour_xy_row, col], sdf_img, spec, color="#9467bd")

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
    _plot_sdf_contours_panel(ax[contour_xy_row, decoded_col], gen_sdf, spec, color="#9467bd")

    final_col = decoded_col + 1
    _plot_sdf_contours_panel(ax[sdf_row, final_col], gen_sdf, spec, color="#9467bd")
    ax[sdf_row, final_col].set_title("final")

    fig.suptitle(f"latent chain idx={idx}", fontsize=14)
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def plot_true_vs_generated_airfoils_a(init_sdf_test, target_sdf_test, c_test, sampler, unet, spec, sdf_to_airfoil_points_xy,
                                      plot_dir: Path, device: str, filename: str, delta_clamp: float, n_samples: int = 5, seed: int = 42):
    n_samples = max(1, min(n_samples, len(target_sdf_test)))
    idx = np.random.RandomState(seed).choice(len(target_sdf_test), size=n_samples, replace=False)

    init_sample = np.asarray(init_sdf_test[idx], dtype=np.float32)
    target_sample = np.asarray(target_sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_cond_raw = torch.from_numpy(init_sample).to(device).float()
    x0_cond = x0_cond_raw
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    gen_delta_norm, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor)
    gen_delta = denormalize_delta01_torch(gen_delta_norm, delta_clamp=delta_clamp)
    gen_sdf = _compose_final_from_delta(x0_cond_raw, gen_delta, clamp=float(spec.clamp))
    gen_sdf_np = gen_sdf.detach().cpu().numpy()
    gen_delta_np = gen_delta.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()

    text_overlays = []
    debug_rows = []
    for row in range(n_samples):
        sdf_dist_to_init = float(np.mean((gen_sdf_np[row] - init_sample[row]) ** 2))
        sdf_dist_to_target = float(np.mean((gen_sdf_np[row] - target_sample[row]) ** 2))
        init_sdf_norm = float(np.sqrt(np.mean(init_sample[row] ** 2)))
        delta_pred_norm = float(np.sqrt(np.mean(gen_delta_np[row] ** 2)))
        delta_true = np.clip(target_sample[row] - init_sample[row], -delta_clamp, delta_clamp)
        delta_true_norm = float(np.sqrt(np.mean(delta_true ** 2)))
        delta_pred_vs_init = float(delta_pred_norm / max(init_sdf_norm, 1e-12))
        delta_true_vs_init = float(delta_true_norm / max(init_sdf_norm, 1e-12))
        debug_rows.append({
            "plot_idx": int(idx[row]),
            "sdf_dist_to_init": sdf_dist_to_init,
            "sdf_dist_to_target": sdf_dist_to_target,
            "init_sdf_norm": init_sdf_norm,
            "delta_pred_norm": delta_pred_norm,
            "delta_true_norm": delta_true_norm,
            "delta_pred_vs_init": delta_pred_vs_init,
            "delta_true_vs_init": delta_true_vs_init,
            "closer_to_init": bool(sdf_dist_to_init < sdf_dist_to_target),
        })
        text_overlays.append([
            "",
            "",
            f"alpha true={c_sample[row, 3]:.3f}\n"
            f"alpha gen={alpha_final_np[row]:.3f}\n"
            f"d_init={sdf_dist_to_init:.2e}\n"
            f"d_target={sdf_dist_to_target:.2e}\n"
            f"|init|={init_sdf_norm:.2e}\n"
            f"|d_pred|={delta_pred_norm:.2e}\n"
            f"|d_true|={delta_true_norm:.2e}\n"
            f"d_pred/init={delta_pred_vs_init:.2e}\n"
            f"d_true/init={delta_true_vs_init:.2e}",
        ])

    print("\nModel_A_SDF true_vs_generated debug:")
    for row in debug_rows:
        print(
            "idx={idx} d_init={dinit:.6e} d_target={dtgt:.6e} "
            "init_norm={initn:.6e} delta_pred={dpred:.6e} delta_true={dtrue:.6e} "
            "delta_pred/init={dpredi:.6e} delta_true/init={dtruei:.6e} closer_to_init={closer}".format(
                idx=row["plot_idx"],
                dinit=row["sdf_dist_to_init"],
                dtgt=row["sdf_dist_to_target"],
                initn=row["init_sdf_norm"],
                dpred=row["delta_pred_norm"],
                dtrue=row["delta_true_norm"],
                dpredi=row["delta_pred_vs_init"],
                dtruei=row["delta_true_vs_init"],
                closer=row["closer_to_init"],
            )
        )
    fig, ax = plt.subplots(n_samples, 3, figsize=(12, 2.5 * n_samples))
    if n_samples == 1:
        ax = np.asarray([ax])

    for row in range(n_samples):
        init_xy = _sdf_to_main_airfoil_xy(init_sample[row], spec, sdf_to_airfoil_points_xy)
        target_xy = _sdf_to_main_airfoil_xy(target_sample[row], spec, sdf_to_airfoil_points_xy)
        gen_xy = _sdf_to_main_airfoil_xy(gen_sdf_np[row], spec, sdf_to_airfoil_points_xy)

        _plot_airfoil(ax[row, 0], init_xy, color="black")
        ax[row, 0].set_title("initial")
        _plot_airfoil(ax[row, 1], target_xy, color="black")
        ax[row, 1].set_title("target final")
        _plot_airfoil(ax[row, 2], gen_xy, color="#9467bd")
        ax[row, 2].set_title("generated final")
        ax[row, 2].text(
            0.02,
            0.95,
            text_overlays[row][2],
            transform=ax[row, 2].transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
        ax[row, 0].text(0.02, 0.82, f"i={idx[row]}", transform=ax[row, 0].transAxes, fontsize=10, va="top")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=200)
    plt.close(fig)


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
            return_all_contours=True,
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
    snapshot_steps=(150, 60, 30, 20, 0),
    seed: int = 0,
):
    idx = max(0, min(idx, len(target_sdf_val) - 1))
    sdf_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    sdf_tensor = torch.from_numpy(sdf_sample).to(device).float()

    with torch.no_grad():
        latent = sdf_model.encode_sdf(sdf_tensor)

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(latent.shape, generator=g, device=device)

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
    snapshot_steps=(150, 60, 30, 20, 0),
):
    idx = max(0, min(idx, len(init_sdf_val) - 1))
    init_sample = np.asarray(init_sdf_val[idx:idx + 1], dtype=np.float32)
    target_sample = np.asarray(target_sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)

    x0_sdf = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        x0_cond = sdf_model.encode_sdf(x0_sdf)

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
    )
    _ = gen_latent

    columns = [("clean target", target_sample[0, 0])]
    for step in valid_steps:
        sdf_img = _decode_latent_batch(sdf_model, snapshots[step]["x"])[0, 0]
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
    init_airfoils_xy,
    target_airfoils_xy,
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

    init_xy_sample = np.asarray(init_airfoils_xy[idx], dtype=np.float32)
    target_xy_sample = np.asarray(target_airfoils_xy[idx], dtype=np.float32)
    init_sample = np.asarray(init_sdf_test[idx], dtype=np.float32)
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
        columns=[init_xy_sample, target_xy_sample, gen_sdf_np],
        titles=["initial", "target final", "generated final"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
        use_chain_contours=True,
        column_kinds=["xy", "xy", "sdf"],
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
