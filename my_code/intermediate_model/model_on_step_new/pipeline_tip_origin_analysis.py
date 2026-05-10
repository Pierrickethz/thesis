from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    if __package__:
        from . import model, pipeline
        from .metrics import renorm_airfoil
        from .plotting.plotting_a import (
            AIRFOIL_XLIM,
            AIRFOIL_YLIM,
            _plot_airfoil,
            plot_bezier_control_points_only,
            plot_bezier_target_control_points,
            plot_tip_diagnostic_airfoils_a_new,
        )
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    import model
    from model_on_step_new import pipeline
    from model_on_step_new.metrics import renorm_airfoil
    from model_on_step_new.plotting.plotting_a import (
        AIRFOIL_XLIM,
        AIRFOIL_YLIM,
        _plot_airfoil,
        plot_bezier_control_points_only,
        plot_bezier_target_control_points,
        plot_tip_diagnostic_airfoils_a_new,
    )


DEFAULT_INDEX = 67


def _tip_point_error(curve_pred: np.ndarray, curve_true: np.ndarray) -> float:
    tip_idx = int(np.argmin(curve_true[0]))
    return float(np.linalg.norm(curve_pred[:, tip_idx] - curve_true[:, tip_idx]))


def _nearest_front_side_error(curve_pred: np.ndarray, curve_true: np.ndarray, side: str) -> float:
    tip_idx = int(np.argmin(curve_true[0]))
    tip_x = float(curve_true[0, tip_idx])
    tip_y = float(curve_true[1, tip_idx])
    front_mask = curve_true[0] <= (tip_x + 0.12)
    if side == "upper":
        side_mask = front_mask & (curve_true[1] >= tip_y)
    else:
        side_mask = front_mask & (curve_true[1] <= tip_y)
    idx = np.where(side_mask)[0]
    if idx.size == 0:
        return float("nan")
    idx = idx[np.argsort(curve_true[0, idx])]
    shoulder_idx = int(idx[min(1, len(idx) - 1)])
    true_point = curve_true[:, shoulder_idx]
    pred_points = np.transpose(curve_pred, (1, 0))
    return float(np.min(np.linalg.norm(pred_points - true_point[None, :], axis=1)))


def _shape_mse(curve_pred: np.ndarray, curve_true: np.ndarray) -> float:
    diff = np.asarray(curve_pred, dtype=np.float32) - np.asarray(curve_true, dtype=np.float32)
    return float(np.mean(diff ** 2))


def _save_target_generated_controlpoint_overlay(
    target_xy: np.ndarray,
    generated_xy: np.ndarray,
    learned_cp: np.ndarray,
    learned_w: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    _plot_airfoil(ax, target_xy, color="black")
    _plot_airfoil(ax, generated_xy, color="#9467bd", linewidth=1.6)
    ax.plot(learned_cp[0], learned_cp[1], color="#ff7f0e", linewidth=1.0, alpha=0.9)
    sc = ax.scatter(learned_cp[0], learned_cp[1], c=learned_w, cmap="YlOrRd", s=28, zorder=4)
    ax.set_xlim(*AIRFOIL_XLIM)
    ax.set_ylim(*AIRFOIL_YLIM)
    ax.set_title("target + generated + learned control points")
    ax.axis("off")
    fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, label="control point weight")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)


def _latent_to_cp_w(bae_model, latent: torch.Tensor):
    w = latent[:, 0, :].unsqueeze(1)
    cp = latent[:, 1:, :]
    if (not bae_model.unrestricted) and cp.shape[2] != bae_model.n_control_points:
        cp = bae_model._augment_restricted_cp(cp)
        w = bae_model._augment_restricted_w(w)
    cp_np = cp[0].detach().cpu().numpy().astype(np.float32).copy()
    cp_np[0, :] = cp_np[0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    cp_np[1, :] = cp_np[1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
    w_np = w[0, 0].detach().cpu().numpy().astype(np.float32)
    return cp_np, w_np


def _save_latent_vs_xy_diagnostic(
    target_xy: np.ndarray,
    ae_xy: np.ndarray,
    gen_xy: np.ndarray,
    ae_cp: np.ndarray,
    ae_w: np.ndarray,
    gen_cp: np.ndarray,
    gen_w: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 5.8))

    ax[0, 0].plot(ae_cp[0], ae_cp[1], color="#ff7f0e", linewidth=1.0, alpha=0.9)
    sc0 = ax[0, 0].scatter(ae_cp[0], ae_cp[1], c=ae_w, cmap="YlOrRd", s=28, zorder=4)
    _plot_airfoil(ax[0, 0], target_xy, color="black")
    ax[0, 0].set_title("AE Bezier latent (cp + w)")
    fig.colorbar(sc0, ax=ax[0, 0], fraction=0.03, pad=0.02)

    ax[0, 1].plot(gen_cp[0], gen_cp[1], color="#ff7f0e", linewidth=1.0, alpha=0.9)
    sc1 = ax[0, 1].scatter(gen_cp[0], gen_cp[1], c=gen_w, cmap="YlOrRd", s=28, zorder=4)
    _plot_airfoil(ax[0, 1], target_xy, color="black")
    ax[0, 1].set_title("Generated Bezier latent (cp + w)")
    fig.colorbar(sc1, ax=ax[0, 1], fraction=0.03, pad=0.02)

    _plot_airfoil(ax[1, 0], target_xy, color="black")
    _plot_airfoil(ax[1, 0], ae_xy, color="#1f77b4", linewidth=1.5)
    ax[1, 0].set_title("AE xy reconstruction")

    _plot_airfoil(ax[1, 1], target_xy, color="black")
    _plot_airfoil(ax[1, 1], gen_xy, color="#9467bd", linewidth=1.5)
    ax[1, 1].set_title("Generated xy reconstruction")

    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze whether a bad tip shape comes from the AE or the DDM.")
    parser.add_argument("--index", type=int, default=DEFAULT_INDEX, help="Test-set index to analyze.")
    parser.add_argument("--fraction", type=int, default=100, help="Output fraction folder to reuse.")
    parser.add_argument("--retrain-ae", action="store_true", help="Retrain AE instead of loading the shared model_b AE checkpoint.")
    parser.add_argument("--retrain-ddm", action="store_true", help="Retrain DDM instead of loading an existing checkpoint.")
    args = parser.parse_args()

    prepared = pipeline.prepare_data_a()
    n_test = len(prepared["target_airfoils_test_np"])
    idx = max(0, min(int(args.index), n_test - 1))

    model.DATA_DIR = str(pipeline.data_dir_a)
    model.DEVICE = "auto"
    model.TRAIN_FRACTION = int(args.fraction)
    model.OUTPUT_DIR = str(pipeline.output_root_a / f"frac{int(args.fraction)}")
    model.LOADING_AE = not bool(args.retrain_ae)
    model.LOADING_DDM = not bool(args.retrain_ddm)
    model.USE_SHARED_MODEL_B_AE = False
    model.SEED = pipeline.seed
    model.BATCH_SIZE = pipeline.batch_size

    output_dir = model.ensure_dir(Path(model.OUTPUT_DIR))
    tip_diag_dir = model.ensure_dir(output_dir / "tip_origin_analysis")
    device = "cuda" if torch.cuda.is_available() and model.DEVICE != "cpu" else "cpu"
    model.set_seed(model.SEED)

    bae_model = model.build_ae()
    bae_model, ae_stats, ae_loaded_from_checkpoint = model.train_or_load_ae(
        bae_model,
        prepared["target_airfoils_train_np"],
        prepared["target_airfoils_test_np"],
        device=device,
    )
    unet, sampler, ddm_stats, ddm_loaded_from_checkpoint = model.train_or_load_ddm(
        bae_model=bae_model,
        init_train_np=prepared["init_airfoils_train_np"],
        target_train_np=prepared["target_airfoils_train_np"],
        c_train_np=prepared["c_train_np"],
        alpha_train_np=prepared["alpha_train_np"],
        init_test_np=prepared["init_airfoils_test_np"],
        target_test_np=prepared["target_airfoils_test_np"],
        c_test_np=prepared["c_test_np"],
        alpha_test_np=prepared["alpha_test_np"],
        device=device,
        ae_loaded_from_checkpoint=ae_loaded_from_checkpoint,
    )

    target_xy = np.asarray(prepared["target_airfoils_test_np"][idx], dtype=np.float32)
    init_xy = np.asarray(prepared["init_airfoils_test_np"][idx], dtype=np.float32)
    c_scaled = model.normalize_with_stats(np.asarray(prepared["c_test_np"][idx:idx + 1], dtype=np.float32), model.PARAMS_MEAN_STD)
    alpha_true = float(np.asarray(prepared["alpha_test_np"][idx], dtype=np.float32).reshape(-1)[0])
    case_num = int(prepared["case_nums_test_np"][idx]) if "case_nums_test_np" in prepared else None

    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        bae_model.change_auto_batch(True)

        target_t = torch.from_numpy(target_xy[None, ...]).to(device)
        init_t = torch.from_numpy(init_xy[None, ...]).to(device)
        c_t = torch.from_numpy(c_scaled).to(device)

        target_latent = bae_model.encode(target_t, z_ae_mode=True, scale_input=True)
        ae_recon_xy, _, _ = bae_model.decode_z(
            target_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False
        )
        target_norm = torch.from_numpy(np.asarray(target_xy[None, ...], dtype=np.float32).copy()).to(device)
        target_norm[:, 0, :] = (target_norm[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
        target_norm[:, 1, :] = (target_norm[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])
        _, _, _, cp_target, w_target = bae_model.forward(target_norm)

        init_latent = bae_model.encode(init_t, z_ae_mode=True, scale_input=True)
        noise_x = torch.randn_like(init_latent)
        noise_alpha = torch.randn(1, 1, device=device)
        gen_latent, alpha_scaled = sampler.sample_airfoil(unet, noise_x, noise_alpha, c_t, init_latent, T=sampler.T)
        gen_xy, _, _ = bae_model.decode_z(gen_latent, z_ae_mode=True, denormalize_output=True, normalized_data=False)

        alpha_pred = model.denormalize_tensor_with_stats(alpha_scaled, model.AOAS_MEAN_STD).detach().cpu().numpy()
        bae_model.change_auto_batch(old_auto_batch)

    target_r = renorm_airfoil(target_xy)
    ae_r = renorm_airfoil(ae_recon_xy[0].detach().cpu().numpy())
    gen_r = renorm_airfoil(gen_xy[0].detach().cpu().numpy())
    cp_target_np = cp_target[0].detach().cpu().numpy().astype(np.float32).copy()
    cp_target_np[0, :] = cp_target_np[0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    cp_target_np[1, :] = cp_target_np[1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
    w_target_np = w_target[0, 0].detach().cpu().numpy().astype(np.float32)
    ae_cp_np, ae_w_np = _latent_to_cp_w(bae_model, target_latent)
    gen_cp_np, gen_w_np = _latent_to_cp_w(bae_model, gen_latent)

    ae_tip_error = _tip_point_error(ae_r, target_r)
    gen_tip_error = _tip_point_error(gen_r, target_r)
    ae_upper_error = _nearest_front_side_error(ae_r, target_r, side="upper")
    ae_lower_error = _nearest_front_side_error(ae_r, target_r, side="lower")
    gen_upper_error = _nearest_front_side_error(gen_r, target_r, side="upper")
    gen_lower_error = _nearest_front_side_error(gen_r, target_r, side="lower")
    ae_xy_mse = _shape_mse(ae_r, target_r)
    gen_xy_mse = _shape_mse(gen_r, target_r)

    if np.isfinite(ae_tip_error) and np.isfinite(gen_tip_error):
        if gen_tip_error > ae_tip_error * 1.25:
            dominant_source = "DDM-dominated"
        elif ae_tip_error > gen_tip_error * 1.25:
            dominant_source = "AE-dominated"
        else:
            dominant_source = "mixed-or-similar"
    else:
        dominant_source = "undetermined"

    plot_tip_diagnostic_airfoils_a_new(
        init_airfoils_xy=prepared["init_airfoils_test_np"],
        target_airfoils_xy=prepared["target_airfoils_test_np"],
        c_scaled_test=model.normalize_with_stats(np.asarray(prepared["c_test_np"], dtype=np.float32), model.PARAMS_MEAN_STD),
        alpha_true_test=np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1),
        bae_model=bae_model,
        sampler=sampler,
        unet=unet,
        alpha_stats=model.AOAS_MEAN_STD,
        plot_dir=tip_diag_dir,
        device=device,
        filename=f"tip_origin_caseidx{idx:03d}.png",
        seed=model.SEED,
        selected_indices=[idx],
    )
    plot_bezier_control_points_only(
        x_batch=prepared["target_airfoils_test_np"],
        bae_model=bae_model,
        plot_dir=tip_diag_dir,
        device=device,
        filename=f"tip_origin_caseidx{idx:03d}_control_points_only.png",
        seed=model.SEED,
        selected_indices=[idx],
    )
    plot_bezier_target_control_points(
        x_batch=prepared["target_airfoils_test_np"],
        bae_model=bae_model,
        plot_dir=tip_diag_dir,
        device=device,
        filename=f"tip_origin_caseidx{idx:03d}_control_point_overlay.png",
        seed=model.SEED,
        selected_indices=[idx],
    )
    _save_target_generated_controlpoint_overlay(
        target_xy=target_r,
        generated_xy=gen_r,
        learned_cp=cp_target_np,
        learned_w=w_target_np,
        output_path=tip_diag_dir / f"tip_origin_caseidx{idx:03d}_target_generated_controlpoint_overlay.png",
    )
    _save_latent_vs_xy_diagnostic(
        target_xy=target_r,
        ae_xy=ae_r,
        gen_xy=gen_r,
        ae_cp=ae_cp_np,
        ae_w=ae_w_np,
        gen_cp=gen_cp_np,
        gen_w=gen_w_np,
        output_path=tip_diag_dir / f"tip_origin_caseidx{idx:03d}_latent_vs_xy.png",
    )

    summary = {
        "case_index": int(idx),
        "case_num": case_num,
        "alpha_true": float(alpha_true),
        "alpha_pred": float(alpha_pred.reshape(-1)[0]),
        "ae_loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
        "ddm_loaded_from_checkpoint": bool(ddm_loaded_from_checkpoint),
        "ae_tip_error_l2": float(ae_tip_error),
        "ddm_tip_error_l2": float(gen_tip_error),
        "ae_tip_upper_1_error_l2": float(ae_upper_error),
        "ae_tip_lower_1_error_l2": float(ae_lower_error),
        "ddm_tip_upper_1_error_l2": float(gen_upper_error),
        "ddm_tip_lower_1_error_l2": float(gen_lower_error),
        "ae_xy_mse": float(ae_xy_mse),
        "ddm_xy_mse": float(gen_xy_mse),
        "dominant_source": dominant_source,
        "plot_file": f"tip_origin_caseidx{idx:03d}.png",
        "control_points_only_file": f"tip_origin_caseidx{idx:03d}_control_points_only.png",
        "control_point_overlay_file": f"tip_origin_caseidx{idx:03d}_control_point_overlay.png",
        "target_generated_controlpoint_overlay_file": f"tip_origin_caseidx{idx:03d}_target_generated_controlpoint_overlay.png",
        "latent_vs_xy_file": f"tip_origin_caseidx{idx:03d}_latent_vs_xy.png",
    }
    model.save_json(summary, tip_diag_dir / f"tip_origin_caseidx{idx:03d}.json")
    print(f"Saved tip-origin plot to {tip_diag_dir / f'tip_origin_caseidx{idx:03d}.png'}")
    print(f"Saved tip-origin summary to {tip_diag_dir / f'tip_origin_caseidx{idx:03d}.json'}")


if __name__ == "__main__":
    main()
