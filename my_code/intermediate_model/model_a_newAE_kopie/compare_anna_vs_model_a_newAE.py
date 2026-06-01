from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
REPO_ROOT = THIS_DIR.parents[3]
for path in (THIS_DIR, INTERMEDIATE_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pipeline as kopie_pipeline
from anna_bezier_ae import BezierAutoencoder as AnnaBezierAutoencoder

from model_a_newAE import model as own_model


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def te_align_xy(x_np: np.ndarray) -> np.ndarray:
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 1, :] -= x[:, 1:2, 0]
    x[:, 0, :] += 1.0 - x[:, 0:1, 0]
    return x


def load_state_dict_flexible(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "bae_model_state_dict"):
            if key in checkpoint:
                return checkpoint[key], checkpoint
    return checkpoint, checkpoint


def build_anna_ae(args, device: str):
    candidate_checkpoints = [
        Path(args.anna_ae_checkpoint) if args.anna_ae_checkpoint else None,
        THIS_DIR / "checkpoint_ae" / "ae_state_dict.pt",
        THIS_DIR / "outputs" / "compare_anna_vs_model_a_newAE" / "ae_state_dict.pt",
    ]
    anna_ae_checkpoint = next((path for path in candidate_checkpoints if path is not None and path.exists()), None)
    if anna_ae_checkpoint is not None:
        args.anna_ae_checkpoint = str(anna_ae_checkpoint)
    if not Path(args.anna_ae_checkpoint).exists():
        tried = ", ".join(str(path) for path in candidate_checkpoints if path is not None)
        raise FileNotFoundError(
            "Anna AE checkpoint not found. Expected it in model_a_newAE_kopie or pass "
            f"--anna-ae-checkpoint explicitly. Tried: {tried}"
        )
    model = AnnaBezierAutoencoder(
        n_control_points=args.anna_control_points,
        n_data_points=192,
        cp_layers=[int(v) for v in args.anna_cp_layers.split(",")],
        w_layers=[int(v) for v in args.anna_w_layers.split(",")],
        batch_size=args.batch_size,
        auto_batch=True,
        w_multiplier=args.anna_w_multiplier,
        w_min=args.anna_w_min,
        x_scaler=[args.anna_x_shift, args.anna_x_scale],
        y_scaler=[args.anna_y_shift, args.anna_y_scale],
    )
    state_dict, _ = load_state_dict_flexible(Path(args.anna_ae_checkpoint))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def build_own_ae(device: str):
    own_model.DEVICE = device
    own_model.DATA_DIR = str(kopie_pipeline.data_dir_a)
    own_model.LOADING_AE = True
    bae = own_model.build_ae()
    bae, stats, loaded = own_model.train_or_load_ae(
        bae,
        np.empty((0, 2, 192), dtype=np.float32),
        np.empty((0, 2, 192), dtype=np.float32),
        device,
    )
    if not loaded:
        raise RuntimeError("Expected model_a_newAE AE checkpoint to load, but it did not.")
    return bae, stats


def _scale_xy_for_model(x: torch.Tensor, ae_model) -> torch.Tensor:
    x = x.clone()
    x_scaler = getattr(ae_model, "x_scaler", [0.0, 1.0])
    y_scaler = getattr(ae_model, "y_scaler", [0.0, 1.0])
    x[:, 0, :] = (x[:, 0, :] - float(x_scaler[0])) * float(x_scaler[1])
    x[:, 1, :] = (x[:, 1, :] - float(y_scaler[0])) * float(y_scaler[1])
    return x


def _denormalize_xy_for_model(x: torch.Tensor, ae_model) -> torch.Tensor:
    x = x.clone()
    x_scaler = getattr(ae_model, "x_scaler", [0.0, 1.0])
    y_scaler = getattr(ae_model, "y_scaler", [0.0, 1.0])
    x[:, 0, :] = x[:, 0, :] / float(x_scaler[1]) + float(x_scaler[0])
    x[:, 1, :] = x[:, 1, :] / float(y_scaler[1]) + float(y_scaler[0])
    return x


@torch.no_grad()
def evaluate_ae_reconstruction(name: str, ae_model, x_np: np.ndarray, device: str, batch_size: int, mode: str):
    if mode not in {"forward", "latent_z"}:
        raise ValueError(f"Unknown AE reconstruction mode: {mode}")
    ae_model.eval()
    old_auto_batch = getattr(ae_model, "auto_batch", None)
    if hasattr(ae_model, "change_auto_batch"):
        ae_model.change_auto_batch(True)

    mse_values = []
    mae_values = []
    point_l2_values = []
    max_point_l2 = []

    for start in range(0, len(x_np), batch_size):
        end = min(start + batch_size, len(x_np))
        target = torch.from_numpy(np.asarray(x_np[start:end], dtype=np.float32)).to(device)
        if mode == "forward":
            model_input = _scale_xy_for_model(target, ae_model)
            recon_norm, _, _, _, _ = ae_model(model_input)
            recon = _denormalize_xy_for_model(recon_norm, ae_model)
        else:
            z = ae_model.encode(target.clone(), z_ae_mode=True, scale_input=True)
            recon, _, _ = ae_model.decode_z(z, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        diff = recon - target
        mse_values.append(torch.mean(diff ** 2, dim=(1, 2)).detach().cpu().numpy())
        mae_values.append(torch.mean(torch.abs(diff), dim=(1, 2)).detach().cpu().numpy())
        point_l2 = torch.linalg.norm(diff, dim=1)
        point_l2_values.append(torch.mean(point_l2, dim=1).detach().cpu().numpy())
        max_point_l2.append(torch.max(point_l2, dim=1).values.detach().cpu().numpy())

    if hasattr(ae_model, "change_auto_batch") and old_auto_batch is not None:
        ae_model.change_auto_batch(old_auto_batch)

    mse = np.concatenate(mse_values)
    mae = np.concatenate(mae_values)
    point_l2_mean = np.concatenate(point_l2_values)
    point_l2_max = np.concatenate(max_point_l2)
    return {
        "name": name,
        "mode": mode,
        "n": int(len(x_np)),
        "xy_recon_mse": float(np.mean(mse)),
        "xy_recon_mae": float(np.mean(mae)),
        "xy_recon_mse_median": float(np.median(mse)),
        "xy_recon_mse_p95": float(np.percentile(mse, 95)),
        "point_error_mean_l2": float(np.mean(point_l2_mean)),
        "point_error_p95_l2": float(np.percentile(point_l2_mean, 95)),
        "point_error_max_l2": float(np.max(point_l2_max)),
    }


def build_own_ddm(prepared, device: str, own_bae):
    own_model.LOADING_DDM = True
    own_model.DATA_DIR = str(kopie_pipeline.data_dir_a)
    unet, sampler, history, loaded = own_model.train_or_load_ddm(
        bae_model=own_bae,
        init_train_np=prepared["init_airfoils_train_np"],
        target_train_np=prepared["target_airfoils_train_np"],
        c_train_np=prepared["c_train_np"],
        alpha_train_np=prepared["alpha_train_np"],
        init_test_np=prepared["init_airfoils_test_np"],
        target_test_np=prepared["target_airfoils_test_np"],
        c_test_np=prepared["c_test_np"],
        alpha_test_np=prepared["alpha_test_np"],
        device=device,
        ae_loaded_from_checkpoint=True,
    )
    if not loaded:
        raise RuntimeError("Expected model_a_newAE DDM checkpoint to load, but it did not.")
    return unet, sampler, history


def evaluate_own_ddm(prepared, own_bae, device: str):
    unet, sampler, history = build_own_ddm(prepared, device, own_bae)
    return own_model.evaluate_generation(
        own_bae,
        unet,
        sampler,
        prepared["init_airfoils_test_np"],
        prepared["target_airfoils_test_np"],
        prepared["c_test_np"],
        prepared["alpha_test_np"],
        device=device,
        case_nums_np=prepared.get("case_nums_test_np"),
    )


def evaluate_anna_ddm_if_available(args, prepared, anna_ae, device: str):
    if not args.anna_ddm_checkpoint:
        return {
            "available": False,
            "reason": "Set --anna-ddm-checkpoint or ANNA_DDM_CHECKPOINT to compare Anna DDM from thesis/anna_modela.",
        }
    if not Path(args.anna_ddm_checkpoint).exists():
        return {
            "available": False,
            "reason": f"Anna DDM checkpoint not found: {args.anna_ddm_checkpoint}",
        }
    try:
        # anna_modela/ddm.py imports a plotting helper for training hooks. The
        # comparison only loads and samples, so a stub keeps checkpoint eval light.
        sys.modules.setdefault("anna_modela.plotting", types.ModuleType("anna_modela.plotting"))
        from anna_modela.ddm import DDM_AoAInit
        from anna_modela.samplers import BaselineSampler_AoA
        from anna_modela.unets import Unet_AoAInit
    except Exception as exc:
        return {"available": False, "reason": f"Could not import anna_modela DDM stack: {exc}"}

    unet = Unet_AoAInit(
        N_dim=args.anna_control_points - 2,
        latent_channels=3,
        down_channels=[32, 64],
        middle_channel=64,
        up_channels=[64, 32],
        time_emb_dim=64,
        upsampling_factor=2,
        c_dim=4,
        c_dim_latent=16,
        block_norms=[True, True, True],
    )
    sampler = BaselineSampler_AoA(T=1000, start_x=1e-4, end_x=0.02, start_alpha=1e-4, end_alpha=0.26)
    ddm = DDM_AoAInit(
        unet=unet,
        sampler=sampler,
        bae_model=anna_ae,
        checkpoint=args.anna_ddm_checkpoint,
        train_mode=False,
    )
    ddm.unet.to(device)
    ddm.bae_model.to(device)
    ddm.unet.eval()
    ddm.bae_model.eval()

    c_scaled = ddm.scaler_params.transform(np.asarray(prepared["c_test_np"], dtype=np.float32))
    alpha_true = np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1, 1)
    with torch.no_grad():
        init_t = torch.from_numpy(np.asarray(prepared["init_airfoils_test_np"], dtype=np.float32)).to(device)
        target_t = torch.from_numpy(np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)).to(device)
        c_t = torch.from_numpy(np.asarray(c_scaled, dtype=np.float32)).to(device)
        init_latent = ddm.bae_model.encode(init_t, z_ae_mode=True, scale_input=True)
        target_latent = ddm.bae_model.encode(target_t, z_ae_mode=True, scale_input=True)
        noise_x = torch.randn_like(target_latent)
        noise_alpha = torch.randn((target_latent.shape[0], 1), device=device)
        gen_xy, alpha_pred = ddm([noise_x, noise_alpha], c_t, init_latent, output_decoded=True)

    gen = gen_xy.detach().cpu().numpy().astype(np.float32)
    target = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)
    diff = gen - target
    alpha_err = alpha_pred.detach().cpu().numpy().reshape(-1, 1) - alpha_true
    return {
        "available": True,
        "generated_samples": int(len(gen)),
        "xy_mse": float(np.mean(diff ** 2)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "xy_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "latent_mse": float(np.mean((gen - target) ** 2)),
        "aoa_mae": float(np.mean(np.abs(alpha_err))),
        "aoa_rmse": float(np.sqrt(np.mean(alpha_err ** 2))),
        "aoa_bias": float(np.mean(alpha_err)),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare model_a_newAE against Anna's AE from model_a_newAE_kopie "
            "and Anna's DDM from thesis/anna_modela on the same Model A test set."
        )
    )
    parser.add_argument(
        "--anna-ae-checkpoint",
        default=os.environ.get("ANNA_AE_CHECKPOINT", str(THIS_DIR / "checkpoint_ae" / "ae_state_dict.pt")),
    )
    parser.add_argument("--anna-ddm-checkpoint", default=os.environ.get("ANNA_DDM_CHECKPOINT", ""))
    parser.add_argument("--output-dir", default=str(THIS_DIR / "outputs" / "compare_anna_vs_model_a_newAE"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--anna-control-points", type=int, default=32)
    parser.add_argument("--anna-cp-layers", default="64,32")
    parser.add_argument("--anna-w-layers", default="64,32")
    parser.add_argument("--anna-w-multiplier", type=float, default=2.0)
    parser.add_argument("--anna-w-min", type=float, default=0.1)
    parser.add_argument("--anna-x-shift", type=float, default=0.0)
    parser.add_argument("--anna-x-scale", type=float, default=1.0)
    parser.add_argument("--anna-y-shift", type=float, default=0.0)
    parser.add_argument("--anna-y-scale", type=float, default=1.0)
    parser.add_argument("--also-te-aligned", action="store_true", help="Also evaluate AE metrics after applying Anna's TE alignment to the same set.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    out_dir = ensure_dir(Path(args.output_dir))

    prepared = kopie_pipeline.prepare_data_a()
    x_test = np.asarray(prepared["all_airfoils_test_np"], dtype=np.float32)

    anna_ae = build_anna_ae(args, device)
    own_bae, own_ae_stats = build_own_ae(device)

    ae_rows = []
    for mode in ("forward", "latent_z"):
        ae_rows.extend(
            [
                evaluate_ae_reconstruction("anna_ae_raw_test_set", anna_ae, x_test, device, args.batch_size, mode=mode),
                evaluate_ae_reconstruction("model_a_newAE_raw_test_set", own_bae, x_test, device, args.batch_size, mode=mode),
            ]
        )
    if args.also_te_aligned:
        x_test_te = te_align_xy(x_test)
        for mode in ("forward", "latent_z"):
            ae_rows.extend(
                [
                    evaluate_ae_reconstruction("anna_ae_te_aligned_test_set", anna_ae, x_test_te, device, args.batch_size, mode=mode),
                    evaluate_ae_reconstruction("model_a_newAE_te_aligned_test_set", own_bae, x_test_te, device, args.batch_size, mode=mode),
                ]
            )

    ddm_results = {
        "model_a_newAE": evaluate_own_ddm(prepared, own_bae, device),
        "anna": evaluate_anna_ddm_if_available(args, prepared, anna_ae, device),
    }

    summary = {
        "definition": "Same-set comparison on model_a_newAE_kopie.prepare_data_a().",
        "device": device,
        "paths": {
            "anna_ae_checkpoint": args.anna_ae_checkpoint or None,
            "anna_ddm_checkpoint": args.anna_ddm_checkpoint or None,
            "model_a_newAE_ae_checkpoint": str(own_model.AE_STATE_PATH),
            "model_a_newAE_ddm_checkpoint": str(own_model.DDM_STATE_PATH),
        },
        "test_set": {
            "ae_airfoils": int(len(x_test)),
            "ddm_pairs": int(len(prepared["target_airfoils_test_np"])),
        },
        "ae_reconstruction": ae_rows,
        "ddm_generation": ddm_results,
    }

    with open(out_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=json_default)
    write_csv(out_dir / "ae_reconstruction_comparison.csv", ae_rows)

    print(json.dumps(summary, indent=2, default=json_default))
    print(f"\nSaved comparison to: {out_dir}")


if __name__ == "__main__":
    main()
