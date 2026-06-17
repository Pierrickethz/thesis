"""
AE Comparison: xy | latent | xy reconstruction for the 3 autoencoders.

Models:
  1. bezier_cp128     – model_a_newAE_kopie_new   (Bezier, latent shape 3×128)
  2. sdf_bestae       – model_kandidat1_1_bestae   (SDF, latent shape 4×16×16)
  3. sdf_channelwise  – model_kandidat1_1_channelwise_ddm_new (SDF, same arch)

Each model produces one PNG with n_plot rows × 3 columns:
  col 0: input xy airfoil
  col 1: latent heatmap (Bezier: 3×128 heat; SDF: 4×16×16 stacked)
  col 2: reconstructed xy  (Bezier: line + control-point polygon overlay)

Usage:
  python run_comparison.py          # default args
  python run_comparison.py --n-plot 8 --device cuda
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Path resolution
# ──────────────────────────────────────────────────────────────────────────────

def _first_existing(*candidates: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
REPO_ROOT = THIS_DIR.parents[2]

DATA_DIR = _first_existing(
    Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"),
    REPO_ROOT / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
    Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"),
)
MODEL_A_DIR = _first_existing(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie_new"),
    INTERMEDIATE_DIR / "model_a_newAE_kopie_new",
)
SDF_BESTAE_DIR = _first_existing(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/other/sdf_trains/model_kandidat1_1_bestae"),
    INTERMEDIATE_DIR / "other" / "sdf_trains" / "model_kandidat1_1_bestae",
)
SDF_CHANNELWISE_DIR = _first_existing(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/other/sdf_trains/model_kandidat1_1_channelwise_ddm_new"),
    INTERMEDIATE_DIR / "other" / "sdf_trains" / "model_kandidat1_1_channelwise_ddm_new",
)
MODEL_A_SDF_DIR = _first_existing(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/Model_A_SDF"),
    REPO_ROOT / "Model_A_SDF",
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/other/Model_A_SDF"),
    INTERMEDIATE_DIR / "other" / "Model_A_SDF",
)

# SDF AE hyperparameters – must match the values used during training
SDF_AE_TAG = "64x64_spatial16x16x4_v1_basemse_copy"

# SOURCE_SWEEP_NAME from each model's model.py — where the shared AE checkpoint lives
SDF_BESTAE_SWEEP      = "ddm_model_a_refine_best_night"
SDF_CHANNELWISE_SWEEP = "ddm_model_a_alpha_study_200"
SDF_H, SDF_W = 64, 64
SDF_LATENT_C, SDF_LATENT_H, SDF_LATENT_W = 4, 16, 16
SDF_CHANNELS = (16, 32, 64)
SDF_CLAMP = 0.10
SDF_PAD_X = 0.05
SDF_PAD_Y = 0.10

# SDF AE training hyperparameters — match model_kandidat1_1_bestae/model.py exactly
SDF_AE_EPOCHS    = 120
SDF_AE_BS        = 64
SDF_AE_LR        = 1e-3
SDF_AE_GRAD_CLIP = 1.0
SDF_AE_NZ_THRESH = 0.010
SDF_AE_NZ_WEIGHT = 0.0   # "basemse" variant: no near-zero penalty

# Shared trained checkpoint — written by train_sdf_ae(), found by _resolve_sdf_checkpoint()
SDF_AE_SHARED_CKPT = THIS_DIR / "outputs" / "shared_ae" / f"sdf_ae_{SDF_AE_TAG}.pt"

AIRFOIL_XLIM = (-0.02, 1.02)
AIRFOIL_YLIM = (-0.18, 0.18)


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def import_module(name: str, path: Path, extra_sys_path: Path | None = None):
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_test_airfoils(data_dir: Path, n_samples: int, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Return a fixed selection of test airfoils and their metadata."""
    _, _, df_test = pd.read_pickle(data_dir / "train_test_val.pkl")
    _, _, airfoils_test = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    df_test = df_test.reset_index(drop=True)
    airfoils_test = np.asarray(airfoils_test, dtype=np.float32)

    rng = np.random.default_rng(seed)
    n = min(n_samples, len(df_test))
    indices = sorted(rng.choice(len(df_test), size=n, replace=False).tolist())

    xy = airfoils_test[indices]
    meta = [
        {
            "row_idx": int(i),
            "case_num": int(df_test.loc[i, "case_num"]) if "case_num" in df_test.columns else i,
            "slice_num": int(df_test.loc[i, "slice_num"]) if "slice_num" in df_test.columns else 0,
        }
        for i in indices
    ]
    return xy, meta


def build_sdf_spec(SDF_mod, airfoils: np.ndarray):
    arr = np.asarray(airfoils, dtype=np.float32)
    xmin, xmax = float(arr[:, 0, :].min()), float(arr[:, 0, :].max())
    ymin, ymax = float(arr[:, 1, :].min()), float(arr[:, 1, :].max())
    px = SDF_PAD_X * (xmax - xmin + 1e-9)
    py = SDF_PAD_Y * (ymax - ymin + 1e-9)
    return SDF_mod.SDFGridSpec(
        H=SDF_H, W=SDF_W,
        x_min=xmin - px, x_max=xmax + px,
        y_min=ymin - py, y_max=ymax + py,
        clamp=SDF_CLAMP,
    )


def load_all_airfoils_split(data_dir: Path):
    """Return (train_xy, val_xy, test_xy) arrays for SDF AE training."""
    train_af, val_af, test_af = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    return (
        np.asarray(train_af, dtype=np.float32),
        np.asarray(val_af,   dtype=np.float32),
        np.asarray(test_af,  dtype=np.float32),
    )


def train_sdf_ae(data_dir: Path, SDF_mod, out_ckpt: Path, device: str) -> Path:
    """
    Train a SpatialSDFAutoencoder from scratch on the full dataset and save the
    checkpoint to out_ckpt.  Returns out_ckpt.
    """
    print("[sdf_ae_train] loading all airfoil splits …")
    train_xy, val_xy, test_xy = load_all_airfoils_split(data_dir)

    all_xy = np.concatenate([train_xy, val_xy, test_xy], axis=0)
    spec = build_sdf_spec(SDF_mod, all_xy)

    print(f"[sdf_ae_train] converting {len(train_xy)} train + {len(val_xy)} val airfoils to SDF …")
    train_sdf = SDF_mod.batch_airfoils_to_sdf(train_xy, spec, verbose=True)
    val_sdf   = SDF_mod.batch_airfoils_to_sdf(val_xy,   spec, verbose=False)

    model = SDF_mod.SpatialSDFAutoencoder(
        H=SDF_H, W=SDF_W,
        latent_channels=SDF_LATENT_C,
        latent_h=SDF_LATENT_H,
        latent_w=SDF_LATENT_W,
        channels=SDF_CHANNELS,
    ).to(device)

    print(f"[sdf_ae_train] training {SDF_AE_EPOCHS} epochs …")
    model, _, _ = SDF_mod.SpatialSDFAutoencoder.train_model(
        model=model,
        sdf_train_np=train_sdf,
        sdf_val_np=val_sdf,
        epochs=SDF_AE_EPOCHS,
        batch_size=SDF_AE_BS,
        lr=SDF_AE_LR,
        device=device,
        grad_clip=SDF_AE_GRAD_CLIP,
        verbose_every=10,
        near_zero_threshold=SDF_AE_NZ_THRESH,
        near_zero_weight=SDF_AE_NZ_WEIGHT,
    )

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    print(f"[sdf_ae_train] saved → {out_ckpt}")
    return out_ckpt


def resample_curve(xy: np.ndarray, n: int = 256) -> np.ndarray | None:
    xy = np.asarray(xy, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[0] != 2 or xy.shape[1] < 2:
        return None
    seg = np.sqrt((np.diff(xy) ** 2).sum(axis=0))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-12:
        return None
    t = np.linspace(0.0, total, n, dtype=np.float32)
    return np.stack([np.interp(t, arc, xy[0]), np.interp(t, arc, xy[1])], axis=0)


def xy_mse(orig: np.ndarray, recon: np.ndarray | None, n: int = 256) -> float:
    if recon is None:
        return float("nan")
    a = resample_curve(orig, n)
    b = resample_curve(recon, n)
    if a is None or b is None:
        return float("nan")
    return float(np.mean((a - b) ** 2))


# ──────────────────────────────────────────────────────────────────────────────
# Bezier AE evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_bezier(
    model_a_dir: Path,
    xy: np.ndarray,
    device: str,
    batch_size: int,
    ckpt_path: Path,
) -> tuple[np.ndarray, list[np.ndarray | None], list[np.ndarray | None]]:
    """
    Returns:
        latents  – (N, 3, 128) control-point latent per sample
        recon_xy – list of (2, n_pts) arrays in original xy space
        cp_xy    – list of (2, 128) control-point arrays (denormalized)
    """
    mod = import_module("ae_cmp_model_a", model_a_dir / "model.py", extra_sys_path=model_a_dir)
    ae = mod.build_ae().to(device)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Bezier AE checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    ae.load_state_dict(state)
    ae.eval()

    latents_list, recon_list, cp_list = [], [], []
    with torch.no_grad():
        try:
            ae.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(xy), batch_size):
            batch = xy[start : start + batch_size]
            x = torch.from_numpy(np.asarray(batch, dtype=np.float32)).to(device)
            # encode with internal scaling; z shape = (B, 3, 128)
            z = ae.encode(x, return_z=True, normalize_output=False, scale_input=True)
            # decode with denormalization so output is in original xy space
            recon_xy_t, _, _ = ae.decode_z(z, z_ae_mode=False, denormalize_output=True, normalized_data=False)
            # grab control points to overlay on reconstruction
            _, _, _, cp, _w = ae.forward(x)
            latents_list.append(z.detach().cpu().numpy().astype(np.float32))
            for r in recon_xy_t.detach().cpu().numpy().astype(np.float32):
                recon_list.append(r)
            for c in cp.detach().cpu().numpy().astype(np.float32):
                c_out = c.copy()
                c_out[0] = c_out[0] / float(ae.x_scaler[1]) + float(ae.x_scaler[0])
                c_out[1] = c_out[1] / float(ae.y_scaler[1]) + float(ae.y_scaler[0])
                cp_list.append(c_out)

    return np.concatenate(latents_list, axis=0), recon_list, cp_list


# ──────────────────────────────────────────────────────────────────────────────
# SDF AE evaluation
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_sdf_checkpoint(sdf_dir: Path, source_sweep_name: str | None) -> Path | None:
    """
    Search order:
      1. shared checkpoint trained by this script (AE_Comparison/outputs/shared_ae/)
      2. <model_dir>/checkpoints/shared_ae/sdf_ae_TAG.pt
      3. <cluster_root or repo_root>/outputs/model_a/ddm_sweeps/<sweep>/shared_ae/
    """
    fname = f"sdf_ae_{SDF_AE_TAG}.pt"
    # 1. shared trained checkpoint from this script
    if SDF_AE_SHARED_CKPT.exists():
        return SDF_AE_SHARED_CKPT
    # 2. local model checkpoints
    local = sdf_dir / "checkpoints" / "shared_ae" / fname
    if local.exists():
        return local
    # 3. sweep outputs (same search order as model code)
    if source_sweep_name:
        for root in [Path("/cluster/home/pdeboer/thesis"), REPO_ROOT]:
            candidate = root / "outputs" / "model_a" / "ddm_sweeps" / source_sweep_name / "shared_ae" / fname
            if candidate.exists():
                return candidate
    return None


def evaluate_sdf(
    model_name: str,
    sdf_dir: Path,
    xy: np.ndarray,
    xy_for_spec: np.ndarray,
    device: str,
    batch_size: int,
    data_dir: Path = DATA_DIR,
    ckpt_path: Path | None = None,
    source_sweep_name: str | None = None,
) -> tuple[np.ndarray, list[np.ndarray | None]]:
    """
    Load existing SDF AE checkpoint and encode/decode xy.

    Returns:
        latents  – (N, 4, 16, 16) spatial latent per sample
        recon_xy – list of (2, n_pts) arrays or None if no contour found
    """
    sdf_py = sdf_dir / "components" / "SDF.py"
    if not sdf_py.exists():
        sdf_py = sdf_dir / "SDF.py"
    SDF_mod = import_module(f"ae_cmp_sdf_{model_name}", sdf_py, extra_sys_path=sdf_py.parent.parent)

    spec = build_sdf_spec(SDF_mod, xy_for_spec)

    model = SDF_mod.SpatialSDFAutoencoder(
        H=SDF_H, W=SDF_W,
        latent_channels=SDF_LATENT_C,
        latent_h=SDF_LATENT_H,
        latent_w=SDF_LATENT_W,
        channels=SDF_CHANNELS,
    ).to(device)

    if ckpt_path is None or not ckpt_path.exists():
        resolved = _resolve_sdf_checkpoint(sdf_dir, source_sweep_name)
        if resolved is not None:
            ckpt_path = resolved
        else:
            print(f"[{model_name}] no checkpoint found — training SDF AE from scratch …")
            ckpt_path = train_sdf_ae(data_dir, SDF_mod, SDF_AE_SHARED_CKPT, device)
    print(f"[{model_name}] loading SDF AE checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()

    print(f"[{model_name}] converting {len(xy)} airfoils to SDF …")
    sdf_np = SDF_mod.batch_airfoils_to_sdf(xy, spec, verbose=False)

    latents_list, recon_xy = [], []
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            batch = torch.from_numpy(
                np.asarray(sdf_np[start : start + batch_size], dtype=np.float32)
            ).to(device)
            z = model.encode_sdf(batch)
            recon_sdf, _, _ = model.decode_z(z)
            latents_list.append(z.detach().cpu().numpy().astype(np.float32))
            for s in recon_sdf.detach().cpu().numpy().astype(np.float32):
                pts = SDF_mod.sdf_to_airfoil_points_xy(
                    s, spec=spec, level=0.0, min_points=10, upsample_factor=8
                )
                recon_xy.append(pts)

    return np.concatenate(latents_list, axis=0), recon_xy


def evaluate_direct_sdf(
    model_a_sdf_dir: Path,
    xy: np.ndarray,
    xy_for_spec: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray | None], Any]:
    """
    Model_A_SDF has NO autoencoder — the raw SDF field IS the latent.

    Returns:
        latents  – (N, 1, 64, 64) raw SDF grids
        recon_xy – contour extraction of each SDF (roundtrip xy)
        spec     – SDF domain spec (has .x_min, .x_max, .y_min, .y_max)
    """
    sdf_py = model_a_sdf_dir / "components" / "SDF.py"
    SDF_mod = import_module("ae_cmp_sdf_model_a_sdf", sdf_py, extra_sys_path=sdf_py.parent.parent)

    spec = build_sdf_spec(SDF_mod, xy_for_spec)

    print(f"[model_a_sdf] converting {len(xy)} airfoils to SDF …")
    sdf_np = SDF_mod.batch_airfoils_to_sdf(xy, spec, verbose=False)  # (N, 1, H, W)

    recon_xy = []
    for i in range(len(sdf_np)):
        pts = SDF_mod.sdf_to_airfoil_points_xy(
            sdf_np[i], spec=spec, level=0.0, min_points=10, upsample_factor=8
        )
        recon_xy.append(pts)

    return sdf_np.astype(np.float32), recon_xy, spec


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def _sdf_latent_grid(z: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Build a 2×2 composite image from a (4, H, W) SDF latent.

    All channels are normalised together (2nd–98th percentile) so the colours
    are directly comparable across channels and match the real model's output.
    A 2-pixel neutral separator is placed between channel panels.

    Returns (composite_img, vmin, vmax).
    """
    z = np.asarray(z, dtype=np.float32)   # (4, H, W)
    C, H, W = z.shape
    sep = 2
    vmin = float(np.percentile(z, 2))
    vmax = float(np.percentile(z, 98))
    if abs(vmax - vmin) < 1e-8:
        vmin, vmax = float(z.min()), float(z.max()) + 1e-8

    # Fill separator with midpoint so it appears neutral
    mid = 0.5 * (vmin + vmax)
    n_cols = min(C, 2)
    n_rows = (C + n_cols - 1) // n_cols
    grid = np.full((n_rows * H + (n_rows - 1) * sep,
                    n_cols * W + (n_cols - 1) * sep), mid, dtype=np.float32)
    for ch in range(C):
        r, c = divmod(ch, n_cols)
        r0, c0 = r * (H + sep), c * (W + sep)
        grid[r0 : r0 + H, c0 : c0 + W] = z[ch]
    return grid, vmin, vmax


def _bezier_latent_img(z: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Convert (3, 128) Bezier latent to 2D image with symmetric normalisation."""
    z = np.asarray(z, dtype=np.float32)
    if z.ndim == 3 and z.shape[0] == 1:
        z = z[0]
    elif z.ndim == 1:
        z = z[None, :]
    vmax = float(np.percentile(np.abs(z), 98)) if z.size else 1.0
    if vmax < 1e-8:
        vmax = 1.0
    return z, -vmax, vmax


def _draw_channel_labels(ax, n_channels: int, n_cols: int, H: int, W: int, sep: int) -> None:
    """Overlay channel index labels on the 2×2 SDF latent composite."""
    total_h = n_channels // n_cols * (H + sep) - sep + H * (n_channels % n_cols > 0)
    total_w = n_cols * (W + sep) - sep
    for ch in range(n_channels):
        r, c = divmod(ch, n_cols)
        # Centre of each cell in image-fraction coordinates
        cy = (r * (H + sep) + H * 0.5) / (total_h + 1e-6)
        cx = (c * (W + sep) + W * 0.5) / (total_w + 1e-6)
        ax.text(cx, cy, f"ch{ch}", transform=ax.transAxes,
                ha="center", va="center", fontsize=7, color="white",
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.35, pad=1, linewidth=0))


def plot_ae_comparison(
    model_name: str,
    xy: np.ndarray,
    latents: np.ndarray,
    recon_xy: list[np.ndarray | None],
    meta: list[dict],
    out_path: Path,
    n_plot: int,
    cp_xy: list[np.ndarray | None] | None = None,
    latent_type: str = "generic",   # "sdf" | "bezier" | "raw_sdf" | "generic"
    sdf_extent: tuple | None = None,  # (x_min, x_max, y_min, y_max) for raw_sdf physical coords
) -> None:
    """
    One PNG: n_plot rows × 3 columns.
      col 0: input airfoil xy
      col 1: latent heatmap
              – sdf:    4 channels shown as 2×2 grid with shared colour scale
              – bezier: (3, 128) heatmap with symmetric normalisation
      col 2: reconstructed xy  (+ control-point polygon if cp_xy given)
    """
    n = min(n_plot, len(xy))
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.2 * n), squeeze=False)

    for row in range(n):
        m = meta[row]
        title_tag = f"case {m['case_num']} s{m.get('slice_num', 0)}"

        # col 0: input xy
        ax = axes[row, 0]
        pts = np.asarray(xy[row], dtype=np.float32)
        ax.plot(pts[0], pts[1], color="black", lw=1.5)
        ax.set_xlim(*AIRFOIL_XLIM)
        ax.set_ylim(*AIRFOIL_YLIM)
        ax.set_aspect("equal")
        ax.axis("off")
        if row == 0:
            ax.set_title("input xy", fontsize=11)
        ax.text(0.5, -0.04, title_tag, transform=ax.transAxes,
                ha="center", va="top", fontsize=7, color="#555555")

        # col 1: latent heatmap
        ax = axes[row, 1]
        z = latents[row]

        if latent_type == "sdf" and z.ndim == 3:
            C, H, W = z.shape
            img, vmin, vmax = _sdf_latent_grid(z)
            ax.imshow(img, aspect="auto", cmap="plasma", vmin=vmin, vmax=vmax,
                      interpolation="nearest")
            # draw channel labels (ch0..ch3) centred in each quadrant
            _draw_channel_labels(ax, C, min(C, 2), H, W, 2)
        elif latent_type == "raw_sdf":
            # Single-channel SDF with the same image layout as Model_A_SDF chain plots.
            sdf2d = np.asarray(z, dtype=np.float32)
            if sdf2d.ndim == 3 and sdf2d.shape[0] == 1:
                sdf2d = sdf2d[0]
            if sdf_extent is not None and len(sdf_extent) >= 5:
                vmin = -float(sdf_extent[4])
                vmax = float(sdf_extent[4])
            else:
                vmin = float(sdf2d.min())
                vmax = float(sdf2d.max())
            if sdf_extent is not None:
                x_min, x_max, y_min, y_max = sdf_extent[:4]
                ax.imshow(sdf2d, cmap="plasma", vmin=vmin, vmax=vmax,
                          interpolation="nearest", origin="lower",
                          extent=[x_min, x_max, y_min, y_max],
                          aspect="auto")
            else:
                ax.imshow(sdf2d, aspect="auto", cmap="plasma",
                          vmin=vmin, vmax=vmax, interpolation="nearest")
        elif latent_type == "bezier" or z.ndim == 2:
            img, vmin, vmax = _bezier_latent_img(z)
            ax.imshow(img, aspect="auto", cmap="plasma", vmin=vmin, vmax=vmax,
                      interpolation="nearest")
        else:
            # Fallback for any other shape
            arr = np.asarray(z, dtype=np.float32).reshape(-1, 1) if z.ndim == 1 else np.asarray(z)
            vmax = float(np.max(np.abs(arr))) or 1.0
            ax.imshow(arr, aspect="auto", cmap="plasma", vmin=-vmax, vmax=vmax,
                      interpolation="nearest")

        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            shape_str = "×".join(str(d) for d in z.shape)
            ax.set_title(f"latent  ({shape_str})", fontsize=11)

        # col 2: reconstruction (+ control points for Bezier)
        ax = axes[row, 2]
        ax.set_xlim(*AIRFOIL_XLIM)
        ax.set_ylim(*AIRFOIL_YLIM)
        ax.set_aspect("equal")
        ax.axis("off")

        recon = recon_xy[row]
        if recon is not None:
            r = np.asarray(recon, dtype=np.float32)
            if r.ndim == 2 and r.shape[0] == 2:
                ax.plot(r[0], r[1], color="#8a5bd3", lw=1.5)
            else:
                ax.text(0.5, 0.5, "bad shape", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
        else:
            ax.text(0.5, 0.5, "no contour", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8)

        if cp_xy is not None and cp_xy[row] is not None:
            cp = np.asarray(cp_xy[row], dtype=np.float32)
            if cp.ndim == 2 and cp.shape[0] == 2:
                ax.plot(cp[0], cp[1], color="#ff7f0e", lw=0.9, alpha=0.8)
                ax.scatter(cp[0], cp[1], color="#ff7f0e", s=10, zorder=3, alpha=0.9)

        if row == 0:
            ax.set_title("xy reconstruction", fontsize=11)

    fig.suptitle(model_name, fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[{model_name}] saved → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ──────────────────────────────────────────────────────────────────────────────

def summarize_mses(name: str, mses: list[float]) -> dict[str, Any]:
    vals = np.asarray([v for v in mses if np.isfinite(v)], dtype=np.float64)
    return {
        "model": name,
        "metric": "xy_initial_vs_xy_final_mse",
        "n_samples": len(mses),
        "valid": int(vals.size),
        "valid_rate": float(vals.size / len(mses)) if mses else 0.0,
        "mse_mean": float(np.mean(vals)) if vals.size else None,
        "mse_median": float(np.median(vals)) if vals.size else None,
        "mse_std": float(np.std(vals)) if vals.size else None,
        "mse_min": float(np.min(vals)) if vals.size else None,
        "mse_max": float(np.max(vals)) if vals.size else None,
        "mse_p90": float(np.percentile(vals, 90)) if vals.size else None,
    }


def summarize(name: str, xy: np.ndarray, recon_xy: list[np.ndarray | None]) -> dict[str, Any]:
    return summarize_mses(name, [xy_mse(xy[i], recon_xy[i]) for i in range(len(xy))])


def print_xy_mse_report(results: dict[str, Any], per_model_mses: dict[str, list[float]]) -> None:
    print("\n─── XY initial vs final MSE (recomputed) ───────────────")
    print("  model                           valid/n     mean          median        std           min           p90           max")
    for name, mses in per_model_mses.items():
        s = summarize_mses(name, mses)
        results["models"][name] = s
        valid_n = f"{s['valid']}/{s['n_samples']}"
        def fmt(value):
            return "nan" if value is None else f"{value:.6e}"
        print(
            f"  {name:30s}  {valid_n:>7s}  "
            f"{fmt(s['mse_mean']):>12s}  "
            f"{fmt(s['mse_median']):>12s}  "
            f"{fmt(s['mse_std']):>12s}  "
            f"{fmt(s['mse_min']):>12s}  "
            f"{fmt(s['mse_p90']):>12s}  "
            f"{fmt(s['mse_max']):>12s}"
        )


def write_csv(path: Path, meta: list[dict], per_model_mses: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(meta[0].keys()) + [f"{k}_xy_mse" for k in per_model_mses]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, row in enumerate(meta):
            out = dict(row)
            for k, vals in per_model_mses.items():
                v = vals[i]
                out[f"{k}_xy_mse"] = "" if not np.isfinite(v) else f"{v:.12e}"
            w.writerow(out)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="AE comparison: xy | latent | xy reconstruction.")
    parser.add_argument("--n-plot", type=int, default=3, help="Airfoils to visualise per model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "outputs")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-a-dir", type=Path, default=MODEL_A_DIR)
    parser.add_argument("--sdf-bestae-dir", type=Path, default=SDF_BESTAE_DIR)
    parser.add_argument("--sdf-channelwise-dir", type=Path, default=SDF_CHANNELWISE_DIR)
    parser.add_argument("--model-a-sdf-dir", type=Path, default=MODEL_A_SDF_DIR)
    parser.add_argument(
        "--bezier-checkpoint",
        type=Path,
        default=MODEL_A_DIR / "checkpoint_ae" / "ae_state_dict.pt",
    )
    parser.add_argument(
        "--sdf-checkpoint-tag",
        default=SDF_AE_TAG,
        help="Tag used in the SDF AE checkpoint filename",
    )
    parser.add_argument(
        "--sdf-bestae-checkpoint", type=Path, default=None,
        help="Explicit path to sdf_bestae checkpoint (auto-resolved if not given)",
    )
    parser.add_argument(
        "--sdf-channelwise-checkpoint", type=Path, default=None,
        help="Explicit path to sdf_channelwise checkpoint (auto-resolved if not given)",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    out_dir: Path = args.out_dir
    plot_dir = out_dir / "plots"
    metrics_dir = out_dir / "metrics"
    plot_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    print(f"device = {device}")
    print(f"data   = {args.data_dir}")

    print("Loading test airfoils …")
    xy, meta = load_test_airfoils(args.data_dir, args.n_plot, args.seed)
    print(f"  {len(xy)} samples, shape {xy.shape}")
    (out_dir / "selected_samples.json").write_text(json.dumps(meta, indent=2))

    results: dict[str, Any] = {"device": device, "n_plot": args.n_plot, "models": {}}
    per_model_mses: dict[str, list[float]] = {}

    # ── 1. Bezier AE ──────────────────────────────────────────────────────────
    print("\n[bezier_cp128] evaluating …")
    z_bez, recon_bez, cp_bez = evaluate_bezier(
        args.model_a_dir, xy, device, args.batch_size, args.bezier_checkpoint
    )
    s = summarize("bezier_cp128", xy, recon_bez)
    results["models"]["bezier_cp128"] = s
    per_model_mses["bezier_cp128"] = [xy_mse(xy[i], recon_bez[i]) for i in range(len(xy))]
    print(f"  mse_mean={s['mse_mean']}  valid={s['valid_rate']:.3f}")
    plot_ae_comparison(
        "bezier_cp128  (model_a_newAE_kopie_new)",
        xy, z_bez, recon_bez, meta,
        plot_dir / "bezier_cp128_ae_comparison.png",
        n_plot=args.n_plot,
        cp_xy=cp_bez,
        latent_type="bezier",
    )

    # ── 2. SDF bestae ─────────────────────────────────────────────────────────
    print("\n[sdf_bestae] evaluating …")
    z_best, recon_best = evaluate_sdf(
        "sdf_bestae", args.sdf_bestae_dir, xy, xy, device, args.batch_size,
        data_dir=args.data_dir,
        ckpt_path=args.sdf_bestae_checkpoint,
        source_sweep_name=SDF_BESTAE_SWEEP,
    )
    s = summarize("sdf_bestae", xy, recon_best)
    results["models"]["sdf_bestae"] = s
    per_model_mses["sdf_bestae"] = [xy_mse(xy[i], recon_best[i]) for i in range(len(xy))]
    print(f"  mse_mean={s['mse_mean']}  valid={s['valid_rate']:.3f}")
    plot_ae_comparison(
        "sdf_bestae  (model_kandidat1_1_bestae)",
        xy, z_best, recon_best, meta,
        plot_dir / "sdf_bestae_ae_comparison.png",
        n_plot=args.n_plot,
        latent_type="sdf",
    )

    # ── 3. SDF channelwise ────────────────────────────────────────────────────
    print("\n[sdf_channelwise] evaluating …")
    z_cw, recon_cw = evaluate_sdf(
        "sdf_channelwise", args.sdf_channelwise_dir, xy, xy, device, args.batch_size,
        data_dir=args.data_dir,
        ckpt_path=args.sdf_channelwise_checkpoint,
        source_sweep_name=SDF_CHANNELWISE_SWEEP,
    )
    s = summarize("sdf_channelwise", xy, recon_cw)
    results["models"]["sdf_channelwise"] = s
    per_model_mses["sdf_channelwise"] = [xy_mse(xy[i], recon_cw[i]) for i in range(len(xy))]
    print(f"  mse_mean={s['mse_mean']}  valid={s['valid_rate']:.3f}")
    plot_ae_comparison(
        "sdf_channelwise  (model_kandidat1_1_channelwise_ddm_new)",
        xy, z_cw, recon_cw, meta,
        plot_dir / "sdf_channelwise_ae_comparison.png",
        n_plot=args.n_plot,
        latent_type="sdf",
    )

    # ── 4. Model_A_SDF (no AE — raw SDF is the latent) ───────────────────────
    print("\n[model_a_sdf] evaluating …")
    train_xy, val_xy, test_xy = load_all_airfoils_split(args.data_dir)
    xy_for_model_a_sdf_spec = np.concatenate([train_xy, val_xy, test_xy], axis=0)
    z_sdf, recon_sdf_direct, sdf_spec = evaluate_direct_sdf(
        args.model_a_sdf_dir, xy, xy_for_model_a_sdf_spec,
    )
    s = summarize("model_a_sdf", xy, recon_sdf_direct)
    results["models"]["model_a_sdf"] = s
    per_model_mses["model_a_sdf"] = [xy_mse(xy[i], recon_sdf_direct[i]) for i in range(len(xy))]
    print(f"  mse_mean={s['mse_mean']}  valid={s['valid_rate']:.3f}")
    plot_ae_comparison(
        "model_a_sdf  (Model_A_SDF — raw SDF, no AE)",
        xy, z_sdf, recon_sdf_direct, meta,
        plot_dir / "model_a_sdf_ae_comparison.png",
        n_plot=args.n_plot,
        latent_type="raw_sdf",
        sdf_extent=(sdf_spec.x_min, sdf_spec.x_max, sdf_spec.y_min, sdf_spec.y_max, sdf_spec.clamp),
    )

    # ── metrics ───────────────────────────────────────────────────────────────
    print_xy_mse_report(results, per_model_mses)
    (metrics_dir / "ae_comparison_metrics.json").write_text(json.dumps(results, indent=2))
    write_csv(metrics_dir / "ae_comparison_per_sample.csv", meta, per_model_mses)

    print(f"\nPlots saved to {plot_dir}")
    print(f"Metrics saved to {metrics_dir}")


if __name__ == "__main__":
    main()
