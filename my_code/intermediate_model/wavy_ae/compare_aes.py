"""Side-by-side reconstruction comparison of two trained Bezier AEs on the
waviest test contours: target (black) | AE A (orange) | AE B (purple),
full overlay + mid-chord zoom, with per-contour shape_mse in the titles.

Run on the cluster where the trained wavy_ae checkpoint lives, e.g.:

    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae
    python compare_aes.py \
      --data_dir /cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data \
      --ckpt_a /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie/checkpoint_ae/ae_state_dict.pt \
      --ckpt_b outputs/wavy_ae_cp48/wavy_ae_best.pt \
      --label_a "current 32CP" --label_b "new 48CP" \
      --out outputs/compare_32cp_vs_48cp_waviest.png
"""
from pathlib import Path
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401
    plt.style.use("science")
except Exception:
    pass

from wavy_ae.bezier_autoencoder import BezierAutoencoder
from wavy_ae.data import load_raw_splits, renorm_batch, waviness_scores
from wavy_ae.metrics import ae_roundtrip, renorm_airfoil


def load_ae(ckpt_path, device, n_control_points=None):
    """Rebuild the AE with the SAME architecture it was trained with (read from the
    checkpoint's stored config), then load the weights. Falls back to the model_a
    defaults (32 CP, [64,32] encoder) for a bare state_dict like model_a's."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cp_layers, w_layers, w_multiplier, w_min = [64, 32], [64, 32], 2.0, 0.1
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        cfg = ckpt.get("config", {}) or {}
        ncp = n_control_points or cfg.get("n_control_points") or ckpt.get("n_control_points") or 32
        if cfg.get("cp_layers"):
            cp_layers = list(cfg["cp_layers"])
        if cfg.get("w_layers"):
            w_layers = list(cfg["w_layers"])
        if cfg.get("w_multiplier") is not None:
            w_multiplier = cfg["w_multiplier"]
        if cfg.get("w_min") is not None:
            w_min = cfg["w_min"]
    else:
        state = ckpt
        ncp = n_control_points or 32
    ae = BezierAutoencoder(
        n_control_points=int(ncp), n_data_points=192,
        cp_layers=cp_layers, w_layers=w_layers,
        w_multiplier=w_multiplier, w_min=w_min,
        batch_size=64, auto_batch=True,
    ).to(device)
    res = ae.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"[load {ckpt_path}] missing={list(res.missing_keys)} unexpected={list(res.unexpected_keys)}")
    ae.eval()
    return ae, int(ncp)


def per_xy_mse(target_renorm, recon):
    """Per-contour xy reconstruction MSE (per-point, renormalized frame) — the
    chosen comparison criterion (xy, not the upper/lower shape_mse)."""
    out = np.full(len(target_renorm), np.nan, np.float32)
    for i in range(len(target_renorm)):
        r = renorm_airfoil(recon[i])
        t = target_renorm[i]
        if r is not None and r.shape == t.shape and np.all(np.isfinite(r)):
            out[i] = float(np.mean((r - t) ** 2))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--ckpt_a", required=True, help="baseline AE (e.g. model_a 32-CP)")
    p.add_argument("--ckpt_b", required=True, help="new AE (e.g. wavy_ae_cp48 best)")
    p.add_argument("--ncp_a", type=int, default=None, help="default: read from ckpt_a (fallback 32 for a bare state_dict like model_a)")
    p.add_argument("--ncp_b", type=int, default=None, help="default: read from ckpt_b")
    p.add_argument("--label_a", default="AE A")
    p.add_argument("--label_b", default="AE B")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", default="ae_compare_waviest.png")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    _, _, af_test = load_raw_splits(args.data_dir)
    te = renorm_batch(np.asarray(af_test, dtype=np.float32))
    wav = waviness_scores(te)

    ae_a, ncp_a = load_ae(args.ckpt_a, device, args.ncp_a)
    ae_b, ncp_b = load_ae(args.ckpt_b, device, args.ncp_b)
    ra = ae_roundtrip(ae_a, te, device)
    rb = ae_roundtrip(ae_b, te, device)
    mse_a = per_xy_mse(te, ra)
    mse_b = per_xy_mse(te, rb)

    order = np.argsort(-wav)[:args.n]
    print(f"xy_mse_reconstruction mean (all test): "
          f"{args.label_a}({ncp_a}CP)={np.nanmean(mse_a):.3e}  "
          f"{args.label_b}({ncp_b}CP)={np.nanmean(mse_b):.3e}")
    print(f"xy_mse_reconstruction mean (waviest {args.n}): "
          f"{args.label_a}={np.nanmean(mse_a[order]):.3e}  "
          f"{args.label_b}={np.nanmean(mse_b[order]):.3e}")

    rows = len(order)
    fig, ax = plt.subplots(rows, 2, figsize=(11, 2.4 * rows))
    if rows == 1:
        ax = np.asarray([ax])
    la = f"{args.label_a} ({ncp_a}CP)"
    lb = f"{args.label_b} ({ncp_b}CP)"
    for r, idx in enumerate(order):
        t = te[idx]
        for col, zoom in enumerate((False, True)):
            a = ax[r, col]
            a.plot(t[0], t[1], color="black", lw=1.5, label="target")
            a.plot(ra[idx][0], ra[idx][1], color="#ff7f0e", lw=1.1, label=la)
            a.plot(rb[idx][0], rb[idx][1], color="#9467bd", lw=1.1, label=lb)
            if zoom:
                a.set_xlim(0.2, 0.8)
                m = (t[0] >= 0.2) & (t[0] <= 0.8)
                if np.any(m):
                    ym = t[1][m]
                    pad = 0.02
                    a.set_ylim(float(ym.min()) - pad, float(ym.max()) + pad)
                a.set_xticks([]); a.set_yticks([]); a.grid(alpha=0.25)
                a.set_title(f"mid-chord  |  xy_mse {mse_a[idx]:.2e} → {mse_b[idx]:.2e}", fontsize=8)
            else:
                a.set_aspect("equal"); a.axis("off")
                a.set_title(f"idx {idx}  (waviness {wav[idx]:.3f})", fontsize=9)
            if r == 0 and col == 0:
                a.legend(loc="upper right", fontsize=7)
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=200)
    plt.close(fig)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
