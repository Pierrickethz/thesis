"""Standalone AE smoothing analysis.

Question this answers: does the shared Bezier autoencoder *preserve* the
mid-chord "waves" of the airfoils, or does it smooth them away? If the AE
already smooths them, no improvement to the diffusion model can ever recover
them. We encode->decode the test airfoils with the exact same convention the
gradient model uses, then compare target vs reconstruction:

  * global floor (xy mse / rmse)                 -> overall reconstruction quality
  * mid-chord surface rmse (x in [0.2, 0.8])     -> error where the waves live
  * mid-chord curvature "retained ratio"         -> std(recon curvature)/std(target)
        ~1.0  => waves preserved (AE is NOT the bottleneck)
        <0.6  => AE is smoothing the waves away

Run:  python analyze_ae.py
"""
from __future__ import annotations
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots  # noqa: F401
    plt.style.use("science")
except Exception:
    pass

from gradient_diffusion_model.config import Config
from gradient_diffusion_model.utils import pick_device
from gradient_diffusion_model.bezier_autoencoder import BezierAutoencoder
from gradient_diffusion_model.dataset import load_raw_splits
from gradient_diffusion_model.metrics import split_upper_lower, renorm_airfoil, shape_distance

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]

# Fixed chord grid for surface / curvature comparison.
GRID = np.linspace(0.0, 1.0, 200, dtype=np.float32)
MID = (GRID >= 0.2) & (GRID <= 0.8)


def resolve_existing(*candidates):
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return Path(candidates[0])


def _md5(path: Path) -> str:
    p = Path(path)
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else "<missing>"


def load_ae(cfg: Config, device):
    ae = BezierAutoencoder(
        n_control_points=cfg.n_control_points,
        n_data_points=cfg.n_data_points,
        batch_size=cfg.batch_size,
        auto_batch=True,
    ).to(device)
    ckpt_path = Path(cfg.ae_checkpoint)
    print(f"[AE] checkpoint: {ckpt_path}  exists={ckpt_path.exists()}  md5={_md5(ckpt_path)}")
    ckpt = torch.load(cfg.ae_checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    res = ae.load_state_dict(state, strict=False)
    print(f"[AE] missing={list(res.missing_keys)} unexpected={list(res.unexpected_keys)}")
    ae.eval()
    return ae


@torch.no_grad()
def ae_roundtrip(ae, airfoils_np, cfg, device, batch_size=256):
    try:
        ae.change_auto_batch(True)
    except Exception:
        pass
    x = torch.tensor(np.asarray(airfoils_np, dtype=np.float32))
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].clone().to(device)
        z = ae.encode(xb, z_ae_mode=cfg.z_ae_mode, normalize_output=cfg.normalize_z)
        rec = ae.decode_z(z, z_ae_mode=cfg.z_ae_mode, normalized_data=cfg.normalize_z, denormalize_output=True)[0]
        out.append(rec.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def surfaces(xy):
    """Return (y_upper, y_lower) sampled on the fixed GRID, or None."""
    r = renorm_airfoil(xy)
    if r is None:
        return None
    s = split_upper_lower(r)
    if s is None:
        return None
    g, yu, yl = s
    return (np.interp(GRID, g, yu).astype(np.float32), np.interp(GRID, g, yl).astype(np.float32))


def mid_curv_std(y):
    """Std of the 2nd difference (curvature proxy) over the mid-chord band."""
    c = np.diff(y, n=2)               # aligned with GRID[1:-1]
    cm = c[MID[1:-1]]
    return float(np.std(cm)) if cm.size else float("nan")


def main():
    cfg = Config()
    cfg.data_dir = str(resolve_existing(
        "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
        PROJECT_ROOT / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
    ))
    cfg.ae_checkpoint = str(resolve_existing(
        "/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie/checkpoint_ae/ae_state_dict.pt",
        HERE.parent / "model_a_newAE_kopie" / "checkpoint_ae" / "ae_state_dict.pt",
    ))
    device = pick_device("cpu" if not torch.cuda.is_available() else cfg.device)
    out_dir = HERE / "outputs" / "ae_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[data] {cfg.data_dir}")
    print(f"[device] {device}  [out] {out_dir}")

    ae = load_ae(cfg, device)

    # Use the test-split airfoils (the same shapes the model is scored against).
    (_, _), (_, _), (_, af_test) = load_raw_splits(cfg.data_dir)
    af_test = np.asarray(af_test, dtype=np.float32)
    print(f"[data] test airfoils: {af_test.shape}")

    recon = ae_roundtrip(ae, af_test, cfg, device)

    # ----- per-airfoil metrics -----
    # NOTE: compute the reconstruction error on *renormalized* contours (chord->[0,1],
    # TE centered), exactly like the model's generation metric and the reported AE floor.
    # A raw-coordinate MSE is dominated by global chord/offset differences and is misleading.
    rows = []
    for i in range(len(af_test)):
        t = af_test[i]
        r = recon[i]
        tr = renorm_airfoil(t)
        rr = renorm_airfoil(r)
        if tr is not None and rr is not None and tr.shape == rr.shape:
            xy_mse = float(np.mean((rr - tr) ** 2))
            xy_mse_raw = float(np.mean((r - t) ** 2))
        else:
            xy_mse = float(np.mean((r - t) ** 2))
            xy_mse_raw = xy_mse
        st = surfaces(t)
        sr = surfaces(r)
        row = {"idx": i, "xy_mse": xy_mse, "xy_rmse": float(np.sqrt(xy_mse)), "xy_mse_raw": xy_mse_raw}
        # parameterization-invariant shape floor (same metric as the model's shape_mse)
        sd = shape_distance(tr, rr) if (tr is not None and rr is not None) else None
        row["shape_mse"] = float(sd["mse"]) if sd is not None else float("nan")
        if st is not None and sr is not None:
            tu, tl = st
            ru, rl = sr
            row["mid_upper_rmse"] = float(np.sqrt(np.mean((ru[MID] - tu[MID]) ** 2)))
            row["mid_lower_rmse"] = float(np.sqrt(np.mean((rl[MID] - tl[MID]) ** 2)))
            t_wave = mid_curv_std(tu)
            r_wave = mid_curv_std(ru)
            row["target_waviness"] = t_wave
            row["recon_waviness"] = r_wave
            row["waviness_retained"] = float(r_wave / t_wave) if t_wave > 1e-9 else float("nan")
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ae_analysis_per_airfoil.csv", index=False)

    # ----- aggregate verdict: AE floor stratified by target waviness -----
    floor_mse = float(df["xy_mse"].mean())
    floor_rmse = float(np.sqrt(floor_mse))
    valid = df.dropna(subset=["waviness_retained"]).copy()

    MODEL_XY_RMSE = 0.00897  # current gradient-DDPM generation xy_rmse, for reference

    def _summ(name, sub):
        n = len(sub)
        mse = float(sub["xy_mse"].mean()) if n else float("nan")
        return {
            "group": name,
            "n": int(n),
            "xy_mse": mse,
            "xy_rmse": float(np.sqrt(mse)) if n else float("nan"),
            "shape_mse": float(sub["shape_mse"].mean()) if n else float("nan"),
            "mid_upper_rmse": float(sub["mid_upper_rmse"].mean()) if n else float("nan"),
            "waviness_retained_median": float(sub["waviness_retained"].median()) if n else float("nan"),
        }

    strata = [_summ("all", valid)]
    if len(valid):
        q33 = valid["target_waviness"].quantile(0.33)
        q66 = valid["target_waviness"].quantile(0.66)
        q90 = valid["target_waviness"].quantile(0.90)
        strata += [
            _summ("smooth third", valid[valid.target_waviness <= q33]),
            _summ("middle third", valid[(valid.target_waviness > q33) & (valid.target_waviness <= q66)]),
            _summ("wavy third",   valid[valid.target_waviness > q66]),
            _summ("waviest 10%",  valid[valid.target_waviness >= q90]),
        ]
    strat_df = pd.DataFrame(strata)
    strat_df.to_csv(out_dir / "ae_floor_by_waviness.csv", index=False)

    print("\n" + "=" * 78)
    print("AE SMOOTHING ANALYSIS  (reconstruction floor stratified by mid-chord waviness)")
    print("=" * 78)
    floor_mse_raw = float(df["xy_mse_raw"].mean())
    floor_shape = float(df["shape_mse"].mean())
    MODEL_SHAPE_MSE = 0.00145  # current gradient-DDPM generation shape_mse, for reference
    print(f"global floor (renorm): xy_mse={floor_mse:.3e}  xy_rmse={floor_rmse:.5f}  shape_mse={floor_shape:.3e}  (n={len(df)})")
    print(f"global floor (raw)   : xy_mse={floor_mse_raw:.3e}  xy_rmse={np.sqrt(floor_mse_raw):.5f}  (global offset/scale, ignore)")
    print(f"reference (model gen): xy_rmse={MODEL_XY_RMSE:.5f}   shape_mse={MODEL_SHAPE_MSE:.3e}\n")
    print(f"{'group':<14}{'n':>6}{'xy_rmse':>11}{'shape_mse':>13}{'mid_up_rmse':>13}{'wave_retain':>13}")
    for s in strata:
        print(f"{s['group']:<14}{s['n']:>6}{s['xy_rmse']:>11.5f}{s['shape_mse']:>13.3e}"
              f"{s['mid_upper_rmse']:>13.5f}{s['waviness_retained_median']:>13.3f}")

    # verdict from the wavy third
    wavy_row = next((s for s in strata if s["group"] == "wavy third"), None)
    smooth_row = next((s for s in strata if s["group"] == "smooth third"), None)
    if wavy_row and smooth_row and np.isfinite(wavy_row["xy_mse"]) and smooth_row["xy_mse"] > 0:
        ratio = wavy_row["xy_mse"] / smooth_row["xy_mse"]
        retained = wavy_row["waviness_retained_median"]
        wavy_rmse = wavy_row["xy_rmse"]
        print(f"\nwavy/smooth xy_mse ratio: {ratio:.1f}x   |   wavy-third waviness retained: {retained:.2f}")
        if wavy_rmse >= 0.6 * MODEL_XY_RMSE:
            verdict = ("AE floor on WAVY contours is close to the model's error -> the AE *is* a "
                       "real limiter for exactly these shapes (improving the DDPM alone won't fully fix it).")
        elif retained < 0.6:
            verdict = "AE noticeably smooths the waves on wavy contours -> the AE contributes to the problem."
        else:
            verdict = ("Even on wavy contours the AE floor stays well below the model error -> "
                       "the bottleneck is the DDPM, not the AE.")
        print(f"VERDICT: {verdict}")
    print("=" * 78 + "\n")

    # ----- plot the WORST 20 reconstructions (highest xy_mse) -----
    worst = df.sort_values("xy_mse", ascending=False)["idx"].head(20).tolist()

    def _plot_grid(out_png, zoom_mid: bool):
        ncols, nrows = 4, 5
        fig, ax = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 2.6 * nrows))
        ax = np.asarray(ax).reshape(-1)
        for k, idx in enumerate(worst):
            a = ax[k]
            t = renorm_airfoil(af_test[idx]); r = renorm_airfoil(recon[idx])
            if t is None or r is None:
                a.axis("off"); continue
            a.plot(t[0], t[1], color="black", lw=1.3, label="target")
            a.plot(r[0], r[1], color="#9467bd", lw=1.1, label="AE recon")
            rmse = float(df.loc[df["idx"] == idx, "xy_rmse"].values[0])
            if zoom_mid:
                a.set_xlim(0.2, 0.8)
                st = surfaces(af_test[idx])
                if st is not None:
                    ymid = np.concatenate([st[0][MID], st[1][MID]]); pad = 0.02
                    a.set_ylim(float(ymid.min()) - pad, float(ymid.max()) + pad)
                a.grid(alpha=0.25)
                a.set_xticks([]); a.set_yticks([])
            else:
                a.set_aspect("equal"); a.axis("off")
            a.set_title(f"idx {idx} | rmse={rmse:.4f}", fontsize=9)
        for k in range(len(worst), len(ax)):
            ax[k].axis("off")
        ax[0].legend(loc="upper right", fontsize=7)
        fig.suptitle(
            "AE reconstruction — worst 20 test contours by xy_mse"
            + (" (mid-chord zoom)" if zoom_mid else " (full overlay)"),
            y=1.0,
        )
        plt.tight_layout()
        plt.savefig(out_png, dpi=200)
        plt.close(fig)
        print(f"[plot] {out_png}")

    _plot_grid(out_dir / "ae_worst20_full.png", zoom_mid=False)
    _plot_grid(out_dir / "ae_worst20_midchord.png", zoom_mid=True)
    print(f"[csv]  {out_dir / 'ae_analysis_per_airfoil.csv'}")
    print(f"[csv]  {out_dir / 'ae_floor_by_waviness.csv'}")


if __name__ == "__main__":
    main()
