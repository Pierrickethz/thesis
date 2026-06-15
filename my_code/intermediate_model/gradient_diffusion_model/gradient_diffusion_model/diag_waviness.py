"""Waviness-stratified diagnosis for the gradient delta-z DDPM.

Tests the hypothesis that the model struggles on the smooth->wavy step:

  Step 1  smooth->wavy vs wavy->smooth: is the decoded error really worse when the
          target GAINS mid-chord waviness than when it LOSES it? Per bucket we also
          report the AE floor (encode->decode of the true target) so we can separate
          "model can't generate the wave" from "AE can't represent the wave".

  Step 2  the full per-step diagnosis (magnitude ratio, cos_raw, cos_norm) restricted
          to each direction bucket -> shows WHERE the smooth->wavy step breaks.

  +  continuous view: scatter of delta-waviness (next-current) vs decoded xy_mse, and
     vs the model-only residual (xy_mse - AE floor). Plus a secondary stratification by
     ABSOLUTE target waviness, to disentangle "direction of waviness change" from
     "target is wavy".

Waviness metric == wavy_ae's `waviness_scores`: std of the local 2nd difference
(curvature proxy) over the mid-chord points (renormalized x in [0.2, 0.8]).

Run:
    python -m gradient_diffusion_model.diag_waviness \
        --checkpoint outputs/gradient_ddpm_cp128_x0_progress_frac100/best.pt \
        --out outputs/gradient_ddpm_cp128_x0_progress_frac100/diag_waviness
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import scienceplots
    plt.style.use("science")
except Exception:
    pass

if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "gradient_diffusion_model"

from .utils import pick_device
from .diag_analyse import load_from_checkpoint, _batch
from .plotting import _decode_z
from .metrics import renorm_airfoil, save_json

def waviness_scores(airfoils, lo=0.2, hi=0.8):
    """wavy_ae waviness: std of the local 2nd difference over mid-chord points
    (renormalized x in [lo, hi]). Accepts (N,2,M) or (N,M,2)."""
    af = np.asarray(airfoils, dtype=np.float32)
    if af.ndim == 2:
        af = af[None]
    if af.shape[1] != 2 and af.shape[-1] == 2:
        af = np.transpose(af, (0, 2, 1))
    x = af[:, 0, :]
    xmin = x.min(axis=1, keepdims=True)
    chord = np.maximum(x.max(axis=1, keepdims=True) - xmin, 1e-8)
    xn = (x - xmin) / chord
    d2 = af[:, :, 2:] - 2.0 * af[:, :, 1:-1] + af[:, :, :-2]
    curv = np.linalg.norm(d2, axis=1)
    xmid = xn[:, 1:-1]
    mask = (xmid >= lo) & (xmid <= hi)
    out = np.zeros(len(af), dtype=np.float32)
    for i in range(len(af)):
        c = curv[i][mask[i]]
        out[i] = float(np.std(c)) if c.size else 0.0
    return out

def _cos_rows(a, b, eps=1e-12):
    a = a.reshape(a.shape[0], -1); b = b.reshape(b.shape[0], -1)
    return ((a * b).sum(1) / torch.clamp(a.norm(dim=1) * b.norm(dim=1), min=eps)).cpu().numpy()

@torch.no_grad()
def _generate_all(net, ddpm, ds, cfg, device, n_avg, bs=256):
    """Generate the predicted delta (normalized) for EVERY test pair, batched."""
    n = len(ds); zc, npnts = ds.delta_norm.shape[1], ds.delta_norm.shape[2]
    steps = getattr(cfg, "eval_ddim_steps", None)
    avg_mode = getattr(cfg, "eval_avg_mode", "mean")
    na = max(1, int(n_avg))
    outs = []
    for i in range(0, n, bs):
        idx = list(range(i, min(i + bs, n)))
        b = _batch(ds, idx, device)

        def one():
            if steps:
                return ddpm.ddim_sample(net, (len(idx), zc, npnts), b["grad"], b["z_current"],
                                        b["c"], b["alpha"], num_steps=int(steps))
            return ddpm.sample(net, (len(idx), zc, npnts), b["grad"], b["z_current"], b["c"], b["alpha"])
        samples = torch.stack([one() for _ in range(na)], 0)
        mean_delta = samples.mean(0)
        if avg_mode == "magpreserve" and na > 1:

            per_mag = samples.flatten(2).norm(dim=2).mean(0)
            mean_mag = mean_delta.flatten(1).norm(dim=1).clamp_min(1e-8)
            scale = (per_mag / mean_mag).view(-1, *([1] * (mean_delta.ndim - 1)))
            mean_delta = mean_delta * scale
        outs.append(mean_delta.cpu())
    return torch.cat(outs, 0)

@torch.no_grad()
def _per_pair_metrics(ae, net, ddpm, ds, pairs, stats, cfg, device):
    """Per-pair: cos_raw, cos_norm, magnitude_ratio, decoded xy_mse, AE-floor xy_mse."""
    n = len(ds)
    d_mean = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=device)
    d_std = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=device)

    dp_norm = _generate_all(net, ddpm, ds, cfg, device, getattr(cfg, "eval_n_avg", 1)).to(device)
    dt_norm = torch.from_numpy(ds.delta_norm).to(device)
    dp = dp_norm * d_std + d_mean
    dt = dt_norm * d_std + d_mean
    cos_raw = _cos_rows(dp, dt)
    cos_norm = _cos_rows(dp_norm, dt_norm)
    mag_ratio = (dp.reshape(n, -1).norm(dim=1) /
                 torch.clamp(dt.reshape(n, -1).norm(dim=1), min=1e-12)).cpu().numpy()

    z_current = torch.from_numpy(ds.z_current).to(device)
    z_next = torch.as_tensor(pairs["z_next"], dtype=torch.float32, device=device)
    gen_dec = _decode_z(ae, z_current + dp, cfg)
    ae_dec = _decode_z(ae, z_next, cfg)
    target = pairs["next_airfoils_np"]
    xy_mse = np.full(n, np.nan, np.float32); ae_floor = np.full(n, np.nan, np.float32)
    for i in range(n):
        t = renorm_airfoil(target[i])
        g = renorm_airfoil(gen_dec[i]); a = renorm_airfoil(ae_dec[i])
        if t is not None and g is not None and g.shape == t.shape:
            xy_mse[i] = float(np.mean((g - t) ** 2))
        if t is not None and a is not None and a.shape == t.shape:
            ae_floor[i] = float(np.mean((a - t) ** 2))
    return dict(cos_raw=cos_raw, cos_norm=cos_norm, mag_ratio=mag_ratio,
                xy_mse=xy_mse, ae_floor=ae_floor)

def _bucket_stats(mask, m, wav_next, delta_wav):
    idx = np.where(mask)[0]
    if idx.size == 0:
        return None
    xy = m["xy_mse"][idx]; fl = m["ae_floor"][idx]
    resid = xy - fl
    med = lambda a: float(np.nanmedian(a)) if np.isfinite(a).any() else float("nan")
    return {
        "n": int(idx.size),
        "delta_waviness_mean": float(np.mean(delta_wav[idx])),
        "target_waviness_mean": float(np.mean(wav_next[idx])),
        "xy_mse_median": med(xy), "xy_mse_mean": float(np.nanmean(xy)),
        "ae_floor_median": med(fl),
        "model_residual_median": med(resid),
        "cos_raw_median": float(np.median(m["cos_raw"][idx])),
        "cos_norm_median": float(np.median(m["cos_norm"][idx])),
        "magnitude_ratio_median": float(np.median(m["mag_ratio"][idx])),
    }

def _finite_mean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else float("nan")

def _finite_median(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else float("nan")

def _write_csv(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def _direction_labels(delta_wav, lo, hi):
    labels = np.full(len(delta_wav), "flat", dtype=object)
    labels[delta_wav <= lo] = "wavy_to_smooth"
    labels[delta_wav >= hi] = "smooth_to_wavy"
    return labels

def _case_and_progress_rows(pairs, m, wav_curr, wav_next, delta_wav, labels):
    case_nums = np.asarray(pairs["case_nums_np"], dtype=np.int64)
    slice_curr = np.asarray(pairs["slice_curr_np"], dtype=np.int64)
    progress = np.asarray(pairs["progress_np"], dtype=np.float32)
    if progress.ndim > 1:
        progress = progress.reshape(-1)
    residual = m["xy_mse"] - m["ae_floor"]
    per_pair = []
    for i in range(len(case_nums)):
        per_pair.append({
            "pair_index": int(i),
            "case_num": int(case_nums[i]),
            "slice_curr": int(slice_curr[i]),
            "progress": float(progress[i]),
            "direction": str(labels[i]),
            "waviness_current": float(wav_curr[i]),
            "waviness_next": float(wav_next[i]),
            "delta_waviness": float(delta_wav[i]),
            "xy_mse": float(m["xy_mse"][i]),
            "ae_floor": float(m["ae_floor"][i]),
            "model_residual": float(residual[i]),
            "cos_raw": float(m["cos_raw"][i]),
            "cos_norm": float(m["cos_norm"][i]),
            "magnitude_ratio": float(m["mag_ratio"][i]),
        })

    case_rows = []
    for cn in np.unique(case_nums):
        case_mask = case_nums == cn
        for direction in ("wavy_to_smooth", "flat", "smooth_to_wavy", "all"):
            mask = case_mask if direction == "all" else case_mask & (labels == direction)
            if not np.any(mask):
                continue
            case_rows.append({
                "case_num": int(cn),
                "direction": direction,
                "n_pairs": int(np.sum(mask)),
                "progress_mean": _finite_mean(progress[mask]),
                "delta_waviness_mean": _finite_mean(delta_wav[mask]),
                "delta_waviness_abs_mean": _finite_mean(np.abs(delta_wav[mask])),
                "xy_mse_mean": _finite_mean(m["xy_mse"][mask]),
                "xy_mse_median": _finite_median(m["xy_mse"][mask]),
                "ae_floor_mean": _finite_mean(m["ae_floor"][mask]),
                "model_residual_mean": _finite_mean(residual[mask]),
                "model_residual_median": _finite_median(residual[mask]),
                "cos_norm_median": _finite_median(m["cos_norm"][mask]),
                "magnitude_ratio_median": _finite_median(m["mag_ratio"][mask]),
            })

    progress_edges = np.asarray([0.0, 0.125, 0.25, 0.5, 0.75, 1.000001], dtype=np.float32)
    progress_rows = []
    for lo_p, hi_p in zip(progress_edges[:-1], progress_edges[1:]):
        p_mask = (progress >= lo_p) & (progress < hi_p)
        for direction in ("wavy_to_smooth", "flat", "smooth_to_wavy", "all"):
            mask = p_mask if direction == "all" else p_mask & (labels == direction)
            if not np.any(mask):
                continue
            progress_rows.append({
                "progress_lo": float(lo_p),
                "progress_hi": float(min(hi_p, 1.0)),
                "progress_mid": float(0.5 * (lo_p + min(hi_p, 1.0))),
                "direction": direction,
                "n_pairs": int(np.sum(mask)),
                "delta_waviness_abs_mean": _finite_mean(np.abs(delta_wav[mask])),
                "xy_mse_mean": _finite_mean(m["xy_mse"][mask]),
                "xy_mse_median": _finite_median(m["xy_mse"][mask]),
                "model_residual_mean": _finite_mean(residual[mask]),
                "model_residual_median": _finite_median(residual[mask]),
                "cos_norm_median": _finite_median(m["cos_norm"][mask]),
                "magnitude_ratio_median": _finite_median(m["mag_ratio"][mask]),
            })
    return per_pair, case_rows, progress_rows

def _plot_case_progress_difficulty(case_rows, progress_rows, out_png):
    colors = {
        "wavy_to_smooth": "#2ca02c",
        "flat": "#7f7f7f",
        "smooth_to_wavy": "#d62728",
        "all": "#1f77b4",
    }
    direction_names = ["wavy_to_smooth", "flat", "smooth_to_wavy"]
    sw_cases = [r for r in case_rows if r["direction"] == "smooth_to_wavy"]
    sw_cases = sorted(sw_cases, key=lambda r: r["model_residual_mean"], reverse=True)
    top_cases = [r["case_num"] for r in sw_cases[:30]]

    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    x = np.arange(len(top_cases))
    width = 0.26
    for j, direction in enumerate(direction_names):
        vals = []
        for cn in top_cases:
            row = next((r for r in case_rows if r["case_num"] == cn and r["direction"] == direction), None)
            vals.append(row["xy_mse_mean"] if row else np.nan)
        ax[0, 0].bar(x + (j - 1) * width, vals, width, color=colors[direction], label=direction.replace("_", "→"))
    ax[0, 0].set_xticks(x[:: max(1, len(x) // 10)])
    ax[0, 0].set_xticklabels([str(c) for c in top_cases][:: max(1, len(x) // 10)], rotation=45, ha="right")
    ax[0, 0].set_ylabel("mean decoded XY MSE")
    ax[0, 0].set_title("Worst smooth→wavy cases: mean XY-MSE by direction")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(axis="y", alpha=0.25)

    for direction in direction_names:
        rows = [r for r in progress_rows if r["direction"] == direction]
        rows = sorted(rows, key=lambda r: r["progress_mid"])
        ax[0, 1].plot(
            [r["progress_mid"] for r in rows],
            [r["xy_mse_mean"] for r in rows],
            "o-",
            color=colors[direction],
            label=direction.replace("_", "→"),
        )
    ax[0, 1].set_xlabel("normalized optimization progress")
    ax[0, 1].set_ylabel("mean decoded XY MSE")
    ax[0, 1].set_title("XY-MSE by progress and waviness direction")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.25)

    for direction in direction_names:
        rows = [r for r in progress_rows if r["direction"] == direction]
        rows = sorted(rows, key=lambda r: r["progress_mid"])
        ax[1, 0].plot(
            [r["progress_mid"] for r in rows],
            [r["model_residual_mean"] for r in rows],
            "o-",
            color=colors[direction],
            label=direction.replace("_", "→"),
        )
    ax[1, 0].axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax[1, 0].set_xlabel("normalized optimization progress")
    ax[1, 0].set_ylabel("mean model residual")
    ax[1, 0].set_title("Model-only residual by progress")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.25)

    for direction in direction_names:
        rows = [r for r in progress_rows if r["direction"] == direction]
        rows = sorted(rows, key=lambda r: r["progress_mid"])
        ax[1, 1].plot(
            [r["progress_mid"] for r in rows],
            [r["cos_norm_median"] for r in rows],
            "o-",
            color=colors[direction],
            label=f"{direction.replace('_', '→')} cos",
        )
        ax[1, 1].plot(
            [r["progress_mid"] for r in rows],
            [r["magnitude_ratio_median"] for r in rows],
            "s--",
            color=colors[direction],
            alpha=0.6,
            label=f"{direction.replace('_', '→')} mag",
        )
    ax[1, 1].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax[1, 1].set_xlabel("normalized optimization progress")
    ax[1, 1].set_ylabel("median cosine / magnitude ratio")
    ax[1, 1].set_title("Direction and magnitude by progress")
    ax[1, 1].legend(fontsize=6, ncol=2)
    ax[1, 1].grid(alpha=0.25)

    fig.suptitle("Lengthscale bottleneck: smooth→wavy steps are harder by case and progress", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=220)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--n_avg", type=int, default=None,
                   help="override eval_n_avg (sample averaging). Use 1 to test the averaging hypothesis.")
    p.add_argument("--avg_mode", choices=["mean", "magpreserve"], default=None,
                   help="how to combine the n_avg samples: 'mean' (default) or 'magpreserve' "
                        "(averaged direction rescaled to the mean individual magnitude).")
    args = p.parse_args()

    device = pick_device(args.device) if args.device else pick_device("cuda")
    cfg, ae, net, ddpm, stats, ds, pairs = load_from_checkpoint(args.checkpoint, device, args.data_dir)
    if args.n_avg is not None:
        cfg.eval_n_avg = int(args.n_avg)
        print(f"[wavi] eval_n_avg overridden -> {cfg.eval_n_avg}")
    if args.avg_mode is not None:
        cfg.eval_avg_mode = args.avg_mode
        print(f"[wavi] eval_avg_mode -> {cfg.eval_avg_mode}")
    out = Path(args.out) if args.out else Path(args.checkpoint).resolve().parent / "diag_waviness"
    out.mkdir(parents=True, exist_ok=True)

    wav_curr = waviness_scores(pairs["current_airfoils_np"])
    wav_next = waviness_scores(pairs["next_airfoils_np"])
    delta_wav = wav_next - wav_curr
    print(f"[wavi] pairs={len(ds)}  delta_waviness: p33={np.percentile(delta_wav,33):.4f} "
          f"p67={np.percentile(delta_wav,67):.4f}")

    m = _per_pair_metrics(ae, net, ddpm, ds, pairs, stats, cfg, device)

    lo, hi = np.percentile(delta_wav, 33), np.percentile(delta_wav, 67)
    labels = _direction_labels(delta_wav, lo, hi)
    per_pair_rows, case_rows, progress_rows = _case_and_progress_rows(
        pairs, m, wav_curr, wav_next, delta_wav, labels
    )
    _write_csv(per_pair_rows, out / "waviness_per_pair_metrics.csv")
    _write_csv(case_rows, out / "waviness_case_direction_metrics.csv")
    _write_csv(progress_rows, out / "waviness_progress_direction_metrics.csv")

    direction = {
        "wavy_to_smooth": _bucket_stats(delta_wav <= lo, m, wav_next, delta_wav),
        "flat":          _bucket_stats((delta_wav > lo) & (delta_wav < hi), m, wav_next, delta_wav),
        "smooth_to_wavy": _bucket_stats(delta_wav >= hi, m, wav_next, delta_wav),
    }

    tlo, thi = np.percentile(wav_next, 33), np.percentile(wav_next, 67)
    target_wav = {
        "smooth_target": _bucket_stats(wav_next <= tlo, m, wav_next, delta_wav),
        "mid_target":    _bucket_stats((wav_next > tlo) & (wav_next < thi), m, wav_next, delta_wav),
        "wavy_target":   _bucket_stats(wav_next >= thi, m, wav_next, delta_wav),
    }

    results = {
        "waviness_metric": "wavy_ae waviness_scores: std of mid-chord (x in [0.2,0.8]) 2nd-difference curvature",
        "n_pairs": int(len(ds)),
        "step1_2_by_waviness_direction": direction,
        "by_target_waviness": target_wav,
        "case_progress_outputs": {
            "per_pair_csv": "waviness_per_pair_metrics.csv",
            "case_direction_csv": "waviness_case_direction_metrics.csv",
            "progress_direction_csv": "waviness_progress_direction_metrics.csv",
            "case_progress_plot": "W3_case_progress_lengthscale_bottleneck.png",
        },
        "note": "model_residual = decoded xy_mse - AE floor (isolates the model from the AE limit).",
    }
    save_json(results, out / "waviness_diagnosis.json")

    order = ["wavy_to_smooth", "flat", "smooth_to_wavy"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    xs = np.arange(3); w = 0.26
    gen = [direction[k]["xy_mse_median"] for k in order]
    flo = [direction[k]["ae_floor_median"] for k in order]
    res = [direction[k]["model_residual_median"] for k in order]
    ax[0].bar(xs - w, gen, w, label="gen xy_mse", color="steelblue")
    ax[0].bar(xs, flo, w, label="AE floor", color="lightgray")
    ax[0].bar(xs + w, res, w, label="model residual (gen-floor)", color="tomato")
    ax[0].set_xticks(xs); ax[0].set_xticklabels([k.replace("_", "→") for k in order], fontsize=8)
    ax[0].set_ylabel("median xy_mse"); ax[0].set_title("Step 1: error by waviness direction")
    ax[0].legend(fontsize=7)
    good = np.isfinite(m["xy_mse"])
    ax[1].scatter(delta_wav[good], m["xy_mse"][good], s=5, alpha=0.3, color="steelblue")
    ax[1].axvline(0, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("Δ waviness (next − current)"); ax[1].set_ylabel("decoded xy_mse")
    ax[1].set_title("xy_mse vs Δ-waviness (smooth→wavy = right)"); ax[1].grid(alpha=0.3)
    resid_all = m["xy_mse"] - m["ae_floor"]
    good2 = np.isfinite(resid_all)
    ax[2].scatter(delta_wav[good2], resid_all[good2], s=5, alpha=0.3, color="tomato")
    ax[2].axvline(0, color="k", ls="--", lw=0.8); ax[2].axhline(0, color="k", ls=":", lw=0.8)
    ax[2].set_xlabel("Δ waviness (next − current)"); ax[2].set_ylabel("model residual (xy_mse − AE floor)")
    ax[2].set_title("model-only error vs Δ-waviness"); ax[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "W1_direction_and_scatter.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for axi, key, lbl, ref in [(ax[0], "cos_raw_median", "cos_raw (raw direction)", None),
                               (ax[1], "cos_norm_median", "cos_norm (normalized direction)", None),
                               (ax[2], "magnitude_ratio_median", "magnitude ratio", 1.0)]:
        vals = [direction[k][key] for k in order]
        axi.bar(xs, vals, color=["#9467bd", "#7f7f7f", "#2ca02c"])
        axi.set_xticks(xs); axi.set_xticklabels([k.replace("_", "→") for k in order], fontsize=8)
        axi.set_title(lbl)
        if ref is not None:
            axi.axhline(ref, color="k", ls="--", lw=0.8)
    fig.suptitle("Step 2: magnitude / direction diagnosis by waviness direction", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out / "W2_diagnosis_by_direction.png", dpi=180); plt.close(fig)

    _plot_case_progress_difficulty(case_rows, progress_rows, out / "W3_case_progress_lengthscale_bottleneck.png")

    sw, ws = direction["smooth_to_wavy"], direction["wavy_to_smooth"]
    print("\n=== WAVINESS VERDICT ===")
    print(f"  smooth->wavy : n={sw['n']} | xy_mse median={sw['xy_mse_median']:.3e} "
          f"| AE floor={sw['ae_floor_median']:.3e} | model residual={sw['model_residual_median']:.3e} "
          f"| cos_raw={sw['cos_raw_median']:.3f} cos_norm={sw['cos_norm_median']:.3f} mag={sw['magnitude_ratio_median']:.3f}")
    print(f"  wavy->smooth : n={ws['n']} | xy_mse median={ws['xy_mse_median']:.3e} "
          f"| AE floor={ws['ae_floor_median']:.3e} | model residual={ws['model_residual_median']:.3e} "
          f"| cos_raw={ws['cos_raw_median']:.3f} cos_norm={ws['cos_norm_median']:.3f} mag={ws['magnitude_ratio_median']:.3f}")
    ratio = sw["xy_mse_median"] / ws["xy_mse_median"] if ws["xy_mse_median"] else float("nan")
    rres = (sw["model_residual_median"] / ws["model_residual_median"]
            if ws["model_residual_median"] else float("nan"))
    print(f"  -> smooth->wavy is {ratio:.2f}x the wavy->smooth xy_mse "
          f"({rres:.2f}x on the model-only residual).")
    print(f"[wavi] saved -> {out}")

if __name__ == "__main__":
    main()
