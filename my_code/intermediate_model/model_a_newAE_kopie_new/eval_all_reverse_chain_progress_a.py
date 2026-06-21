"""Post-hoc Model-A reverse-chain evaluation on the full test split.

This is the Model-A analogue of
``test_inference_delta_mse_progress/test_inference_delta_mse_progress.py``:
for each saved DDM checkpoint it records the clean target-latent estimate during
reverse diffusion, plots test-set MSE over inference progress, and reports the
three test cases with the largest final predicted tip error.

Example on the cluster:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie_new
    python -u eval_all_reverse_chain_progress_a.py \
      --root /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie_new \
      --out /cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie_new/outputs/reverse_chain_test_eval \
      --device auto \
      --batch-size 32
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path

tmp_cache = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(tmp_cache / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(tmp_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import model
import pipeline
from ddm.samplers import get_index_from_list


def sanitize_label(path: Path, root: Path) -> str:
    try:
        label = str(path.relative_to(root))
    except ValueError:
        label = path.name
    label = label.replace(os.sep, "__")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "checkpoint"


def find_checkpoint_dirs(root: Path, pattern: str) -> list[Path]:
    candidates = sorted(p for p in root.glob(pattern) if p.is_dir())
    if not candidates and (root / "ddm_unet_state_dict.pt").exists():
        candidates = [root]
    valid = []
    for ckpt_dir in candidates:
        if (ckpt_dir / "ddm_unet_state_dict.pt").exists() and (ckpt_dir / "ddm_stats.pt").exists():
            valid.append(ckpt_dir)
    seen = set()
    unique = []
    for ckpt_dir in valid:
        resolved = ckpt_dir.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(ckpt_dir)
    return unique


def has_split_pickles(path: Path) -> bool:
    return (path / "train_test_val.pkl").exists() and (path / "train_test_val_airfoils.pkl").exists()


def resolve_data_dir(requested: Path) -> Path:
    candidates = [
        requested,
        Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"),
        Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"),
        THIS_DIR.parents[3] / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
        THIS_DIR.parents[3] / "data" / "biased_data",
    ]
    for candidate in candidates:
        if has_split_pickles(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not find biased_data split pickles. Pass --data-dir explicitly. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_progress(denoise_t: np.ndarray, progress: np.ndarray, vals: np.ndarray, metric: str) -> list[dict]:
    rows = []
    for i in range(vals.shape[0]):
        step_vals = vals[i]
        rows.append(
            {
                "metric": metric,
                "inference_index": int(i),
                "denoise_t": int(denoise_t[i]),
                "inference_progress": float(progress[i]),
                "mean": float(np.mean(step_vals)),
                "std": float(np.std(step_vals)),
                "p10": float(np.percentile(step_vals, 10)),
                "p50": float(np.percentile(step_vals, 50)),
                "p90": float(np.percentile(step_vals, 90)),
                "n": int(step_vals.size),
            }
        )
    return rows


def plot_progress(rows: list[dict], metric: str, out: Path, title: str, log_y: bool) -> None:
    sub = [r for r in rows if r["metric"] == metric]
    x = np.asarray([r["inference_progress"] for r in sub], dtype=np.float64)
    mean = np.asarray([r["mean"] for r in sub], dtype=np.float64)
    std = np.asarray([r["std"] for r in sub], dtype=np.float64)
    p10 = np.asarray([r["p10"] for r in sub], dtype=np.float64)
    p50 = np.asarray([r["p50"] for r in sub], dtype=np.float64)
    p90 = np.asarray([r["p90"] for r in sub], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color="#9467bd", alpha=0.22, label="mean +/- std")
    ax.fill_between(x, p10, p90, color="#9467bd", alpha=0.10, label="p10-p90")
    ax.plot(x, mean, color="#6f3fb3", linewidth=2.0, label="mean")
    ax.plot(x, p50, color="#2f2f2f", linewidth=1.0, alpha=0.75, label="median")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label="true target (MSE=0)")
    ax.set_xlabel("DDPM inference progress (0 = pure noise, 1 = final latent)")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if log_y:
        ax.set_yscale("log")
    ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _x0_from_model_output(sampler, x_t: torch.Tensor, out: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    if getattr(sampler, "pred_mode", "epsilon") == "x0":
        return out
    alpha_bar = get_index_from_list(sampler.schedule_x.alphas_cumprod, t, x_t.shape)
    sqrt_alpha = torch.sqrt(alpha_bar).clamp(min=1e-8)
    sqrt_one_minus = torch.sqrt(1.0 - alpha_bar).clamp(min=1e-8)
    return (x_t - sqrt_one_minus * out) / sqrt_alpha


def _reverse_step_fixed_alpha(sampler, x_t: torch.Tensor, out: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    if getattr(sampler, "pred_mode", "epsilon") == "x0":
        return sampler._ddim_step_x0(x_t, out, t, sampler.schedule_x)
    betas_t = get_index_from_list(sampler.schedule_x.betas, t, x_t.shape)
    sqrt_one_minus = get_index_from_list(sampler.schedule_x.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
    sqrt_recip = get_index_from_list(sampler.schedule_x.sqrt_recip_alphas, t, x_t.shape)
    post_var = get_index_from_list(sampler.schedule_x.posterior_variance, t, x_t.shape)
    mean = sqrt_recip * (x_t - betas_t * out / sqrt_one_minus.clamp(min=1e-8))
    t_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))).to(x_t.device)
    return mean + torch.sqrt(post_var) * (sampler.noise_std_x * torch.randn_like(x_t)) * t_mask


def _decode_raw_latents(bae, raw_latent: torch.Tensor) -> np.ndarray:
    xy, _, _ = bae.decode_z(raw_latent, z_ae_mode=False, denormalize_output=True, normalized_data=False)
    return xy.detach().cpu().numpy().astype(np.float32)


def _tip_error(pred_xy: np.ndarray, true_xy: np.ndarray) -> float:
    pred_r = model.renorm_airfoil(pred_xy)
    true_r = model.renorm_airfoil(true_xy)
    if pred_r is None or true_r is None:
        return float("nan")
    pred_r = np.asarray(pred_r, dtype=np.float32)
    true_r = np.asarray(true_r, dtype=np.float32)
    if pred_r.shape != true_r.shape or not np.all(np.isfinite(pred_r)) or not np.all(np.isfinite(true_r)):
        return float("nan")
    return model.contour_extreme_x_error_l2(pred_r, true_r, "tip")


def _set_tip_zoom(ax, pred_r: np.ndarray | None, true_r: np.ndarray | None, tip_xmax: float = 0.18) -> None:
    ys = []
    for pts in (true_r, pred_r):
        if pts is None:
            continue
        mask = pts[0] <= float(tip_xmax)
        if np.any(mask):
            ys.append(pts[1, mask])
    if ys:
        y = np.concatenate(ys)
        lo = float(np.min(y))
        hi = float(np.max(y))
        pad = max(0.012, 0.18 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-0.005, float(tip_xmax))


def plot_worst_cases(rows: list[dict], pred_xy: np.ndarray, true_xy: np.ndarray, out: Path, tip_zoom: bool = False) -> None:
    if not rows:
        return
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(6.8, 3.0 * n), squeeze=False)
    for ax, row in zip(axes[:, 0], rows):
        i = int(row["sample_index"])
        pred_r = model.renorm_airfoil(pred_xy[i])
        true_r = model.renorm_airfoil(true_xy[i])
        if true_r is not None:
            ax.plot(true_r[0], true_r[1], color="black", linewidth=1.8, label="true final")
        if pred_r is not None:
            ax.plot(pred_r[0], pred_r[1], color="#9467bd", linewidth=1.8, label="pred final")
        if tip_zoom:
            _set_tip_zoom(ax, pred_r, true_r)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2)
        suffix = " | tip zoom" if tip_zoom else ""
        ax.set_title(f"case {row['case_num']} | tip_error_l2={row['tip_error_l2']:.6g}{suffix}")
        ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_dir: Path,
    label: str,
    out_dir: Path,
    bae,
    prepared: dict,
    device: torch.device,
    batch_size: int,
    max_cases: int,
    seed: int,
    log_y: bool,
    top_k: int,
) -> dict:
    state_path = ckpt_dir / "ddm_unet_state_dict.pt"
    stats_path = ckpt_dir / "ddm_stats.pt"
    ddm_stats = torch.load(stats_path, map_location=device, weights_only=False)
    unet = model.build_unet().to(device)
    unet.load_state_dict(torch.load(state_path, map_location=device, weights_only=False))
    unet.eval()
    sampler = model.build_sampler()
    if isinstance(ddm_stats, dict) and ddm_stats.get("pred_mode"):
        sampler.pred_mode = str(ddm_stats["pred_mode"])
    latent_mean_std = model.latent_mean_std_from_ddm_stats(ddm_stats)

    init_np = np.asarray(prepared["init_airfoils_test_np"], dtype=np.float32)
    target_np = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)
    c_np = np.asarray(prepared["c_test_np"], dtype=np.float32)
    alpha_np = np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1, 1)
    case_nums = np.asarray(prepared["case_nums_test_np"], dtype=np.int64)
    n = len(target_np) if max_cases <= 0 else min(int(max_cases), len(target_np))
    init_np, target_np, c_np, alpha_np, case_nums = init_np[:n], target_np[:n], c_np[:n], alpha_np[:n], case_nums[:n]

    c_scaled_np = model.normalize_with_stats(c_np, model.PARAMS_MEAN_STD)
    alpha_scaled_np = model.normalize_with_stats(alpha_np, model.AOAS_MEAN_STD)

    denoise_t = np.arange(sampler.T - 1, -1, -1, dtype=np.int64)
    progress = np.linspace(0.0, 1.0, sampler.T, dtype=np.float32)
    model_mse_parts = []
    raw_mse_parts = []
    final_pred_xy_parts = []
    final_raw_latent_parts = []
    target_raw_latent_parts = []

    try:
        bae.change_auto_batch(True)
    except Exception:
        pass

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        torch.manual_seed(int(seed) + start)
        init_t = torch.from_numpy(init_np[start:end]).to(device)
        target_t = torch.from_numpy(target_np[start:end]).to(device)
        c_t = torch.from_numpy(c_scaled_np[start:end]).to(device)
        alpha_t = torch.from_numpy(alpha_scaled_np[start:end]).to(device)

        init_latent_raw = bae.encode(init_t, return_z=True, normalize_output=False, scale_input=True)
        target_latent_raw = bae.encode(target_t, return_z=True, normalize_output=False, scale_input=True)
        if latent_mean_std is not None:
            init_latent_model = torch.from_numpy(
                model.normalize_latents_np(init_latent_raw.detach().cpu().numpy(), latent_mean_std)
            ).to(device)
            target_latent_model = torch.from_numpy(
                model.normalize_latents_np(target_latent_raw.detach().cpu().numpy(), latent_mean_std)
            ).to(device)
        else:
            init_latent_model = init_latent_raw
            target_latent_model = target_latent_raw

        x_t = torch.randn_like(target_latent_model)
        step_model_mse = np.empty((sampler.T, end - start), dtype=np.float32)
        step_raw_mse = np.empty((sampler.T, end - start), dtype=np.float32)
        for out_i, i in enumerate(range(sampler.T - 1, -1, -1)):
            t = torch.full((end - start,), i, device=device, dtype=torch.long)
            x_out, _ = unet.infer(x_t, alpha_t, c_t, init_latent_model, t)
            x0_pred_model = _x0_from_model_output(sampler, x_t, x_out, t)
            x0_pred_raw = model.denormalize_latents_tensor(x0_pred_model, latent_mean_std)
            step_model_mse[out_i] = (
                (x0_pred_model - target_latent_model) ** 2
            ).flatten(1).mean(dim=1).detach().cpu().numpy()
            step_raw_mse[out_i] = (
                (x0_pred_raw - target_latent_raw) ** 2
            ).flatten(1).mean(dim=1).detach().cpu().numpy()
            x_t = _reverse_step_fixed_alpha(sampler, x_t, x_out, t)
            if x_t.ndim == 3 and x_t.shape[-1] >= 2 and init_latent_model.shape == x_t.shape:
                x_t[..., 0] = init_latent_model[..., 0]
                x_t[..., -1] = init_latent_model[..., -1]

        final_raw = model.denormalize_latents_tensor(x_t, latent_mean_std)
        final_xy = _decode_raw_latents(bae, final_raw)
        model_mse_parts.append(step_model_mse)
        raw_mse_parts.append(step_raw_mse)
        final_pred_xy_parts.append(final_xy)
        final_raw_latent_parts.append(final_raw.detach().cpu().numpy().astype(np.float32))
        target_raw_latent_parts.append(target_latent_raw.detach().cpu().numpy().astype(np.float32))
        print(f"[{label}] batch {end:>5}/{n}")

    model_mse = np.concatenate(model_mse_parts, axis=1)
    raw_mse = np.concatenate(raw_mse_parts, axis=1)
    pred_xy = np.concatenate(final_pred_xy_parts, axis=0)
    final_raw_latent = np.concatenate(final_raw_latent_parts, axis=0)
    target_raw_latent = np.concatenate(target_raw_latent_parts, axis=0)

    rows = summarize_progress(denoise_t, progress, model_mse, "model_latent_mse")
    rows.extend(summarize_progress(denoise_t, progress, raw_mse, "raw_latent_mse"))
    write_csv(rows, out_dir / "test_reverse_chain_latent_mse_progress.csv")
    plot_progress(
        rows,
        "raw_latent_mse",
        out_dir / "test_reverse_chain_raw_latent_mse_progress.png",
        f"{label}: test reverse-chain raw latent MSE",
        log_y,
    )
    plot_progress(
        rows,
        "model_latent_mse",
        out_dir / "test_reverse_chain_model_latent_mse_progress.png",
        f"{label}: test reverse-chain standardized latent MSE",
        log_y,
    )
    # Filename alias for side-by-side browsing with the gradient_diffusion_model_step5 output.
    plot_progress(
        rows,
        "raw_latent_mse",
        out_dir / "test_reverse_chain_raw_delta_mse_progress.png",
        f"{label}: test reverse-chain raw latent MSE (Model-A target, not delta)",
        log_y,
    )

    per_case_rows = []
    for i in range(n):
        xy_diff = pred_xy[i] - target_np[i]
        per_case_rows.append(
            {
                "checkpoint_label": label,
                "sample_index": int(i),
                "case_num": int(case_nums[i]),
                "tip_error_l2": float(_tip_error(pred_xy[i], target_np[i])),
                "xy_mse": float(np.mean(xy_diff ** 2)),
                "raw_latent_mse_final_state": float(np.mean((final_raw_latent[i] - target_raw_latent[i]) ** 2)),
                "raw_latent_mse_final_x0_pred": float(raw_mse[-1, i]),
                "model_latent_mse_final_x0_pred": float(model_mse[-1, i]),
            }
        )
    write_csv(per_case_rows, out_dir / "test_reverse_chain_per_case.csv")
    worst_rows = sorted(
        [r for r in per_case_rows if np.isfinite(r["tip_error_l2"])],
        key=lambda r: r["tip_error_l2"],
        reverse=True,
    )[: int(top_k)]
    write_csv(worst_rows, out_dir / f"worst_tip_error_top{int(top_k)}.csv")
    plot_worst_cases(worst_rows, pred_xy, target_np, out_dir / f"worst_tip_error_top{int(top_k)}.png")
    plot_worst_cases(worst_rows, pred_xy, target_np, out_dir / f"worst_tip_error_top{int(top_k)}_tip_zoom.png", tip_zoom=True)

    summary = {
        "checkpoint_label": label,
        "checkpoint_dir": str(ckpt_dir),
        "n_test_cases": int(n),
        "timesteps": int(sampler.T),
        "pred_mode": getattr(sampler, "pred_mode", None),
        "raw_latent_mse_start_mean": rows[sampler.T]["mean"],
        "raw_latent_mse_final_mean": rows[-1]["mean"],
        "model_latent_mse_start_mean": rows[0]["mean"],
        "model_latent_mse_final_mean": rows[sampler.T - 1]["mean"],
        "tip_error_l2_mean": float(np.nanmean([r["tip_error_l2"] for r in per_case_rows])),
        "tip_error_l2_p90": float(np.nanpercentile([r["tip_error_l2"] for r in per_case_rows], 90)),
        "tip_error_l2_max": float(worst_rows[0]["tip_error_l2"]) if worst_rows else float("nan"),
        "worst_tip_cases": worst_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=THIS_DIR, help="Model-A folder or parent containing saved checkpoint dirs")
    parser.add_argument("--checkpoint-glob", default="**/checkpoint_ddm", help="Glob below --root for checkpoint directories")
    parser.add_argument("--data-dir", type=Path, default=pipeline.data_dir_a)
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "reverse_chain_test_eval")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-cases", type=int, default=0, help="0 = all test cases")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    args.out.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_data_dir(args.data_dir)
    print(f"[data-dir] {data_dir}")
    model.DATA_DIR = str(data_dir)
    model.LOADING_AE = True
    pipeline.data_dir_a = data_dir

    checkpoint_dirs = find_checkpoint_dirs(args.root, args.checkpoint_glob)
    if not checkpoint_dirs:
        raise SystemExit(
            f"No valid checkpoint dirs found under {args.root} with glob {args.checkpoint_glob!r}. "
            "Need ddm_unet_state_dict.pt and ddm_stats.pt."
        )
    print(f"[checkpoints] found {len(checkpoint_dirs)}")
    for p in checkpoint_dirs:
        print(f"  - {p}")

    prepared = pipeline.prepare_data_a()
    bae = model.build_ae()
    bae, _ae_stats, ae_loaded = model.train_or_load_ae(
        bae,
        prepared["all_airfoils_train_np"],
        prepared["all_airfoils_test_np"],
        device=str(device),
    )
    bae.eval()
    print(f"[ae] loaded_from_checkpoint={ae_loaded} device={device}")

    all_summaries = []
    for ckpt_dir in checkpoint_dirs:
        label = sanitize_label(ckpt_dir, args.root)
        run_out = args.out / label
        run_out.mkdir(parents=True, exist_ok=True)
        print(f"\n[eval] {label}")
        summary = evaluate_checkpoint(
            ckpt_dir=ckpt_dir,
            label=label,
            out_dir=run_out,
            bae=bae,
            prepared=prepared,
            device=device,
            batch_size=args.batch_size,
            max_cases=args.max_cases,
            seed=args.seed,
            log_y=args.log_y,
            top_k=args.top_k,
        )
        all_summaries.append(summary)

    summary_rows = [
        {
            "checkpoint_label": s["checkpoint_label"],
            "checkpoint_dir": s["checkpoint_dir"],
            "n_test_cases": s["n_test_cases"],
            "timesteps": s["timesteps"],
            "pred_mode": s["pred_mode"],
            "raw_latent_mse_start_mean": s["raw_latent_mse_start_mean"],
            "raw_latent_mse_final_mean": s["raw_latent_mse_final_mean"],
            "model_latent_mse_start_mean": s["model_latent_mse_start_mean"],
            "model_latent_mse_final_mean": s["model_latent_mse_final_mean"],
            "tip_error_l2_mean": s["tip_error_l2_mean"],
            "tip_error_l2_p90": s["tip_error_l2_p90"],
            "tip_error_l2_max": s["tip_error_l2_max"],
        }
        for s in all_summaries
    ]
    write_csv(summary_rows, args.out / "all_checkpoints_summary.csv")
    (args.out / "all_checkpoints_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\n[done] wrote {args.out}")


if __name__ == "__main__":
    main()
