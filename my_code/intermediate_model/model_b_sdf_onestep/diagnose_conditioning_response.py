"""Conditioning-response ablation for a trained Model_A_SDF checkpoint.

Tests whether the U-Net actually uses the conditioning vector `c` or whether it
collapses onto a function of `init_sdf` alone. For each of `n_samples` test inputs,
the sampler is run three times with the same RNG seed but different `c`:

1. `c_true`   : the real (z-scored) conditioning vector for this sample.
2. `c_zero`   : zeros, i.e. the train-set mean in z-score space.
3. `c_shuf`   : the previous sample's `c_true`, rotated by one in the batch.

Reports per-sample RMS of the generated delta and the pixel-wise correlation
between each ablation and the true-`c` run. Identical seeds across runs mean the
only thing that changes between runs is `c`, so any difference in the output is
fully attributable to conditioning.

Two entry points:

- `run_conditioning_response_diagnostic(unet, sampler, test_loader, device, output_dir)`
  is called automatically at the end of `model.main()` after training.
- The CLI form (`python3 diagnose_conditioning_response.py --output-dir <run>`) loads a
  trained checkpoint from disk and reproduces the same diagnostic without retraining.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def _rms_per_sample(x: torch.Tensor) -> np.ndarray:
    flat = x.reshape(x.shape[0], -1).float()
    return torch.sqrt((flat ** 2).mean(dim=1)).detach().cpu().numpy()


def _pixel_corr_per_sample(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    xf = x.reshape(x.shape[0], -1).float()
    yf = y.reshape(y.shape[0], -1).float()
    xn = xf - xf.mean(dim=1, keepdim=True)
    yn = yf - yf.mean(dim=1, keepdim=True)
    num = (xn * yn).sum(dim=1)
    den = torch.sqrt((xn ** 2).sum(dim=1) * (yn ** 2).sum(dim=1)).clamp_min(1e-12)
    return (num / den).detach().cpu().numpy()


def _mse_per_sample(x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    return ((x - y) ** 2).reshape(x.shape[0], -1).float().mean(dim=1).detach().cpu().numpy()


def _seeded_sample(unet, sampler, x0_cond: torch.Tensor, c: torch.Tensor, device: str, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    with torch.no_grad():
        gen_delta_norm, _ = sampler.sample(model=unet, x0_cond=x0_cond, c=c)
    return gen_delta_norm


def _classify_verdict(corr_shuf: float, corr_zero: float, rms_ratio_shuf: float, rms_ratio_zero: float) -> str:
    if corr_shuf > 0.95 and corr_zero > 0.95 and 0.95 < rms_ratio_shuf < 1.05 and 0.95 < rms_ratio_zero < 1.05:
        return (
            "STRONG SIGN: model ignores c. Outputs are nearly identical under permuted and zeroed conditioning. "
            "Bottleneck is the conditioning pathway — strengthen it (FiLM modulation in each ResBlock, or replace "
            "the Linear(c, cond_dim) bias with a deeper cond_mlp that influences every block more aggressively)."
        )
    if corr_shuf > 0.85 or corr_zero > 0.85:
        return (
            "WEAK CONDITIONING: c has only marginal effect (correlation > 0.85). The information reaches the network "
            "but is not used decisively. Try strengthening the conditioning, then re-test."
        )
    if corr_shuf < 0.3 and corr_zero < 0.3:
        return (
            "CONDITIONING IS LIVE: outputs depend strongly on c. Magnitude underprediction is NOT a conditioning issue; "
            "next levers are prediction target (eps -> x_0 or v) or schedule (zero-terminal-SNR)."
        )
    return (
        "MODERATE: c has measurable but limited effect. Both prediction-target and conditioning levers are worth trying. "
        "Switching from epsilon to x_0 prediction is the cheaper experiment."
    )


def run_conditioning_response_diagnostic(
    unet,
    sampler,
    test_loader: DataLoader,
    device: str,
    output_dir: Path,
    n_samples: int = 8,
    seed: int = 42,
) -> dict:
    output_dir = Path(output_dir)
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    unet.eval()

    # Collect test samples — for Model B onestep every pair from the same case shares the
    # SAME initial-condition vector, so reading the first N rows of test_loader would give
    # a degenerate diagnostic where `c_shuf == c_true` bit-identically (all c's equal).
    # Instead, walk the loader, keep one sample per *distinct c row*, until we have
    # n_samples diverse conditioning vectors.
    collected_c_dedup: list[torch.Tensor] = []
    collected_init_dedup: list[torch.Tensor] = []
    collected_target_dedup: list[torch.Tensor] = []
    seen_c_keys: set[tuple] = set()
    for _, _, c_batch, init_sdf_batch, target_sdf_batch in test_loader:
        for i in range(c_batch.shape[0]):
            c_row = c_batch[i].detach().cpu().numpy()
            key = tuple(np.round(c_row.astype(np.float64), 6).tolist())
            if key in seen_c_keys:
                continue
            seen_c_keys.add(key)
            collected_c_dedup.append(c_batch[i : i + 1])
            collected_init_dedup.append(init_sdf_batch[i : i + 1])
            collected_target_dedup.append(target_sdf_batch[i : i + 1])
            if len(collected_c_dedup) >= n_samples:
                break
        if len(collected_c_dedup) >= n_samples:
            break

    if not collected_c_dedup:
        raise RuntimeError("test_loader produced no batches; cannot run conditioning response diagnostic.")

    n_used = len(collected_c_dedup)
    if n_used < 2:
        print(
            f"  WARNING: only {n_used} distinct c row(s) found in the test loader — "
            f"`c_shuf == c_true` will be degenerate. Verdict will be unreliable."
        )

    c_all = torch.cat(collected_c_dedup, dim=0).to(device).float()
    init_all = torch.cat(collected_init_dedup, dim=0).to(device).float()
    target_all = torch.cat(collected_target_dedup, dim=0).to(device).float()

    # Print the c diversity so the user can see whether the diagnostic is meaningful.
    c_np_dbg = c_all.detach().cpu().numpy()
    print(
        f"  conditioning-response c diversity: n_used={n_used}, "
        f"per-channel std across batch = {[float(s) for s in np.std(c_np_dbg, axis=0)]}"
    )

    c_true = c_all
    c_zero = torch.zeros_like(c_all)
    c_shuf = torch.roll(c_all, shifts=1, dims=0)
    # Avoid the degenerate case n_used == 1.
    if n_used == 1:
        c_shuf = c_zero.clone()
    # Final guard: if rolling happened to produce identical rows (e.g. n_used==2 and the
    # two rows are equal) emit a clear warning.
    if torch.allclose(c_shuf, c_true):
        print("  WARNING: c_shuf is bit-identical to c_true after roll — diagnostic is degenerate.")

    out_true = _seeded_sample(unet, sampler, init_all, c_true, device, seed)
    out_zero = _seeded_sample(unet, sampler, init_all, c_zero, device, seed)
    out_shuf = _seeded_sample(unet, sampler, init_all, c_shuf, device, seed)

    rms_true = _rms_per_sample(out_true)
    rms_zero = _rms_per_sample(out_zero)
    rms_shuf = _rms_per_sample(out_shuf)
    corr_zero = _pixel_corr_per_sample(out_true, out_zero)
    corr_shuf = _pixel_corr_per_sample(out_true, out_shuf)
    mse_zero = _mse_per_sample(out_true, out_zero)
    mse_shuf = _mse_per_sample(out_true, out_shuf)

    rms_ratio_zero = rms_zero / np.maximum(rms_true, 1e-12)
    rms_ratio_shuf = rms_shuf / np.maximum(rms_true, 1e-12)

    per_sample = []
    for i in range(n_used):
        per_sample.append({
            "sample_index": int(i),
            "rms_true": float(rms_true[i]),
            "rms_zero": float(rms_zero[i]),
            "rms_shuffled": float(rms_shuf[i]),
            "rms_ratio_zero_over_true": float(rms_ratio_zero[i]),
            "rms_ratio_shuf_over_true": float(rms_ratio_shuf[i]),
            "pixel_corr_zero_vs_true": float(corr_zero[i]),
            "pixel_corr_shuf_vs_true": float(corr_shuf[i]),
            "mse_zero_vs_true": float(mse_zero[i]),
            "mse_shuf_vs_true": float(mse_shuf[i]),
        })

    aggregate = {
        "n_samples": int(n_used),
        "seed": int(seed),
        "mean_rms_true": float(np.mean(rms_true)),
        "mean_rms_zero": float(np.mean(rms_zero)),
        "mean_rms_shuffled": float(np.mean(rms_shuf)),
        "mean_pixel_corr_zero_vs_true": float(np.mean(corr_zero)),
        "mean_pixel_corr_shuf_vs_true": float(np.mean(corr_shuf)),
        "mean_rms_ratio_zero_over_true": float(np.mean(rms_ratio_zero)),
        "mean_rms_ratio_shuf_over_true": float(np.mean(rms_ratio_shuf)),
    }

    verdict = _classify_verdict(
        corr_shuf=aggregate["mean_pixel_corr_shuf_vs_true"],
        corr_zero=aggregate["mean_pixel_corr_zero_vs_true"],
        rms_ratio_shuf=aggregate["mean_rms_ratio_shuf_over_true"],
        rms_ratio_zero=aggregate["mean_rms_ratio_zero_over_true"],
    )

    report = {
        "n_samples_requested": int(n_samples),
        "n_samples_used": int(n_used),
        "seed": int(seed),
        "device": str(device),
        "per_sample": per_sample,
        "aggregate": aggregate,
        "verdict": verdict,
        "interpretation_guide": {
            "pixel_corr_close_to_1": "model ignores c — outputs identical regardless of conditioning",
            "pixel_corr_close_to_0": "conditioning fully changes the prediction",
            "rms_ratio_close_to_1": "magnitude is independent of c (model emits a fixed-scale correction)",
            "rms_ratio_far_from_1": "magnitude depends on c",
        },
    }

    out_path = metrics_dir / "conditioning_response_diagnostic.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Conditioning response diagnostic ===")
    print(f"  n_samples_used = {n_used}, seed = {seed}")
    print(
        f"  mean pixel corr (shuffled c vs true c) = {aggregate['mean_pixel_corr_shuf_vs_true']:.4f}"
    )
    print(
        f"  mean pixel corr (zero c     vs true c) = {aggregate['mean_pixel_corr_zero_vs_true']:.4f}"
    )
    print(
        f"  mean RMS ratio (shuffled / true)        = {aggregate['mean_rms_ratio_shuf_over_true']:.4f}"
    )
    print(
        f"  mean RMS ratio (zero     / true)        = {aggregate['mean_rms_ratio_zero_over_true']:.4f}"
    )
    print(f"  verdict: {verdict}")
    print(f"  wrote {out_path}")

    return report


# --------------------------------------------------------------------------------------
# CLI: run on an existing checkpoint without retraining
# --------------------------------------------------------------------------------------

def _cli_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Run output dir, e.g. outputs/Model_A_SDF/frac100. "
        "Used to locate metrics/, run_metadata.json, ddm_run_config.json, and the checkpoint.",
    )
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if __package__:
        from . import pipeline, model as model_module
        from .components import sampler2D_a, unet2D_a
    else:
        import sys

        _THIS_DIR = Path(__file__).resolve().parent
        if str(_THIS_DIR) not in sys.path:
            sys.path.insert(0, str(_THIS_DIR))
        import pipeline
        import model as model_module
        from components import sampler2D_a, unet2D_a

    repo_root = Path(__file__).resolve().parents[3]
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else repo_root / "outputs" / "Model_A_SDF" / "frac100"
    )
    if not output_dir.exists():
        raise SystemExit(f"output_dir does not exist: {output_dir}")

    ddm_cfg_path = output_dir / "ddm_run_config.json"
    delta_stats_path = output_dir / "metrics" / "delta_norm_stats_direct_sdf.json"
    if not ddm_cfg_path.exists() or not delta_stats_path.exists():
        raise SystemExit(
            f"missing config: need {ddm_cfg_path} and {delta_stats_path}. Train first via run_pipeline.py."
        )

    with open(ddm_cfg_path, "r", encoding="utf-8") as f:
        ddm_cfg = json.load(f)
    with open(delta_stats_path, "r", encoding="utf-8") as f:
        delta_stats = json.load(f)

    run_tag = ddm_cfg["run_tag"]
    checkpoint_dir = repo_root / "my_code" / "checkpoints" / "Model_A_SDF"
    checkpoint_path = checkpoint_dir / f"model_a_unet_{run_tag}.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}, checkpoint = {checkpoint_path}")

    prepared = pipeline.prepare_data_a()
    test_dataset = model_module.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_test_np"],
        prepared["target_airfoils_test_np"],
        prepared["c_test_np"],
        prepared["cache_init_test"],
        prepared["cache_target_test"],
    )
    test_loader = DataLoader(test_dataset, batch_size=args.n_samples, shuffle=False)

    base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
        latent_channels=model_module.SDF_CHANNELS,
        c_dim=4,
        hid_dim=64,
        time_dim=64,
        cond_dim=32,
    ).to(device)
    unet = model_module.ConditioningModeWrapper(base_unet, ddm_cfg["conditioning_mode"]).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    unet.load_state_dict(state_dict)

    sampler = sampler2D_a.SpatialSampler_AoA_a_new(
        T=int(ddm_cfg["T"]),
        start_x=float(model_module.A_NEW_START_X),
        end_x=float(ddm_cfg["end_x"]),
        start_alpha=float(model_module.A_NEW_START_ALPHA),
        end_alpha=float(model_module.A_NEW_END_ALPHA),
        noise_std_x=float(ddm_cfg.get("noise_std_x", model_module.A_NEW_NOISE_STD_X)),
        noise_std_alpha=float(ddm_cfg.get("noise_std_alpha", model_module.A_NEW_NOISE_STD_ALPHA)),
        device=device,
    )
    # The sampler does not own DELTA_CLAMP; reuse it only via the report units.
    model_module.DELTA_CLAMP = float(delta_stats["clip_abs"])

    run_conditioning_response_diagnostic(
        unet=unet,
        sampler=sampler,
        test_loader=test_loader,
        device=device,
        output_dir=output_dir,
        n_samples=args.n_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    _cli_main()
