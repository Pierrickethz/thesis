from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOCAL = Path(__file__).resolve().parent
OUT = LOCAL / "outputs" / "diag_pipeline"

@dataclass(frozen=True)
class Diagnostic:
    key: str
    module: str
    output_dir: str
    purpose: str
    expected_json: tuple[str, ...] = ()

DIAGNOSTICS: tuple[Diagnostic, ...] = (
    Diagnostic(
        key="rollout",
        module="gradient_diffusion_model.rollout",
        output_dir="diag_pipeline/rollout",
        purpose="Autoregressive rollout final XY-MSE over all test cases.",
        expected_json=("rollout_eval_clip0.075.json", "rollout_eval_clip0.0.json"),
    ),
    Diagnostic(
        key="oracle_magnitude",
        module="gradient_diffusion_model.diag_oracle_magnitude",
        output_dir="diag_pipeline/oracle_magnitude",
        purpose="Oracle split: model direction with true magnitude vs true direction with model magnitude.",
        expected_json=("oracle_magnitude_diagnosis.json",),
    ),
    Diagnostic(
        key="first25",
        module="gradient_diffusion_model.diag_first25",
        output_dir="diag_pipeline/first25",
        purpose="First-25-percent local quality plus early rollout scale/teacher-force variants.",
        expected_json=("first25_diagnosis.json",),
    ),
    Diagnostic(
        key="sampler",
        module="gradient_diffusion_model.sampler_sweep",
        output_dir="diag_pipeline/sampler",
        purpose="DDPM/DDIM/sample-averaging and beta_end SNR sweep.",
        expected_json=("sampler_sweep.json",),
    ),
    Diagnostic(
        key="waviness",
        module="gradient_diffusion_model.diag_waviness",
        output_dir="diag_pipeline/waviness",
        purpose="Smooth-to-wavy vs wavy-to-smooth bottleneck split.",
        expected_json=("waviness_diagnosis.json",),
    ),
    Diagnostic(
        key="single_step",
        module="gradient_diffusion_model.diag_analyse",
        output_dir="diag_pipeline/single_step",
        purpose="Noise, magnitude, direction, conditioning, diversity, and data-level ambiguity.",
        expected_json=("diag_analyse.json",),
    ),
    Diagnostic(
        key="aoa",
        module="gradient_diffusion_model.diag_aoa_information",
        output_dir="diag_pipeline/aoa",
        purpose="AoA information probes plus trained separate AoA-head check.",
        expected_json=("aoa_information_diagnosis.json",),
    ),
)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and summarize gradient_diffusion_model diagnostics.")
    parser.add_argument("--checkpoint", default=None, help="best.pt path. Default: outputs/gradient_ddpm_cp96_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n50/best.pt")
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_samples", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=0)
    parser.add_argument("--only", nargs="+", choices=[d.key for d in DIAGNOSTICS])
    parser.add_argument("--skip", nargs="+", default=[], choices=[d.key for d in DIAGNOSTICS])
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args()

def default_checkpoint() -> Path:
    return LOCAL / "outputs" / "gradient_ddpm_cp96_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n50" / "best.pt"

def selected(args: argparse.Namespace) -> list[Diagnostic]:
    allowed = set(args.only) if args.only else {d.key for d in DIAGNOSTICS}
    skipped = set(args.skip or [])
    return [d for d in DIAGNOSTICS if d.key in allowed and d.key not in skipped]

def load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}

def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}

def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

def dig(obj: Any, *keys: str) -> Any:
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur

def as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None

def run_diag(diag: Diagnostic, checkpoint: Path, args: argparse.Namespace) -> dict[str, Any]:
    run_dir = checkpoint.parent
    out_dir = run_dir / diag.output_dir
    base_cmd = [
        sys.executable,
        "-m",
        diag.module,
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(out_dir),
        "--device",
        args.device,
    ]
    if args.data_dir:
        base_cmd.extend(["--data_dir", args.data_dir])
    if diag.key in {"single_step", "sampler", "first25"}:
        base_cmd.extend(["--max_samples", str(args.max_samples)])
    commands = [base_cmd]
    if diag.key == "rollout":
        commands = [
            base_cmd + ["--rollout_eval", "--delta_clip", "0.075"],
            base_cmd + ["--rollout_eval", "--delta_clip", "0.0"],
        ]
    log_dir = run_dir / "diag_pipeline" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{diag.key}.log"
    start = time.time()
    returncodes = []
    with log_path.open("w", encoding="utf-8") as log:
        for cmd in commands:
            log.write("$ " + " ".join(cmd) + "\n")
            proc = subprocess.run(
                cmd,
                cwd=str(LOCAL),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=(args.timeout or None),
                text=True,
            )
            returncodes.append(proc.returncode)
            if proc.returncode != 0:
                break
    return {
        "key": diag.key,
        "command": commands[0] if len(commands) == 1 else commands,
        "returncode": max(returncodes) if returncodes else -1,
        "seconds": round(time.time() - start, 2),
        "log": str(log_path),
        "output_dir": str(out_dir),
        "expected_json": {name: str(out_dir / name) for name in diag.expected_json if (out_dir / name).exists()},
    }

def summarize_existing(checkpoint: Path, diagnostics: list[dict[str, Any]]) -> dict[str, Any]:
    run_dir = checkpoint.parent
    pipe_dir = run_dir / "diag_pipeline"
    def load_pipe_json(new_subdir: str, old_subdir: str, filename: str) -> Any | None:
        return load_json(pipe_dir / new_subdir / filename) or load_json(run_dir / old_subdir / filename)
    def load_pipe_dict(new_subdir: str, old_subdir: str, filename: str) -> dict[str, Any]:
        for value in (
            load_json(pipe_dir / new_subdir / filename),
            load_json(run_dir / old_subdir / filename),
        ):
            if isinstance(value, dict):
                return value
        return {}

    metrics = as_dict(load_json(run_dir / "metrics" / "metrics_summary.json") or load_json(run_dir / "eval" / "metrics_summary.json"))
    single = load_pipe_dict("single_step", "diag", "diag_analyse.json")
    wav = load_pipe_dict("waviness", "diag_waviness", "waviness_diagnosis.json")
    sampler = load_pipe_dict("sampler", "sampler_sweep", "sampler_sweep.json")
    first25 = load_pipe_dict("first25", "diag_first25", "first25_diagnosis.json")
    oracle = load_pipe_dict("oracle_magnitude", "diag_oracle_magnitude", "oracle_magnitude_diagnosis.json")
    rollout_clip = load_pipe_dict("rollout", "plots", "rollout_eval_clip0.075.json")
    rollout_unclip = load_pipe_dict("rollout", "plots", "rollout_eval_clip0.0.json")
    aoa = load_pipe_dict("aoa", "diag_aoa_information", "aoa_information_diagnosis.json")

    gm = dig(metrics, "DDM", "generation_metrics") or {}
    ae_target = dig(metrics, "AE_floor", "target") or dig(metrics, "AE_floor") or {}
    b = dig(single, "B_magnitude_direction") or {}
    c = dig(single, "C_conditioning") or {}
    g = dig(single, "G_data_level") or {}
    wav_dir = as_dict(dig(wav, "step1_2_by_waviness_direction"))
    sw = wav_dir.get("smooth_to_wavy") or {}
    ws = wav_dir.get("wavy_to_smooth") or {}

    findings: list[dict[str, Any]] = []
    failed_diags = [
        {
            "key": d.get("key"),
            "returncode": d.get("returncode"),
            "log": d.get("log"),
            "output_dir": d.get("output_dir"),
        }
        for d in diagnostics
        if d.get("returncode") not in (0, None)
    ]
    if failed_diags:
        findings.append({
            "priority": "P0",
            "name": "One or more diagnostics failed",
            "evidence": {"failed_diagnostics": failed_diags},
            "interpretation": "The summary was generated from the diagnostics that completed; inspect the listed logs before trusting missing sections.",
        })
    xy = as_float(gm.get("xy_mse"))
    ae_floor = as_float(ae_target.get("ae_floor_xy_recon_mse"))
    if xy is not None and ae_floor is not None:
        findings.append({
            "priority": "P0",
            "name": "Single-step decoded error remains above AE floor",
            "evidence": {"xy_mse": xy, "ae_floor_xy_recon_mse": ae_floor, "ratio": xy / max(ae_floor, 1e-12)},
            "interpretation": "There is still model/sampler error beyond the AE limit, but this is local pair evaluation, not final rollout.",
        })

    sw_mag = as_float(sw.get("magnitude_ratio_median"))
    ws_mag = as_float(ws.get("magnitude_ratio_median"))
    sw_resid = as_float(sw.get("model_residual_median"))
    ws_resid = as_float(ws.get("model_residual_median"))
    sw_xy = as_float(sw.get("xy_mse_median"))
    ws_xy = as_float(ws.get("xy_mse_median"))
    waviness_outputs = wav.get("case_progress_outputs") if isinstance(wav, dict) else None
    waviness_plot_paths = {}
    if isinstance(waviness_outputs, dict):
        waviness_dir = pipe_dir / "waviness" if (pipe_dir / "waviness").exists() else run_dir / "diag_waviness"
        waviness_plot_paths = {
            key: str(waviness_dir / value)
            for key, value in waviness_outputs.items()
        }
    if sw_mag is not None:
        findings.append({
            "priority": "P0",
            "name": "Smooth-to-wavy lengthscale steps are the clearest bottleneck",
            "evidence": {
                "smooth_to_wavy_xy_mse_median": sw_xy,
                "wavy_to_smooth_xy_mse_median": ws_xy,
                "smooth_to_wavy_xy_mse_ratio": (sw_xy / ws_xy if sw_xy is not None and ws_xy else None),
                "smooth_to_wavy_magnitude_ratio_median": sw_mag,
                "wavy_to_smooth_magnitude_ratio_median": ws_mag,
                "smooth_to_wavy_model_residual_median": sw_resid,
                "wavy_to_smooth_model_residual_median": ws_resid,
                "smooth_to_wavy_model_residual_ratio": (sw_resid / ws_resid if sw_resid is not None and ws_resid else None),
                "smooth_to_wavy_cos_norm_median": sw.get("cos_norm_median"),
                "wavy_to_smooth_cos_norm_median": ws.get("cos_norm_median"),
                "case_progress_outputs": waviness_plot_paths,
            },
            "interpretation": "The model handles wavy-to-smooth almost at AE-floor scale, but fails to build new shorter-lengthscale waviness; use the case/progress plot as the bottleneck figure.",
        })

    frac_noise = as_float(g.get("frac_delta_below_noise_floor"))
    snr = as_float(g.get("delta_snr_mean"))
    if frac_noise is not None:
        findings.append({
            "priority": "P1",
            "name": "Many local deltas are below the diffusion terminal noise floor",
            "evidence": {"delta_snr_mean": snr, "frac_delta_below_noise_floor": frac_noise},
            "interpretation": "The local-step target is often tiny relative to the diffusion noising process; this makes direction and amplitude brittle.",
        })

    oracle_sw = dig(oracle, "summary", "smooth_to_wavy") or {}
    oracle_bottleneck = None
    if oracle_sw:
        oracle_actual = as_float(oracle_sw.get("actual_xy_mse_median"))
        oracle_true_mag = as_float(oracle_sw.get("model_direction_true_magnitude_xy_mse_median"))
        oracle_true_dir = as_float(oracle_sw.get("true_direction_model_magnitude_xy_mse_median"))
        if oracle_true_dir is not None and oracle_true_mag is not None:
            oracle_bottleneck = "direction" if oracle_true_dir < oracle_true_mag else "magnitude"
        findings.append({
            "priority": "P0",
            "name": "Oracle split for smooth-to-wavy is available",
            "evidence": oracle_sw,
            "interpretation": (
                "Oracle swap points to direction as the larger smooth-to-wavy bottleneck."
                if oracle_bottleneck == "direction"
                else "Oracle swap points to magnitude as the larger smooth-to-wavy bottleneck."
                if oracle_bottleneck == "magnitude"
                else "Use this to decide whether the next fix should target magnitude or direction."
            ),
        })

    first25_local = first25.get("local_first25") if isinstance(first25, dict) else None
    first25_later = first25.get("local_after25") if isinstance(first25, dict) else None
    rollout_variants = first25.get("rollout_variants") if isinstance(first25, dict) else None
    first25_baseline = None
    first25_teacher = None
    first25_best_scale = None
    if isinstance(rollout_variants, list):
        scale_rows = []
        for row in rollout_variants:
            if not isinstance(row, dict):
                continue
            if row.get("variant") == "baseline":
                first25_baseline = row
            elif row.get("variant") == "teacher_force_first25":
                first25_teacher = row
            elif row.get("variant") == "early_scale":
                scale_rows.append(row)
        if scale_rows:
            first25_best_scale = min(
                scale_rows,
                key=lambda r: as_float(r.get("final_xy_mse_mean")) or float("inf"),
            )
    if first25_local:
        base_xy = as_float((first25_baseline or {}).get("final_xy_mse_mean"))
        teacher_xy = as_float((first25_teacher or {}).get("final_xy_mse_mean"))
        teacher_gain = ((base_xy - teacher_xy) / base_xy) if base_xy and teacher_xy else None
        findings.append({
            "priority": "P0",
            "name": "First 25 percent progress diagnosis is available",
            "evidence": {
                "local_first25": first25_local,
                "local_after25": first25_later,
                "baseline_rollout": first25_baseline,
                "best_early_scale_rollout": first25_best_scale,
                "teacher_force_first25_rollout": first25_teacher,
                "teacher_force_relative_gain": teacher_gain,
                "rollout_variants": rollout_variants,
            },
            "interpretation": (
                "Teacher-forcing the first 25 percent strongly improves rollout, while simple early scaling barely moves it; early direction/state error is causal."
                if teacher_gain is not None and teacher_gain > 0.10
                else "This separates local early-step quality from accumulated rollout damage and tests early-step scale as a rollout-only lever."
            ),
        })

    r2 = as_float(g.get("linear_R2_delta_from_conditions"))
    knn = as_float(g.get("knn_delta_coherence_mean"))
    if r2 is not None:
        findings.append({
            "priority": "P1",
            "name": "Conditions alone do not determine the local step",
            "evidence": {"linear_R2_delta_from_conditions": r2, "knn_delta_coherence_mean": knn},
            "interpretation": "The trajectory step is history/state dependent; progress and current latent help, but case conditions alone are ambiguous.",
        })

    clip_xy = as_float(rollout_clip.get("rollout_final_xy_mse_mean"))
    raw_xy = as_float(rollout_unclip.get("rollout_final_xy_mse_mean"))
    if clip_xy is not None or raw_xy is not None:
        findings.append({
            "priority": "P1",
            "name": "Rollout needs step clipping to become competitive",
            "evidence": {"rollout_clip_0_075_xy_mse": clip_xy, "rollout_unclipped_xy_mse": raw_xy},
            "interpretation": "The model is sensitive to accumulated step errors; clipping helps, but the first25/oracle diagnostics decide whether the next lever is direction, magnitude, or state reset.",
        })

    best_alpha_probe = aoa.get("best_alpha_next_probe") if isinstance(aoa, dict) else None
    best_final_probe = aoa.get("best_final_from_delta_probe") if isinstance(aoa, dict) else None
    aoa_head_metrics = aoa.get("trained_aoa_head_metrics") if isinstance(aoa, dict) else None
    if isinstance(best_alpha_probe, dict) or isinstance(aoa_head_metrics, dict):
        probe_mae = as_float(dig(best_alpha_probe, "alpha_next", "mae"))
        final_probe_mae = as_float(dig(best_final_probe, "final_from_delta", "mae"))
        head_final_mae = as_float((aoa_head_metrics or {}).get("aoa_mae"))
        findings.append({
            "priority": "P1",
            "name": "AoA information diagnosis is available",
            "evidence": {
                "best_alpha_next_probe": best_alpha_probe,
                "best_final_from_delta_probe": best_final_probe,
                "trained_aoa_head_metrics": aoa_head_metrics,
            },
            "interpretation": (
                "Simple deployable AoA probes beat the trained AoA head; use a deterministic AoA head on conditions+alpha_current instead of diffusion-style delta accumulation."
                if head_final_mae is not None and final_probe_mae is not None and head_final_mae > final_probe_mae
                else "Use the AoA probes to decide whether AoA information comes from conditions/alpha_current or from latent geometry."
            ),
        })

    tried = {
        "baseline_epsilon": "worse local xy_mse around 8e-5 in stored outputs.",
        "stepcompression_5": "did not solve it; magnitude and direction degraded in stored diagnosis.",
        "x0_progress": "best stored geometry arm; local xy_mse around 5.3e-5 and clipped rollout around 5.0e-5.",
        "isw_phase_weighting": "was tried earlier but should stay off for x0_progress unless re-tested cleanly.",
        "direction_loss": "available as an arm; oracle split now suggests smooth-to-wavy direction is the larger bottleneck than pure magnitude.",
        "log_magnitude_loss": "available as an arm; useful only if paired with direction/state diagnostics, because pure magnitude oracle did not fix smooth-to-wavy.",
        "waviness_reweighting": "available as x0_progress_wavw; targeted fix candidate for smooth-to-wavy under-shoot.",
        "joint_aoa": "tested and rejected; separate AoA head is the fair path.",
    }

    recommendations = [
        "Evaluate the O3 curve with rollout_final_xy_mse_mean for Gradient Diffusion, not only one-step xy_mse, if the claim is data amplification over optimization runs.",
        "Do not use a simple early-step scale fix as the main solution; first25 scaling only gives a tiny rollout improvement.",
        "Prioritize a targeted smooth-to-wavy direction/state fix: direction loss or direction head gated to positive delta_waviness and early progress.",
        "Use teacher_force_first25 as the upper-bound rollout target; it shows how much can be won if the early state is corrected.",
        "For small-data regimes, generate the same waviness diagnosis for n50/n100/n200; the blue curve at n100 likely hides the same smooth-to-wavy under-shoot.",
        "Keep AoA separate; the geometry bottleneck shown here is not AoA.",
    ]

    return {
        "checkpoint": str(checkpoint),
        "diagnostics": diagnostics,
        "headline": "Current bottleneck is not contour validity or AoA; it is early smooth-to-wavy direction/state error plus rollout accumulation.",
        "key_metrics": {
            "one_step_xy_mse": xy,
            "ae_floor_xy_mse": ae_floor,
            "rollout_clip_0_075_xy_mse": clip_xy,
            "rollout_unclipped_xy_mse": raw_xy,
            "global_magnitude_ratio_median": b.get("magnitude_ratio_median"),
            "global_cos_norm_median": b.get("direction_cosine_norm_median"),
            "smooth_to_wavy_magnitude_ratio_median": sw_mag,
            "smooth_to_wavy_model_residual_median": sw_resid,
            "smooth_to_wavy_xy_mse_median": sw_xy,
            "wavy_to_smooth_xy_mse_median": ws_xy,
            "smooth_to_wavy_xy_mse_ratio": (sw_xy / ws_xy if sw_xy is not None and ws_xy else None),
            "smooth_to_wavy_model_residual_ratio": (sw_resid / ws_resid if sw_resid is not None and ws_resid else None),
            "waviness_case_progress_outputs": waviness_plot_paths,
            "frac_delta_below_noise_floor": frac_noise,
            "oracle_smooth_to_wavy": oracle_sw or None,
            "oracle_smooth_to_wavy_bottleneck": oracle_bottleneck,
            "first25_local": first25_local,
            "first25_baseline_rollout": first25_baseline,
            "first25_best_early_scale_rollout": first25_best_scale,
            "first25_teacher_force_rollout": first25_teacher,
            "aoa_best_alpha_next_probe_mae": probe_mae if "probe_mae" in locals() else None,
            "aoa_best_final_from_delta_probe_mae": final_probe_mae if "final_probe_mae" in locals() else None,
            "aoa_trained_head_final_mae": head_final_mae if "head_final_mae" in locals() else None,
        },
        "findings": findings,
        "already_tried_or_available": tried,
        "recommendations": recommendations,
        "sampler_sweep_available": bool(sampler),
        "first25_available": bool(first25),
        "oracle_magnitude_available": bool(oracle),
    }

def main() -> None:
    args = parse_args()
    checkpoint = Path(args.checkpoint) if args.checkpoint else default_checkpoint()
    if args.list:
        for diag in DIAGNOSTICS:
            print(f"{diag.key:12s} {diag.module:45s} {diag.purpose}")
        return
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    OUT.mkdir(parents=True, exist_ok=True)

    run_results: list[dict[str, Any]] = []
    if not args.summarize_only:
        for diag in selected(args):
            print(f"[diag-pipeline] running {diag.key}: {diag.purpose}")
            try:
                result = run_diag(diag, checkpoint, args)
            except subprocess.TimeoutExpired as exc:
                result = {"key": diag.key, "returncode": -1, "timeout": True, "seconds": args.timeout, "error": str(exc)}
            run_results.append(result)
            print(f"[diag-pipeline] {diag.key} returncode={result.get('returncode')} seconds={result.get('seconds')}")
            if args.fail_fast and result.get("returncode") not in (0, None):
                break

    summary = summarize_existing(checkpoint, run_results)
    run_summary_path = checkpoint.parent / "diag_pipeline" / "gradient_bottleneck_summary.json"
    save_json(summary, run_summary_path)
    save_json(summary, OUT / "gradient_bottleneck_summary.json")
    print(f"[diag-pipeline] summary -> {run_summary_path}")
    print(summary["headline"])
    for finding in summary["findings"]:
        print(f"- {finding['priority']} {finding['name']}: {finding['interpretation']}")

if __name__ == "__main__":
    main()
