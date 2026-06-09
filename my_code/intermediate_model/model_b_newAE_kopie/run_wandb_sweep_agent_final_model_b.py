#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path


LOCAL_ROOT = Path(__file__).resolve().parent
SWEEP_OUTPUT_ROOT = LOCAL_ROOT / "outputs" / "wandb_sweeps" / "final_model_b"


def _bool_env(value) -> str:
    return "1" if bool(value) else "0"


def _float_config(config: dict, key: str, default: float) -> float:
    value = config.get(key, default)
    return float(value)


def _int_config(config: dict, key: str, default: int) -> int:
    value = config.get(key, default)
    return int(value)


def build_env(config: dict, run_id: str, output_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    seed = _int_config(config, "seed", 42)
    run_tag = f"wandb_final_b_{run_id}_s{seed}"

    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "MODEL_B_LOAD_AE": "1",
            "MODEL_B_LOAD_DDM": "0",
            "MODEL_B_RUN_VARIANT_TAG": run_tag,
            "MODEL_B_DDM_CHECKPOINT_INTERVAL": "999999",
            "MODEL_B_TRAIN_EVAL_DIAG_EVERY": "50",
            "MODEL_B_PURE_TERMINAL_FRACTION": str(_float_config(config, "pure_terminal_fraction", 0.05)),
            "MODEL_B_ROLLOUT_DELTA_CLIP": str(_float_config(config, "rollout_delta_clip", 0.10)),
            "MODEL_B_DIRECTION_LOSS_WEIGHT": str(_float_config(config, "direction_loss_weight", 1.0)),
            "MODEL_B_LOG_MAG_LOSS_WEIGHT": str(_float_config(config, "log_mag_loss_weight", 0.005)),
            "MODEL_B_SAMPLER_END_X": str(_float_config(config, "sampler_end_x", 0.002)),
            "MODEL_B_SAMPLER_END_ALPHA": str(_float_config(config, "sampler_end_alpha", 0.00023)),
            "MODEL_B_ISW_PHASE_WEIGHTS": str(config.get("isw_phase_weights", "2,1,1,1")),
            "MODEL_B_PROGRESS_REG_ENABLED": _bool_env(config.get("progress_reg_enabled", True)),
            "MODEL_B_PROGRESS_REG_RAW_LOGMAG_WEIGHT": str(
                _float_config(config, "progress_reg_raw_logmag_weight", 0.02)
            ),
            "MODEL_B_PROGRESS_REG_TINY_L2_WEIGHT": str(
                _float_config(config, "progress_reg_tiny_l2_weight", 0.05)
            ),
            "MODEL_B_LATE_STEP_L1_SHRINK_WEIGHT": str(
                _float_config(config, "late_step_l1_shrink_weight", 0.01)
            ),
            "MODEL_B_AOA_ZERO_NORM_WEIGHT": str(_float_config(config, "aoa_zero_norm_weight", 0.0)),
            "MODEL_B_ALPHA_NEXT_LOSS_WEIGHT": str(_float_config(config, "alpha_next_loss_weight", 0.10)),
            "MODEL_B_PROGRESS_NORM_BINS": str(_int_config(config, "progress_norm_bins", 0)),
            "MODEL_B_ROLLOUT_AUTO_SELECT_BEST_SAMPLER": "0",
            "MODEL_B_ROLLOUT_SELECTION_METRIC": "xy_rmse",
            "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE": "ddim_x0",
            "MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS": "5",
            "MODEL_B_ROLLOUT_DDIM_CANDIDATE_STEPS": "5",
            "MODEL_B_OUTPUT_DIR": str(output_dir),
        }
    )
    return env


def load_summary(output_dir: Path) -> dict:
    summary_path = output_dir / "metrics" / "metrics_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"missing metrics summary: {summary_path}")
    return json.loads(summary_path.read_text())


def _first_present(mapping: dict, *keys: str):
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def _safe_float(value, default: float) -> float:
    try:
        if value is None or value == "":
            return float(default)
        result = float(value)
        return result if math.isfinite(result) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value, default: int) -> int:
    try:
        if value is None or value == "":
            return int(default)
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def extract_metrics(summary: dict) -> dict:
    ddm = summary.get("DDM", {})
    gen = ddm.get("generation_metrics", {})
    ae_floor = summary.get("AE_floor", {})
    hist = ddm.get("history", {})

    return {
        "xy_mse_rollout": _safe_float(_first_present(gen, "xy_mse_rollout", "xy_mse"), 9.99),
        "xy_rmse_rollout": _safe_float(_first_present(gen, "xy_rmse_rollout", "xy_rmse"), 9.99),
        "xy_mae_rollout": _safe_float(_first_present(gen, "xy_mae_rollout", "xy_mae"), 9.99),
        "xy_mse_sample_mean": _safe_float(gen.get("xy_mse_sample_mean"), 9.99),
        "xy_mse_sample_median": _safe_float(gen.get("xy_mse_sample_median"), 9.99),
        "xy_mse_sample_p90": _safe_float(gen.get("xy_mse_sample_p90"), 9.99),
        "xy_mse_sample_p95": _safe_float(gen.get("xy_mse_sample_p95"), 9.99),
        "xy_mse_sample_max": _safe_float(gen.get("xy_mse_sample_max"), 9.99),
        "xy_mae_sample_mean": _safe_float(gen.get("xy_mae_sample_mean"), 9.99),
        "xy_mae_sample_median": _safe_float(gen.get("xy_mae_sample_median"), 9.99),
        "xy_closer_frac_raw_data": _safe_float(gen.get("xy_closer_frac_raw_data"), -1.0),
        "close_xy": _safe_float(gen.get("xy_closer_frac_raw_data"), -1.0),
        "ddm_index": _safe_float(ae_floor.get("ddm_index"), 99.0),
        "aoa_mae": _safe_float(gen.get("aoa_mae"), 99.0),
        "aoa_rmse": _safe_float(gen.get("aoa_rmse"), 99.0),
        "aoa_bias": _safe_float(gen.get("aoa_bias"), 99.0),
        "latent_mse": _safe_float(gen.get("latent_mse"), 99.0),
        "latent_closer_frac": _safe_float(gen.get("latent_closer_frac"), -1.0),
        "close_z": _safe_float(gen.get("latent_closer_frac"), -1.0),
        "shape_mse": _safe_float(gen.get("shape_mse"), 99.0),
        "shape_mae": _safe_float(gen.get("shape_mae"), 99.0),
        "tip_error_l2": _safe_float(gen.get("tip_error_l2"), 99.0),
        "tip_upper_1_error_l2": _safe_float(gen.get("tip_upper_1_error_l2"), 99.0),
        "tip_lower_1_error_l2": _safe_float(gen.get("tip_lower_1_error_l2"), 99.0),
        "contour_extraction_success_rate": _safe_float(gen.get("contour_extraction_success_rate"), -1.0),
        "generated_samples": _safe_int(_first_present(gen, "generated_samples", "generated_cases"), 0),
        "dropped_invalid_samples": _safe_int(
            _first_present(gen, "dropped_invalid_samples", "dropped_invalid_cases"), 999
        ),
        "selected_epoch": _safe_int(hist.get("selected_epoch"), -1),
        "geometry_sampling_mode": str(gen.get("geometry_sampling_mode", "unknown")),
        "ddim_steps": _safe_int(gen.get("ddim_steps"), 5),
        "rollout_selection_label": str(gen.get("rollout_selection_label", "unknown")),
        "rollout_selection_metric_value": _safe_float(
            _first_present(gen, "rollout_selection_metric_value", "xy_rmse_rollout", "xy_rmse"), 99.0
        ),
    }


def run_pipeline_subprocess(config: dict, run_id: str) -> tuple[dict, Path]:
    seed = _int_config(config, "seed", 42)
    output_dir = SWEEP_OUTPUT_ROOT / f"{run_id}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"

    env = build_env(config, run_id, output_dir)
    code = (
        "import json; "
        "from pathlib import Path; "
        "import pipeline; "
        f"summary = pipeline.main(fraction=100, output_dir={str(output_dir)!r}, seed_override={seed}); "
        f"Path({str(output_dir / 'summary_returned.json')!r}).write_text(json.dumps(summary, indent=2))"
    )
    cmd = [sys.executable, "-u", "-c", code]
    with log_path.open("w") as log_file:
        process = subprocess.run(cmd, cwd=LOCAL_ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    if process.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-80:])
        raise RuntimeError(f"pipeline failed with exit code {process.returncode}; log tail:\n{tail}")
    return load_summary(output_dir), output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="W&B sweep agent for final Model B.")
    parser.add_argument("--sweep-id", default="", help="Full W&B sweep id, e.g. entity/project/id.")
    parser.add_argument("--count", type=int, default=1, help="Number of W&B runs for this agent.")
    args = parser.parse_args()

    import wandb

    def sweep_run() -> None:
        run = wandb.init()
        config = dict(run.config)
        run_id = run.id
        print(f"[wandb-final-b] start run={run_id} config={config}", flush=True)
        try:
            summary, output_dir = run_pipeline_subprocess(config, run_id)
            metrics = extract_metrics(summary)
            metrics["output_dir"] = str(output_dir)
            metrics["chainplot_inference"] = str(output_dir / "plots" / "chainplot_inference.png")
            metrics["chainplot_direct_jump"] = str(output_dir / "plots" / "chainplot_direct_jump.png")
            metrics["true_vs_generated"] = str(output_dir / "plots" / "true_vs_generated_bezier_model_b.png")
            wandb.log(metrics)
            run.summary.update(metrics)
            print(
                "[wandb-final-b] done "
                f"xy={metrics['xy_rmse_rollout']:.5f} "
                f"ddm_index={metrics['ddm_index']:.3f} "
                f"drop={metrics['dropped_invalid_samples']} "
                f"sampler={metrics['rollout_selection_label']} "
                f"out={output_dir}",
                flush=True,
            )
        except Exception as exc:
            print(f"[wandb-final-b] failed: {exc}", flush=True)
            wandb.log({"xy_rmse_rollout": 9.99, "ddm_index": 99.0, "error": str(exc)})
            run.summary["error"] = str(exc)
        finally:
            wandb.finish()

    if args.sweep_id:
        wandb.agent(args.sweep_id, function=sweep_run, count=args.count)
    else:
        sweep_run()


if __name__ == "__main__":
    main()
