from __future__ import annotations

import json
from pathlib import Path
import sys
import csv
import math
import statistics


ROOT = Path(__file__).resolve().parent
MODEL_A_DIR = ROOT / "model_a_newAE"
MODEL_B_DIR = ROOT / "model_b_onestep"
MODEL_A_METRICS = MODEL_A_DIR / "outputs" / "frac100" / "metrics" / "metrics_summary.json"
MODEL_B_METRICS = MODEL_B_DIR / "outputs" / "frac100" / "metrics" / "metrics_summary.json"
MODEL_B_LATENT_CSV = MODEL_B_DIR / "outputs" / "frac100" / "metrics" / "csv" / "latent_step_pair_metrics_enriched.csv"
OUT_DIR = MODEL_B_DIR / "outputs" / "frac100" / "metrics"
OUT_JSON = OUT_DIR / "comparison_model_a_newAE_vs_model_b_onestep.json"
OUT_MD = OUT_DIR / "comparison_model_a_newAE_vs_model_b_onestep.md"
REFERENCE_JSON = OUT_DIR / "model_b_onestep_reference_config.json"
MODEL_B_MODEL_FILE = MODEL_B_DIR / "model.py"


def _safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def _safe_mean(values: list[float]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def _safe_median(values: list[float]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return None
    return float(statistics.median(finite))


def _extract_simple_assignment(text: str, name: str, cast):
    prefix = f"{name} = "
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            raw = stripped[len(prefix):].strip()
            if "#" in raw:
                raw = raw.split("#", 1)[0].strip()
            if raw.endswith(","):
                raw = raw[:-1].strip()
            if cast is bool:
                return raw == "True"
            if cast is str:
                return raw.strip("\"'")
            return cast(raw)
    raise KeyError(f"Could not find assignment for {name}")


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _latent_summary_from_pair_csv(path: Path) -> dict:
    if not path.exists():
        return {"available": False, "reason": f"missing {path}"}
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return {"available": False, "reason": f"empty {path}"}

    latent_mse_vals = [_safe_float(r.get("latent_mse")) for r in rows]
    delta_cos_vals = [_safe_float(r.get("delta_cosine")) for r in rows]
    delta_norm_vals = [_safe_float(r.get("delta_norm_l2_ratio")) for r in rows]
    xy_mse_vals = [_safe_float(r.get("xy_mse")) for r in rows]
    shape_mse_vals = [_safe_float(r.get("shape_mse")) for r in rows]

    out = {
        "available": True,
        "n_pairs": int(len(rows)),
        "mean_latent_mse": _safe_mean(latent_mse_vals),
        "mean_delta_cosine": _safe_mean(delta_cos_vals),
        "median_delta_cosine": _safe_median(delta_cos_vals),
        "mean_delta_norm_l2_ratio": _safe_mean(delta_norm_vals),
        "mean_xy_mse": _safe_mean(xy_mse_vals),
        "mean_shape_mse": _safe_mean(shape_mse_vals),
    }

    if "direction_quality" in rows[0]:
        counts: dict[str, int] = {}
        for row in rows:
            key = str(row.get("direction_quality", "nan"))
            counts[key] = counts.get(key, 0) + 1
        out["direction_quality_counts"] = counts

    if "delta_size_bucket" in rows[0]:
        out["by_true_delta_size"] = {}
        grouped: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            bucket = str(row.get("delta_size_bucket", "nan"))
            grouped.setdefault(bucket, []).append(row)
        for bucket, group in grouped.items():
            out["by_true_delta_size"][bucket] = {
                "n": int(len(group)),
                "delta_cosine_mean": _safe_mean([_safe_float(r.get("delta_cosine")) for r in group]),
                "delta_norm_l2_ratio_mean": _safe_mean([_safe_float(r.get("delta_norm_l2_ratio")) for r in group]),
                "latent_mse_mean": _safe_mean([_safe_float(r.get("latent_mse")) for r in group]),
                "xy_mse_mean": _safe_mean([_safe_float(r.get("xy_mse")) for r in group]),
                "shape_mse_mean": _safe_mean([_safe_float(r.get("shape_mse")) for r in group]),
            }
    return out


def _build_reference_config_from_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    unet_c_dim = 10
    if '"c_dim":' in text:
        marker = '"c_dim":'
        raw = text.split(marker, 1)[1].split(",", 1)[0].strip()
        try:
            unet_c_dim = int(raw)
        except Exception:
            unet_c_dim = 10
    sampler_t = 150
    if '"T":' in text:
        marker = '"T":'
        raw = text.split(marker, 1)[1].split(",", 1)[0].strip()
        try:
            sampler_t = int(raw)
        except Exception:
            sampler_t = 150
    return {
        "status": "current_frozen_reference",
        "model": "model_b_onestep",
        "notes": [
            "Treat this as the current best-known Model B reference until a clearly better successor exists.",
            "Keep eval-only delta scaling disabled for the reference comparison.",
            "Large-step-weighted delta reconstruction remains enabled with strength 1.0.",
        ],
        "config": {
            "step_compression": _extract_simple_assignment(text, "STEP_COMPRESSION", int),
            "delta_direction_loss_weight": _extract_simple_assignment(text, "DELTA_DIRECTION_LOSS_WEIGHT", float),
            "delta_norm_loss_weight": _extract_simple_assignment(text, "DELTA_NORM_LOSS_WEIGHT", float),
            "delta_magnitude_guard_loss_weight": _extract_simple_assignment(text, "DELTA_MAGNITUDE_GUARD_LOSS_WEIGHT", float),
            "large_step_weight_enable": _extract_simple_assignment(text, "LARGE_STEP_WEIGHT_ENABLE", bool),
            "large_step_weight_strength": _extract_simple_assignment(text, "LARGE_STEP_WEIGHT_STRENGTH", float),
            "large_step_weight_power": _extract_simple_assignment(text, "LARGE_STEP_WEIGHT_POWER", float),
            "eval_delta_scaling_enable": _extract_simple_assignment(text, "EVAL_DELTA_SCALING_ENABLE", bool),
            "unet_c_dim": unet_c_dim,
            "sampler_T": sampler_t,
        },
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model_a = _load_json(MODEL_A_METRICS)
    model_b = _load_json(MODEL_B_METRICS)
    latent_b = _latent_summary_from_pair_csv(MODEL_B_LATENT_CSV)
    reference = _build_reference_config_from_file(MODEL_B_MODEL_FILE)

    model_a_gen = model_a["DDM"]["generation_metrics"]
    model_b_gen = model_b["DDM_Model_B_Onestep"]["generation_metrics"]

    comparison = {
        "models": {
            "model_a_newAE": {
                "metrics_path": str(MODEL_A_METRICS),
                "generation_metrics": model_a_gen,
            },
            "model_b_onestep": {
                "metrics_path": str(MODEL_B_METRICS),
                "generation_metrics": model_b_gen,
                "latent_step_metrics": latent_b,
                "reference_config": reference["config"],
            },
        },
        "direct_generation_comparison": {
            "common_test_case_note": model_a_gen.get("sample_source", "unknown"),
            "xy_mse": {
                "model_a_newAE": _safe_float(model_a_gen.get("xy_mse")),
                "model_b_onestep": _safe_float(model_b_gen.get("xy_mse")),
            },
            "shape_mse": {
                "model_a_newAE": _safe_float(model_a_gen.get("shape_mse")),
                "model_b_onestep": _safe_float(model_b_gen.get("shape_mse")),
            },
            "latent_mse": {
                "model_a_newAE": _safe_float(model_a_gen.get("latent_mse")),
                "model_b_onestep_rollout": _safe_float(model_b_gen.get("latent_mse")),
                "model_b_onestep_one_step": latent_b.get("mean_latent_mse"),
            },
            "aoa_mae": {
                "model_a_newAE": _safe_float(model_a_gen.get("aoa_mae")),
                "model_b_onestep": _safe_float(model_b_gen.get("aoa_mae")),
            },
        },
        "interpretation_notes": [
            "model_a_newAE and model_b_onestep are directly comparable for generation/rollout metrics on the shared final-case evaluation.",
            "The detailed latent-step direction and norm metrics are specific to model_b_onestep and should be read as additional transition-quality evidence rather than a direct apples-to-apples baseline comparison.",
        ],
    }

    with open(REFERENCE_JSON, "w", encoding="utf-8") as f:
        json.dump(reference, f, indent=2)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    lines = []
    lines.append("# Model Comparison\n")
    lines.append("## Scope")
    lines.append("- `model_a_newAE`: final generation metrics from its existing shared-case evaluation.")
    lines.append("- `model_b_onestep`: rollout generation metrics plus one-step latent transition analysis.")
    lines.append("")
    lines.append("## Frozen Reference")
    lines.append("- `model_b_onestep` is currently frozen as the active reference config.")
    lines.append(f"- `delta_direction_loss_weight = {reference['config']['delta_direction_loss_weight']}`")
    lines.append(f"- `delta_norm_loss_weight = {reference['config']['delta_norm_loss_weight']}`")
    lines.append(f"- `delta_magnitude_guard_loss_weight = {reference['config']['delta_magnitude_guard_loss_weight']}`")
    lines.append(f"- `large_step_weight_strength = {reference['config']['large_step_weight_strength']}`")
    lines.append(f"- `eval_delta_scaling_enable = {reference['config']['eval_delta_scaling_enable']}`")
    lines.append("")
    lines.append("## Direct Generation Comparison")
    lines.append(
        f"- `xy_mse`: `model_a_newAE = {model_a_gen.get('xy_mse'):.6e}`, "
        f"`model_b_onestep = {model_b_gen.get('xy_mse'):.6e}`"
    )
    if model_a_gen.get("shape_mse") is not None and model_b_gen.get("shape_mse") is not None:
        lines.append(
            f"- `shape_mse`: `model_a_newAE = {model_a_gen.get('shape_mse'):.6e}`, "
            f"`model_b_onestep = {model_b_gen.get('shape_mse'):.6e}`"
        )
    elif model_a_gen.get("shape_mse") is not None:
        lines.append(f"- `shape_mse` (`model_a_newAE` only here): `{model_a_gen.get('shape_mse'):.6e}`")
    lines.append(
        f"- `latent_mse`: `model_a_newAE = {model_a_gen.get('latent_mse'):.6e}`, "
        f"`model_b_onestep rollout = {model_b_gen.get('latent_mse'):.6e}`"
    )
    lines.append(
        f"- `aoa_mae`: `model_a_newAE = {model_a_gen.get('aoa_mae'):.6f}`, "
        f"`model_b_onestep = {model_b_gen.get('aoa_mae'):.6f}`"
    )
    for metric_key in (
        "point_error_mean_l2",
        "point_error_p95_l2",
        "point_error_max_l2",
        "middle_band_point_error_mean_l2",
        "middle_band_point_error_p95_l2",
        "middle_band_point_error_max_l2",
        "tip_error_l2",
        "tip_upper_1_error_l2",
        "tip_lower_1_error_l2",
    ):
        if model_a_gen.get(metric_key) is not None and model_b_gen.get(metric_key) is not None:
            lines.append(
                f"- `{metric_key}`: `model_a_newAE = {model_a_gen.get(metric_key):.6e}`, "
                f"`model_b_onestep = {model_b_gen.get(metric_key):.6e}`"
            )
    lines.append("")
    if latent_b.get("available"):
        lines.append("## Model B One-Step Transition Metrics")
        lines.append(f"- `mean latent_mse = {latent_b['mean_latent_mse']:.6e}`")
        lines.append(f"- `mean delta_cosine = {latent_b['mean_delta_cosine']:.3f}`")
        lines.append(f"- `median delta_cosine = {latent_b['median_delta_cosine']:.3f}`")
        lines.append(f"- `mean delta_norm_l2_ratio = {latent_b['mean_delta_norm_l2_ratio']:.3f}`")
        lines.append(f"- `mean xy_mse = {latent_b['mean_xy_mse']:.6e}`")
        lines.append(f"- `mean shape_mse = {latent_b['mean_shape_mse']:.6e}`")
        dq = latent_b.get("direction_quality_counts", {})
        if dq:
            lines.append(
                f"- direction counts: `wrong={dq.get('wrong', 0)}`, `weak={dq.get('weak', 0)}`, "
                f"`okay={dq.get('okay', 0)}`, `strong={dq.get('strong', 0)}`"
            )
        delta_buckets = latent_b.get("by_true_delta_size", {})
        for bucket in ("large", "medium", "small"):
            row = delta_buckets.get(bucket)
            if not row:
                continue
            lines.append(
                f"- `{bucket}`: `delta_cosine_mean={row['delta_cosine_mean']:.3f}`, "
                f"`delta_norm_ratio_mean={row['delta_norm_l2_ratio_mean']:.3f}`, "
                f"`latent_mse_mean={row['latent_mse_mean']:.6e}`"
            )
        lines.append("")
    else:
        lines.append("## Model B One-Step Transition Metrics")
        lines.append(f"- unavailable: {latent_b.get('reason', 'unknown reason')}")
        lines.append("")
    lines.append("## Notes")
    lines.append(f"- shared-case source: `{model_a_gen.get('sample_source', 'unknown')}`")
    lines.append("- rerun `latent_step_analysis.py` after any evaluation-setting change to refresh the on-disk Model B transition report.")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote reference config: {REFERENCE_JSON}")
    print(f"Wrote comparison JSON: {OUT_JSON}")
    print(f"Wrote comparison markdown: {OUT_MD}")


if __name__ == "__main__":
    main()
