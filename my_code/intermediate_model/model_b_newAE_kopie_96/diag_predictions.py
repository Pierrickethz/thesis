"""Prediction magnitude/direction diagnostics for model_b_newAE_kopie_96."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diag_common import finite_mean, finite_median, prepare_loaded_context, progress_for_pairs, sample_indices, save_json
import model as m

OUT = Path(__file__).resolve().parent / "outputs" / "diag_predictions"
OUT.mkdir(parents=True, exist_ok=True)
MAX_PAIRS = int(os.environ.get("MODEL_B_DIAG_MAX_PAIRS", "2500"))


def _safe_unit(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = delta.reshape(len(delta), -1)
    norm = np.linalg.norm(flat, axis=1).astype(np.float32)
    unit = flat / np.maximum(norm[:, None], 1e-8)
    return unit.reshape(delta.shape).astype(np.float32), norm


def _decode_renorm(ctx, z: np.ndarray) -> np.ndarray:
    xy = m.decode_latents(ctx["bae"], np.asarray(z, dtype=np.float32), device=ctx["device"])
    return np.asarray([m.renorm_airfoil(item) for item in xy], dtype=np.float32)


def _xy_metrics(pred_xy: np.ndarray, target_xy: np.ndarray) -> dict[str, float]:
    diff = np.asarray(pred_xy, dtype=np.float32) - np.asarray(target_xy, dtype=np.float32)
    mse_per = np.mean(diff**2, axis=(1, 2))
    mae_per = np.mean(np.abs(diff), axis=(1, 2))
    return {
        "xy_mse": float(np.mean(mse_per)) if mse_per.size else float("nan"),
        "xy_rmse": float(np.sqrt(np.mean(mse_per))) if mse_per.size else float("nan"),
        "xy_mae": float(np.mean(mae_per)) if mae_per.size else float("nan"),
        "xy_mse_median": float(np.median(mse_per)) if mse_per.size else float("nan"),
        "xy_mse_p90": float(np.percentile(mse_per, 90)) if mse_per.size else float("nan"),
    }


def _oracle_swap_metrics(ctx, arrays: dict) -> dict:
    z_curr = np.asarray(arrays["z_curr"], dtype=np.float32)
    z_next = np.asarray(arrays["z_next"], dtype=np.float32)
    gen_latents = np.asarray(arrays["gen_latents"], dtype=np.float32)
    target_xy = np.asarray(arrays["target_xy"], dtype=np.float32)

    true_delta = z_next - z_curr
    pred_delta = gen_latents - z_curr
    true_unit, true_mag = _safe_unit(true_delta)
    pred_unit, pred_mag = _safe_unit(pred_delta)

    z_pred_dir_true_mag = z_curr + pred_unit * true_mag.reshape(-1, 1, 1)
    z_true_dir_pred_mag = z_curr + true_unit * pred_mag.reshape(-1, 1, 1)
    z_true_dir_unit_mag = z_curr + true_unit * np.ones_like(pred_mag).reshape(-1, 1, 1)
    z_pred_dir_unit_mag = z_curr + pred_unit * np.ones_like(pred_mag).reshape(-1, 1, 1)

    pred_dir_true_mag_xy = _decode_renorm(ctx, z_pred_dir_true_mag)
    true_dir_pred_mag_xy = _decode_renorm(ctx, z_true_dir_pred_mag)
    true_dir_unit_mag_xy = _decode_renorm(ctx, z_true_dir_unit_mag)
    pred_dir_unit_mag_xy = _decode_renorm(ctx, z_pred_dir_unit_mag)

    cosine = np.sum(
        true_delta.reshape(len(true_delta), -1) * pred_delta.reshape(len(pred_delta), -1),
        axis=1,
    ) / np.maximum(true_mag * pred_mag, 1e-12)
    mag_ratio = pred_mag / np.maximum(true_mag, 1e-12)

    return {
        "definition": (
            "Oracle swap in raw latent space. pred_direction_true_magnitude isolates direction; "
            "true_direction_pred_magnitude isolates magnitude."
        ),
        "n": int(len(z_curr)),
        "mean_cosine": finite_mean(cosine),
        "median_cosine": finite_median(cosine),
        "mag_ratio_median": finite_median(mag_ratio),
        "mag_ratio_mean": finite_mean(mag_ratio),
        "actual_prediction": _xy_metrics(arrays["gen_xy"], target_xy),
        "pred_direction_true_magnitude": _xy_metrics(pred_dir_true_mag_xy, target_xy),
        "true_direction_pred_magnitude": _xy_metrics(true_dir_pred_mag_xy, target_xy),
        "true_direction_unit_magnitude": _xy_metrics(true_dir_unit_mag_xy, target_xy),
        "pred_direction_unit_magnitude": _xy_metrics(pred_dir_unit_mag_xy, target_xy),
    }


def evaluate_split(ctx, split_name, traj):
    progress = progress_for_pairs(traj)
    indices = sample_indices(np.arange(len(progress), dtype=np.int64), MAX_PAIRS, seed=42)
    rows, arrays = m.evaluate_pair_indices(
        ctx["bae"], ctx["unet"], ctx["sampler"], traj, ctx["norm_stats"], ctx["device"],
        indices, sampling_mode="terminal_x0",
    )
    pred = np.asarray([r["pred_delta_raw_l2"] for r in rows], dtype=np.float64)
    true = np.asarray([r["true_delta_raw_l2"] for r in rows], dtype=np.float64)
    ratio = np.asarray([r["delta_raw_l2_ratio"] for r in rows], dtype=np.float64)
    cos = np.asarray([r["delta_cosine"] for r in rows], dtype=np.float64)
    prog_rows = progress[np.asarray([r["pair_index"] for r in rows], dtype=np.int64)] if rows else np.asarray([])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(true, pred, s=8, alpha=0.35)
    lim = max(np.nanmax(true) if true.size else 1.0, np.nanmax(pred) if pred.size else 1.0)
    ax.plot([0, lim], [0, lim], color="black", lw=1)
    ax.set_xlabel("true ||delta_raw||")
    ax.set_ylabel("pred ||delta_raw||")
    ax.set_title(f"{split_name}: pred vs true magnitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"plot1_pred_vs_true_magnitude_{split_name}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(true, ratio, s=8, alpha=0.35)
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xlabel("true ||delta_raw||")
    ax.set_ylabel("pred/true raw L2")
    ax.set_yscale("log")
    ax.set_title(f"{split_name}: ratio vs true lengthscale")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / f"plot3_ratio_vs_lengthscale_{split_name}.png", dpi=150)
    plt.close(fig)

    return {
        "split": split_name,
        "n_pairs_eval": len(rows),
        "physical_ratio_global": finite_mean(ratio),
        "ratio_median": finite_median(ratio),
        "mean_cosine": finite_mean(cos),
        "mean_true_l2": finite_mean(true),
        "mean_pred_l2": finite_mean(pred),
        "progress_min": float(np.nanmin(prog_rows)) if prog_rows.size else float("nan"),
        "progress_max": float(np.nanmax(prog_rows)) if prog_rows.size else float("nan"),
        "oracle_swap": _oracle_swap_metrics(ctx, arrays) if rows else {},
    }


def main():
    ctx = prepare_loaded_context("cpu")
    prepared = ctx["prepared"]
    train = evaluate_split(ctx, "train", prepared["train_trajectory"])
    test = evaluate_split(ctx, "test", prepared["test_trajectory"])
    summary = {
        "definition": "terminal_x0 one-step predictions over sampled trajectory pairs",
        "max_pairs_per_split": MAX_PAIRS,
        "train": train,
        "test": test,
    }
    save_json(summary, OUT / "rollout_accumulation.json")
    print(f"Prediction diagnostics: {OUT / 'rollout_accumulation.json'}")


if __name__ == "__main__":
    main()
