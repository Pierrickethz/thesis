"""Evaluate scalar AoA diffusion heads over denoising progress.

The script produces orange MAE-vs-inference-progress plots for:
  - model_a_newAE_kopie_new/aoa_head.py, target alpha_final over test cases
  - gradient_diffusion_model_step5/gradient_diffusion_model/aoa.py, target
    delta_alpha over test trajectory pairs

For each denoising step it records the clean x0 estimate from the scalar DDPM,
averages repeated samples like the normal final predictor does, and reports the
absolute error distribution over the full test data.

Cluster example after pushing:
    cd /cluster/home/pdeboer/thesis/my_code/intermediate_model
    python -u eval_aoa_inference_progress.py --device auto
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import re
import sys
import tempfile
from dataclasses import fields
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
MODEL_A_DIR = THIS_DIR / "model_a_newAE_kopie_new"
STEP5_DIR = THIS_DIR / "gradient_diffusion_model_step5"
DATAEFF_OUT = THIS_DIR / "dataefficiency" / "outputs"
MODEL_A_N748_HEAD = DATAEFF_OUT / "model_a_newAE_kopie_new_n748" / "metrics" / "aoa_head.pt"
STEP5_N748_HEAD = DATAEFF_OUT / "gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n748" / "aoa_head.pt"
ORANGE = "#ff7f0e"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(STEP5_DIR) not in sys.path:
    sys.path.insert(0, str(STEP5_DIR))


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(data: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _safe_label(path: Path, root: Path) -> str:
    try:
        s = str(path.relative_to(root))
    except ValueError:
        s = str(path)
    s = s.replace(os.sep, "__")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_") or "aoa_head"


def _has_split_pickles(path: Path) -> bool:
    return (path / "train_test_val.pkl").exists() and (path / "train_test_val_airfoils.pkl").exists()


def _resolve_data_dir(requested: Path | str | None) -> Path:
    candidates = [
        Path(requested) if requested else None,
        Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"),
        Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"),
        THIS_DIR.parents[2] / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
        THIS_DIR.parents[2] / "data" / "biased_data",
    ]
    for candidate in candidates:
        if candidate is not None and _has_split_pickles(candidate):
            return candidate
    checked = [str(c) for c in candidates if c is not None]
    raise FileNotFoundError(f"Could not find biased_data split pickles. Checked: {checked}")


def _resolve_ae_checkpoint(requested: Path | str | None) -> Path:
    candidates = [
        Path(requested) if requested else None,
        THIS_DIR / "wavy_ae" / "outputs" / "wavy_ae_cp128" / "wavy_ae_best.pt",
        Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/wavy_ae/outputs/wavy_ae_cp128/wavy_ae_best.pt"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    checked = [str(c) for c in candidates if c is not None]
    raise FileNotFoundError(f"Could not find wavy AE checkpoint. Checked: {checked}")


def _resolve_model_a_head(requested: Path | str | None) -> Path:
    candidates = [
        Path(requested) if requested else None,
        MODEL_A_N748_HEAD,
        MODEL_A_DIR / "checkpoint_ddm" / "aoa_head.pt",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    checked = [str(c) for c in candidates if c is not None]
    raise FileNotFoundError(f"Model-A AoA head not found. Checked: {checked}")


def _resolve_gradient_heads(single_head: Path | None, pattern: str) -> list[Path]:
    if single_head is not None:
        p = Path(single_head)
        return [p] if p.exists() else []

    roots = [THIS_DIR, STEP5_DIR]
    matches: list[Path] = []
    pat = str(pattern)
    p = Path(pat)
    if p.is_absolute():
        matches.extend(sorted(p.parent.glob(p.name)))
    else:
        for root in roots:
            matches.extend(sorted(root.glob(pat)))
        # Thesis n748 default/head-of-interest even if the glob was narrowed.
        if STEP5_N748_HEAD.exists():
            matches.append(STEP5_N748_HEAD)

    seen = set()
    unique = []
    for match in matches:
        if match.exists():
            resolved = match.resolve()
            if resolved not in seen:
                seen.add(resolved)
                unique.append(match)
    return unique


def _pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _x0_from_eps(x_t: torch.Tensor, eps: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    return (x_t - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(torch.clamp(ab, min=1e-8))


@torch.no_grad()
def scalar_ddpm_progress_errors(
    net,
    ddpm,
    stats: dict,
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int,
    n_avg: int,
    ddim_steps: int,
    seed: int,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Return progress rows and final averaged predictions in target units."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    x_mean = np.asarray(stats["x_mean"], dtype=np.float32)
    x_std = np.asarray(stats["x_std"], dtype=np.float32)
    y_mean = float(stats["y_mean"])
    y_std = float(stats["y_std"])
    Xn = ((X - x_mean) / x_std).astype(np.float32)

    steps = int(ddim_steps)
    seq = torch.linspace(int(ddpm.T) - 1, 0, steps + 1).round().long().to(device)
    progress = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    all_errors = []
    all_final_pred = np.empty_like(y, dtype=np.float32)

    for start in range(0, len(Xn), int(batch_size)):
        end = min(start + int(batch_size), len(Xn))
        feat = torch.tensor(Xn[start:end], dtype=torch.float32, device=device)
        pred_sum = np.zeros((steps, end - start), dtype=np.float32)
        for avg_i in range(max(1, int(n_avg))):
            torch.manual_seed(int(seed) + start * 1009 + avg_i)
            x = torch.randn(end - start, device=device)
            for out_i in range(steps):
                t = int(seq[out_i].item())
                t_prev = int(seq[out_i + 1].item())
                tt = torch.full((end - start,), t, device=device, dtype=torch.long)
                eps = net(feat, x, tt)
                ab = ddpm.abar[t]
                ab_prev = ddpm.abar[t_prev]
                x0 = _x0_from_eps(x, eps, ab)
                pred_sum[out_i] += (x0.detach().cpu().numpy().astype(np.float32) * y_std + y_mean)
                x = torch.sqrt(ab_prev) * x0 + torch.sqrt(torch.clamp(1.0 - ab_prev, min=0.0)) * eps

        pred_mean = pred_sum / max(1, int(n_avg))
        errors = np.abs(pred_mean - y[start:end][None, :]).astype(np.float32)
        all_errors.append(errors)
        all_final_pred[start:end] = pred_mean[-1]
        print(f"[progress] batch {end:>5}/{len(Xn)}")

    err = np.concatenate(all_errors, axis=1)
    rows = []
    for i in range(err.shape[0]):
        vals = err[i]
        rows.append(
            {
                "inference_index": int(i),
                "denoise_t": int(seq[i].item()),
                "inference_progress": float(progress[i]),
                "mae_mean": float(np.mean(vals)),
                "mae_std": float(np.std(vals)),
                "mae_p10": float(np.percentile(vals, 10)),
                "mae_p50": float(np.percentile(vals, 50)),
                "mae_p90": float(np.percentile(vals, 90)),
                "n": int(vals.size),
            }
        )
    return rows, all_final_pred, err


def _align_features_to_stats(X: np.ndarray, stats: dict, label: str) -> tuple[np.ndarray, str]:
    expected = int(np.asarray(stats["x_mean"]).shape[0])
    actual = int(np.asarray(X).shape[1])
    if actual == expected:
        return X, "exact"
    if actual == expected + 1:
        print(
            f"[feature-align] {label}: current features have one extra column "
            f"({actual} vs checkpoint {expected}); dropping trailing column for old head compatibility"
        )
        return np.asarray(X, dtype=np.float32)[:, :expected], "dropped_trailing_extra_column"
    raise ValueError(
        f"{label}: feature dimension mismatch. Current code produced {actual}, "
        f"checkpoint expects {expected}."
    )


def plot_mae_progress(rows: list[dict], out: Path, title: str) -> None:
    x = np.asarray([r["inference_progress"] for r in rows], dtype=np.float64)
    mean = np.asarray([r["mae_mean"] for r in rows], dtype=np.float64)
    std = np.asarray([r["mae_std"] for r in rows], dtype=np.float64)
    p10 = np.asarray([r["mae_p10"] for r in rows], dtype=np.float64)
    p50 = np.asarray([r["mae_p50"] for r in rows], dtype=np.float64)
    p90 = np.asarray([r["mae_p90"] for r in rows], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, color=ORANGE, alpha=0.22, label="mean +/- std")
    ax.fill_between(x, p10, p90, color=ORANGE, alpha=0.10, label="p10-p90")
    ax.plot(x, mean, color=ORANGE, linewidth=2.1, label="mean MAE")
    ax.plot(x, p50, color="#2f2f2f", linewidth=1.0, alpha=0.75, label="median AE")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.set_xlabel("AoA DDPM inference progress (0 = pure noise, 1 = final x0 estimate)")
    ax.set_ylabel("AoA absolute error [deg]")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _corr(pred: np.ndarray, y: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(y) <= 1 or float(np.std(pred)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(pred, y)[0, 1])


def _metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float32).reshape(-1)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    err = pred - y
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "corr": _corr(pred, y),
        "true_mean": float(np.mean(y)),
        "true_std": float(np.std(y)),
        "pred_mean": float(np.mean(pred)),
        "pred_std": float(np.std(pred)),
        "n": int(len(y)),
    }


def evaluate_model_a(args, device: torch.device) -> dict:
    from model_a_newAE_kopie_new import aoa_head as aoa_a
    from model_a_newAE_kopie_new import model as model_a
    from model_a_newAE_kopie_new import pipeline as pipeline_a

    head_path = _resolve_model_a_head(args.model_a_head)
    data_dir = _resolve_data_dir(args.data_dir)
    pipeline_a.data_dir_a = data_dir
    model_a.DATA_DIR = str(data_dir)
    model_a.LOADING_AE = True

    prepared = pipeline_a.prepare_data_a()
    bae = model_a.build_ae()
    bae, _ae_stats, ae_loaded = model_a.train_or_load_ae(
        bae,
        prepared["all_airfoils_train_np"],
        prepared["all_airfoils_test_np"],
        device=str(device),
    )
    print(f"[model_a] AE loaded_from_checkpoint={ae_loaded}")
    z_init = model_a.encode_airfoils(bae, prepared["init_airfoils_test_np"], device=str(device))
    X = aoa_a.build_features(z_init, prepared["c_test_np"], prepared["alpha_init_test_np"])
    y = np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1)

    ck = torch.load(head_path, map_location=device, weights_only=False)
    X, feature_alignment = _align_features_to_stats(X, ck["stats"], "model_a")
    net = aoa_a.AoADiffusionHead(int(ck["in_dim"]), hidden=int(ck.get("hidden", 256))).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    ddpm = aoa_a.ScalarDDPM(T=int(ck.get("T", 100)), device=device)
    n_avg = int(args.n_avg or ck.get("n_avg", 8))
    ddim_steps = int(args.ddim_steps or ck.get("ddim_steps", 20))
    print(f"[model_a] test cases={len(y)} n_avg={n_avg} ddim_steps={ddim_steps}")
    rows, pred, _err = scalar_ddpm_progress_errors(
        net, ddpm, ck["stats"], X, y, device, args.batch_size, n_avg, ddim_steps, args.seed
    )

    out = Path(args.out) / "model_a_aoa_head"
    _write_csv(rows, out / "test_aoa_inference_mae_progress.csv")
    plot_mae_progress(rows, out / "test_aoa_inference_mae_progress.png", "Model A AoA head: alpha_final MAE over inference")
    sample_rows = [
        {
            "sample_index": int(i),
            "case_num": int(prepared["case_nums_test_np"][i]),
            "aoa_true": float(y[i]),
            "aoa_pred": float(pred[i]),
            "abs_error": float(abs(pred[i] - y[i])),
        }
        for i in range(len(y))
    ]
    _write_csv(sample_rows, out / "test_aoa_final_predictions.csv")
    summary = {
        "model": "model_a_newAE_kopie_new",
        "head_path": str(head_path),
        "target": "alpha_final",
        "data_dir": str(data_dir),
        "feature_alignment": feature_alignment,
        "n_avg": n_avg,
        "ddim_steps": ddim_steps,
        "final_step": rows[-1],
        "final_prediction_metrics": _metrics(pred, y),
    }
    _write_json(summary, out / "summary.json")
    return summary


def _cfg_from_best(best_path: Path, data_dir: Path, ae_checkpoint: Path):
    from gradient_diffusion_model.config import Config, config_from_checkpoint_dict

    if best_path.exists():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        cfg = config_from_checkpoint_dict(ck.get("config", {}) if isinstance(ck, dict) else {})
    else:
        cfg = Config(step=5)
    cfg.data_dir = str(data_dir)
    cfg.ae_checkpoint = str(ae_checkpoint)
    cfg.device = "cpu"
    return cfg


def _gradient_feature_cache_key(cfg) -> tuple:
    keys = [
        "data_dir",
        "ae_checkpoint",
        "step",
        "batch_size",
        "z_ae_mode",
        "normalize_z",
        "gradient_mode",
        "use_progress_condition",
    ]
    return tuple(getattr(cfg, k, None) for k in keys)


def _prepare_gradient_test_pairs(cfg, device: torch.device):
    from gradient_diffusion_model.dataset import load_raw_splits
    from gradient_diffusion_model.train import load_ae, prepare_split

    cfg.device = str(device)
    ae = load_ae(cfg, device)
    (_df_tr, _af_tr), (_df_va, _af_va), (df_te, af_te) = load_raw_splits(cfg.data_dir)
    return prepare_split(df_te, af_te, ae, cfg, device)


def _gradient_final_case_metrics(pred_delta: np.ndarray, pairs: dict) -> dict:
    case = np.asarray(pairs["case_nums_np"])
    slc = np.asarray(pairs["slice_curr_np"])
    a_current = np.asarray(pairs["alpha_current_np"], dtype=np.float64).reshape(-1)
    a_next = np.asarray(pairs["alpha_np"], dtype=np.float64).reshape(-1)
    pred_final = []
    true_final = []
    case_nums = []
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]
        idx = idx[np.argsort(slc[idx])]
        if idx.size == 0:
            continue
        first = int(idx[0])
        last = int(idx[-1])
        pred_final.append(float(a_current[first] + np.sum(pred_delta[idx])))
        true_final.append(float(a_next[last]))
        case_nums.append(int(cn))
    pred_final = np.asarray(pred_final, dtype=np.float32)
    true_final = np.asarray(true_final, dtype=np.float32)
    rows = [
        {
            "case_num": int(cn),
            "aoa_true_final": float(t),
            "aoa_pred_final": float(p),
            "abs_error": float(abs(p - t)),
        }
        for cn, p, t in zip(case_nums, pred_final, true_final)
    ]
    return {"metrics": _metrics(pred_final, true_final), "rows": rows}


def evaluate_gradient(args, device: torch.device) -> list[dict]:
    from gradient_diffusion_model import aoa as aoa_g

    data_dir = _resolve_data_dir(args.data_dir)
    ae_checkpoint = _resolve_ae_checkpoint(args.ae_checkpoint)
    head_paths = _resolve_gradient_heads(args.gradient_head, args.gradient_head_glob)
    if not head_paths:
        raise FileNotFoundError(
            f"No gradient AoA heads found. Checked --gradient-head={args.gradient_head} "
            f"and --gradient-head-glob={args.gradient_head_glob!r} relative to {THIS_DIR} and {STEP5_DIR}."
        )
    print(f"[gradient] heads={len(head_paths)}")

    cache = {}
    summaries = []
    for head_path in head_paths:
        label = _safe_label(head_path.parent, DATAEFF_OUT)
        best_path = head_path.parent / "best.pt"
        cfg = _cfg_from_best(best_path, data_dir, ae_checkpoint)
        key = _gradient_feature_cache_key(cfg)
        if key not in cache:
            print(f"[gradient] preparing test pairs for {label}")
            cache[key] = _prepare_gradient_test_pairs(cfg, device)
        pairs = cache[key]
        X, y = aoa_g._raw_features(pairs)

        ck = torch.load(head_path, map_location=device, weights_only=False)
        X, feature_alignment = _align_features_to_stats(X, ck["stats"], label)
        net = aoa_g.AoADiffusionHead(int(ck["in_dim"]), int(ck.get("hidden", 256)), 32).to(device)
        net.load_state_dict(ck["state_dict"])
        net.eval()
        ddpm = aoa_g._ScalarDDPM(int(ck.get("T", 100)), device)
        n_avg = int(args.n_avg or ck.get("n_avg", 8))
        ddim_steps = int(args.ddim_steps or ck.get("ddim_steps", 20))
        print(f"[gradient] {label}: test pairs={len(y)} n_avg={n_avg} ddim_steps={ddim_steps}")
        rows, pred_delta, _err = scalar_ddpm_progress_errors(
            net, ddpm, ck["stats"], X, y, device, args.batch_size, n_avg, ddim_steps, args.seed
        )

        out = Path(args.out) / "gradient_step5_aoa" / label
        _write_csv(rows, out / "test_aoa_delta_inference_mae_progress.csv")
        plot_mae_progress(
            rows,
            out / "test_aoa_delta_inference_mae_progress.png",
            f"Step5 AoA head: delta_alpha MAE over inference ({label})",
        )
        sample_rows = [
            {
                "sample_index": int(i),
                "case_num": int(pairs["case_nums_np"][i]),
                "slice_curr": int(pairs["slice_curr_np"][i]),
                "aoa_delta_true": float(y[i]),
                "aoa_delta_pred": float(pred_delta[i]),
                "abs_error": float(abs(pred_delta[i] - y[i])),
            }
            for i in range(len(y))
        ]
        _write_csv(sample_rows, out / "test_aoa_delta_predictions.csv")
        final_case = _gradient_final_case_metrics(pred_delta, pairs)
        _write_csv(final_case["rows"], out / "test_aoa_final_rollout_predictions.csv")
        summary = {
            "model": "gradient_diffusion_model_step5",
            "label": label,
            "head_path": str(head_path),
            "best_path": str(best_path) if best_path.exists() else None,
            "target": "delta_alpha per test trajectory pair",
            "data_dir": str(data_dir),
            "ae_checkpoint": str(ae_checkpoint),
            "feature_alignment": feature_alignment,
            "n_avg": n_avg,
            "ddim_steps": ddim_steps,
            "cfg": {
                name: getattr(cfg, name, None)
                for name in ["step", "gradient_mode", "use_progress_condition", "z_ae_mode", "normalize_z", "batch_size"]
            },
            "final_step_pair_delta": rows[-1],
            "final_prediction_pair_delta_metrics": _metrics(pred_delta, y),
            "final_rollout_case_metrics": final_case["metrics"],
        }
        _write_json(summary, out / "summary.json")
        summaries.append(summary)

    summary_rows = [
        {
            "label": s["label"],
            "head_path": s["head_path"],
            "n_pairs": s["final_prediction_pair_delta_metrics"]["n"],
            "pair_delta_mae": s["final_prediction_pair_delta_metrics"]["mae"],
            "pair_delta_rmse": s["final_prediction_pair_delta_metrics"]["rmse"],
            "pair_delta_corr": s["final_prediction_pair_delta_metrics"]["corr"],
            "n_cases": s["final_rollout_case_metrics"]["n"],
            "final_case_mae": s["final_rollout_case_metrics"]["mae"],
            "final_case_rmse": s["final_rollout_case_metrics"]["rmse"],
            "final_case_corr": s["final_rollout_case_metrics"]["corr"],
        }
        for s in summaries
    ]
    root_out = Path(args.out) / "gradient_step5_aoa"
    _write_csv(summary_rows, root_out / "all_gradient_aoa_heads_summary.csv")
    _write_json(summaries, root_out / "all_gradient_aoa_heads_summary.json")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=THIS_DIR / "outputs" / "aoa_inference_progress")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--ae-checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-avg", type=int, default=0, help="0 = use checkpoint n_avg")
    parser.add_argument("--ddim-steps", type=int, default=0, help="0 = use checkpoint ddim_steps")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--skip-model-a", action="store_true")
    parser.add_argument("--skip-gradient", action="store_true")
    parser.add_argument("--model-a-head", type=Path, default=None)
    parser.add_argument("--gradient-head", type=Path, default=None, help="Optional single Step5 aoa_head.pt")
    parser.add_argument("--gradient-head-glob", default="dataefficiency/outputs/gradient_ddpm*_n748/aoa_head.pt")
    args = parser.parse_args()

    device = _pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[device] {device}")
    summaries = {}
    if not args.skip_model_a:
        summaries["model_a"] = evaluate_model_a(args, device)
    if not args.skip_gradient:
        summaries["gradient_step5"] = evaluate_gradient(args, device)
    _write_json(summaries, Path(args.out) / "summary.json")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
