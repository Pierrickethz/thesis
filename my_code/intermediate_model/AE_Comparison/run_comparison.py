from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def resolve_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
REPO_ROOT = THIS_DIR.parents[2]

DATA_DIR = resolve_existing_path(
    Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data"),
    REPO_ROOT / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
    Path("/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"),
)
MODEL_A_DIR = resolve_existing_path(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/model_a_newAE_kopie_new"),
    INTERMEDIATE_DIR / "model_a_newAE_kopie_new",
)
SDF_CHANNELWISE_DIR = resolve_existing_path(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/other/sdf_trains/model_kandidat1_1_channelwise"),
    INTERMEDIATE_DIR / "other" / "sdf_trains" / "model_kandidat1_1_channelwise",
    INTERMEDIATE_DIR / "other" / "sdf_trains" / "model_kandidat1_1_channelwise_ddm_new",
)
SDF_BESTAE_DIR = resolve_existing_path(
    Path("/cluster/home/pdeboer/thesis/my_code/intermediate_model/other/sdf_trains/model_kandidat1_1_bestae"),
    INTERMEDIATE_DIR / "other" / "sdf_trains" / "model_kandidat1_1_bestae",
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def import_module_from_path(name: str, path: Path, extra_sys_path: Path | None = None):
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_train_airfoils(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    df_train, _df_test, _df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    airfoils_train, _airfoils_test, _airfoils_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    return df_train.reset_index(drop=True).copy(), np.asarray(airfoils_train, dtype=np.float32)


def select_case_samples(
    df: pd.DataFrame,
    airfoils: np.ndarray,
    n_cases: int,
    seed: int,
    offset_cases: int = 0,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    case_nums = np.asarray(sorted(df["case_num"].unique()), dtype=np.int64)
    if offset_cases:
        case_nums = case_nums[offset_cases:]
    if len(case_nums) < n_cases:
        raise ValueError(f"Need {n_cases} cases, only found {len(case_nums)} after offset {offset_cases}.")

    selected_cases = case_nums[:n_cases].copy()
    phase_cycle = [0.0, 0.25, 0.5, 0.75, 1.0]
    rows: list[int] = []
    meta: list[dict[str, Any]] = []
    for local_i, case_num in enumerate(selected_cases):
        group = df.loc[df["case_num"] == case_num].sort_values("slice_num")
        if group.empty:
            continue
        phase = phase_cycle[local_i % len(phase_cycle)]
        group_pos = int(round(phase * (len(group) - 1)))
        # Jitter every few cases so the 200 examples are not five repeated slice positions.
        if len(group) > 2 and local_i > 0 and local_i % 7 == 0:
            group_pos = int(rng.integers(0, len(group)))
        row_idx = int(group.index[group_pos])
        rows.append(row_idx)
        row = df.loc[row_idx]
        meta.append(
            {
                "sample_id": len(meta),
                "row_idx": row_idx,
                "case_num": int(case_num),
                "slice_num": int(row.get("slice_num", -1)),
                "initial": int(row.get("initial", 0)),
                "final": int(row.get("final", 0)),
            }
        )

    return np.asarray(airfoils[rows], dtype=np.float32), meta


def build_sdf_spec(SDF, airfoils: np.ndarray, h: int, w: int, clamp: float, pad_x: float, pad_y: float):
    arr = np.asarray(airfoils, dtype=np.float32)
    xmin = float(arr[:, 0, :].min())
    xmax = float(arr[:, 0, :].max())
    ymin = float(arr[:, 1, :].min())
    ymax = float(arr[:, 1, :].max())
    px = pad_x * (xmax - xmin + 1e-9)
    py = pad_y * (ymax - ymin + 1e-9)
    return SDF.SDFGridSpec(
        H=h,
        W=w,
        x_min=xmin - px,
        x_max=xmax + px,
        y_min=ymin - py,
        y_max=ymax + py,
        clamp=clamp,
    )


def resample_curve_xy(points_xy: np.ndarray, n_points: int = 256) -> np.ndarray | None:
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if points_xy.ndim != 2 or points_xy.shape[0] != 2 or points_xy.shape[1] < 2:
        return None
    diffs = np.diff(points_xy, axis=1)
    seg_lengths = np.sqrt((diffs**2).sum(axis=0))
    arc = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = float(arc[-1])
    if total <= 1e-12:
        return None
    target_arc = np.linspace(0.0, total, n_points, dtype=np.float32)
    return np.stack(
        [np.interp(target_arc, arc, points_xy[0]), np.interp(target_arc, arc, points_xy[1])],
        axis=0,
    ).astype(np.float32)


def xy_roundtrip_mse(original_xy: np.ndarray, recon_xy: np.ndarray | None, n_points: int = 256) -> float:
    if recon_xy is None:
        return float("nan")
    orig = resample_curve_xy(original_xy, n_points=n_points)
    recon = resample_curve_xy(recon_xy, n_points=n_points)
    if orig is None or recon is None:
        return float("nan")
    return float(np.mean((recon - orig) ** 2))


def normalize_for_plot(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 3:
        # Latent channels stacked vertically.
        arr = np.concatenate([arr[c] for c in range(arr.shape[0])], axis=0)
    elif arr.ndim == 1:
        arr = arr[None, :]
    vmax = float(np.nanpercentile(np.abs(arr), 98))
    if not np.isfinite(vmax) or vmax <= 1e-12:
        vmax = 1.0
    return np.clip(arr, -vmax, vmax)


def plot_model_roundtrip(
    model_name: str,
    xy: np.ndarray,
    latents: np.ndarray,
    recon_xy: list[np.ndarray | None],
    metadata: list[dict[str, Any]],
    out_path: Path,
    n_plot: int,
) -> None:
    n = min(n_plot, len(xy))
    fig, axes = plt.subplots(n, 3, figsize=(12, 3.0 * n), squeeze=False)
    for row in range(n):
        original = xy[row]
        recon = recon_xy[row]
        latent_img = normalize_for_plot(latents[row])

        ax = axes[row, 0]
        ax.plot(original[0], original[1], color="black", lw=1.5)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        m = metadata[row]
        ax.set_title(f"xy\ncase {m['case_num']} s{m['slice_num']}", fontsize=10)

        ax = axes[row, 1]
        ax.imshow(latent_img, aspect="auto", cmap="viridis")
        ax.axis("off")
        ax.set_title("latent representation", fontsize=10)

        ax = axes[row, 2]
        if recon is not None:
            ax.plot(recon[0], recon[1], color="#8a5bd3", lw=1.5)
        else:
            ax.text(0.5, 0.5, "no contour", ha="center", va="center", transform=ax.transAxes)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.set_title("xy reconstruction", fontsize=10)

    fig.suptitle(model_name, fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def evaluate_bezier(model_a_dir: Path, xy_eval: np.ndarray, device: str, batch_size: int, checkpoint_path: Path):
    model_a = import_module_from_path("ae_comparison_model_a", model_a_dir / "model.py", extra_sys_path=model_a_dir)
    ae = model_a.build_ae().to(device)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Bezier AE checkpoint not found: {checkpoint_path}. "
            "Run model_a_newAE_kopie_new first or pass --bezier-checkpoint."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    ae.load_state_dict(state_dict)
    ae.eval()

    latents = []
    recon = []
    with torch.no_grad():
        try:
            ae.change_auto_batch(True)
        except Exception:
            pass
        for start in range(0, len(xy_eval), batch_size):
            batch_np = xy_eval[start : start + batch_size]
            x = torch.from_numpy(model_a.normalize_xy(batch_np)).to(device)
            z = ae.encode(x, return_z=True, normalize_output=False)
            y, _pv, _intvls = ae.decode_z(z)
            latents.append(z.detach().cpu().numpy().astype(np.float32))
            recon.extend([arr for arr in y.detach().cpu().numpy().astype(np.float32)])
    return np.concatenate(latents, axis=0), recon


def train_or_load_sdf_model(
    model_name: str,
    sdf_dir: Path,
    xy_train: np.ndarray,
    xy_val: np.ndarray,
    xy_eval: np.ndarray,
    out_dir: Path,
    device: str,
    epochs: int,
    batch_size: int,
    force_retrain: bool,
):
    sdf_py = sdf_dir / "components" / "SDF.py"
    if not sdf_py.exists():
        sdf_py = sdf_dir / "SDF.py"
    if not sdf_py.exists():
        raise FileNotFoundError(f"Could not find SDF.py for {model_name} in {sdf_dir}")

    SDF = import_module_from_path(f"ae_comparison_sdf_{model_name}", sdf_py, extra_sys_path=sdf_py.parent.parent)
    h, w = 64, 64
    latent_h, latent_w, latent_c = 16, 16, 4
    channels = (16, 32, 64)
    clamp, pad_x, pad_y = 0.10, 0.05, 0.10

    spec = build_sdf_spec(SDF, np.concatenate([xy_train, xy_val, xy_eval], axis=0), h, w, clamp, pad_x, pad_y)
    train_sdf = SDF.batch_airfoils_to_sdf(xy_train, spec, verbose=False)
    val_sdf = SDF.batch_airfoils_to_sdf(xy_val, spec, verbose=False)
    eval_sdf = SDF.batch_airfoils_to_sdf(xy_eval, spec, verbose=False)

    model = SDF.SpatialSDFAutoencoder(
        H=h,
        W=w,
        latent_channels=latent_c,
        latent_h=latent_h,
        latent_w=latent_w,
        channels=channels,
    ).to(device)

    checkpoint_path = out_dir / "checkpoints" / f"{model_name}_sdf_ae.pt"
    history_path = out_dir / "checkpoints" / f"{model_name}_sdf_ae_history.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if checkpoint_path.exists() and not force_retrain:
        print(f"[{model_name}] loading existing comparison checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
        history = json.loads(history_path.read_text()) if history_path.exists() else {}
    else:
        print(f"[{model_name}] training SDF AE on {len(xy_train)} samples for {epochs} epochs")
        model, history, _ = SDF.SpatialSDFAutoencoder.train_model(
            model=model,
            sdf_train_np=train_sdf,
            sdf_val_np=val_sdf,
            epochs=epochs,
            batch_size=batch_size,
            lr=1e-3,
            device=device,
            grad_clip=1.0,
            verbose_every=max(1, min(25, epochs // 10)),
            near_zero_threshold=0.010,
            near_zero_weight=0.0,
        )
        torch.save(model.state_dict(), checkpoint_path)
        history_path.write_text(json.dumps(history, indent=2))

    model.eval()
    latents = []
    recon_sdf_batches = []
    with torch.no_grad():
        for start in range(0, len(eval_sdf), batch_size):
            x = torch.from_numpy(np.asarray(eval_sdf[start : start + batch_size], dtype=np.float32)).to(device)
            z = model.encode_sdf(x)
            y, _pv, _intvls = model.decode_z(z)
            latents.append(z.detach().cpu().numpy().astype(np.float32))
            recon_sdf_batches.append(y.detach().cpu().numpy().astype(np.float32))
    latent_np = np.concatenate(latents, axis=0)
    recon_sdf = np.concatenate(recon_sdf_batches, axis=0)
    recon_xy = [
        SDF.sdf_to_airfoil_points_xy(sdf, spec=spec, level=0.0, min_points=10, upsample_factor=8)
        for sdf in recon_sdf
    ]

    return latent_np, recon_xy, history


def summarize_model(name: str, xy_eval: np.ndarray, recon_xy: list[np.ndarray | None]) -> tuple[dict[str, Any], list[float]]:
    mses = [xy_roundtrip_mse(xy_eval[i], recon_xy[i]) for i in range(len(xy_eval))]
    valid = np.asarray([np.isfinite(v) for v in mses], dtype=bool)
    values = np.asarray([v for v in mses if np.isfinite(v)], dtype=np.float64)
    summary = {
        "model": name,
        "n_eval_samples": int(len(mses)),
        "valid_reconstructions": int(valid.sum()),
        "valid_reconstruction_rate": float(valid.mean()) if len(valid) else 0.0,
        "average_AE_reconstruction_xy_mse": float(values.mean()) if len(values) else None,
        "median_AE_reconstruction_xy_mse": float(np.median(values)) if len(values) else None,
        "std_AE_reconstruction_xy_mse": float(values.std()) if len(values) else None,
    }
    return summary, mses


def write_per_sample_csv(path: Path, metadata: list[dict[str, Any]], per_model_mses: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(metadata[0].keys()) + [f"{name}_xy_mse" for name in per_model_mses]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(metadata):
            out = dict(row)
            for name, values in per_model_mses.items():
                val = values[i]
                out[f"{name}_xy_mse"] = "" if not np.isfinite(val) else f"{val:.12e}"
            writer.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Bezier and SDF AE xy->latent->xy roundtrips.")
    parser.add_argument("--n-train-cases", type=int, default=200)
    parser.add_argument("--n-val-cases", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-plot", type=int, default=8)
    parser.add_argument("--force-retrain-sdf", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "outputs")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-a-dir", type=Path, default=MODEL_A_DIR)
    parser.add_argument("--sdf-channelwise-dir", type=Path, default=SDF_CHANNELWISE_DIR)
    parser.add_argument("--sdf-bestae-dir", type=Path, default=SDF_BESTAE_DIR)
    parser.add_argument(
        "--bezier-checkpoint",
        type=Path,
        default=MODEL_A_DIR / "checkpoint_ae" / "ae_state_dict.pt",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    out_dir = args.out_dir
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    df_train, airfoils_train = load_train_airfoils(args.data_dir)
    xy_train, train_meta = select_case_samples(df_train, airfoils_train, args.n_train_cases, args.seed, offset_cases=0)
    xy_val, _val_meta = select_case_samples(
        df_train,
        airfoils_train,
        args.n_val_cases,
        args.seed + 1,
        offset_cases=args.n_train_cases,
    )
    xy_eval = xy_train
    eval_meta = train_meta

    (out_dir / "selected_samples.json").write_text(json.dumps(eval_meta, indent=2))

    results: dict[str, Any] = {
        "config": {
            "n_train_cases": args.n_train_cases,
            "n_val_cases": args.n_val_cases,
            "epochs": args.epochs,
            "seed": args.seed,
            "device": device,
            "data_dir": str(args.data_dir),
            "model_a_dir": str(args.model_a_dir),
            "sdf_channelwise_dir": str(args.sdf_channelwise_dir),
            "sdf_bestae_dir": str(args.sdf_bestae_dir),
            "bezier_checkpoint": str(args.bezier_checkpoint),
        },
        "models": {},
    }
    per_model_mses: dict[str, list[float]] = {}

    model_outputs = []
    print("[bezier_cp128] evaluating existing checkpoint")
    z_bezier, recon_bezier = evaluate_bezier(
        args.model_a_dir,
        xy_eval,
        device=device,
        batch_size=args.batch_size,
        checkpoint_path=args.bezier_checkpoint,
    )
    summary, mses = summarize_model("bezier_cp128_model_a_newAE_kopie_new", xy_eval, recon_bezier)
    results["models"]["bezier_cp128_model_a_newAE_kopie_new"] = summary
    per_model_mses["bezier_cp128"] = mses
    model_outputs.append(("bezier_cp128", z_bezier, recon_bezier))

    for name, sdf_dir in [
        ("sdf_channelwise", args.sdf_channelwise_dir),
        ("sdf_bestae", args.sdf_bestae_dir),
    ]:
        z_sdf, recon_sdf, history = train_or_load_sdf_model(
            name,
            sdf_dir,
            xy_train,
            xy_val,
            xy_eval,
            out_dir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            force_retrain=args.force_retrain_sdf,
        )
        summary, mses = summarize_model(name, xy_eval, recon_sdf)
        summary["train_history_last"] = {
            key: (float(value[-1]) if isinstance(value, list) and value else None)
            for key, value in history.items()
        }
        results["models"][name] = summary
        per_model_mses[name] = mses
        model_outputs.append((name, z_sdf, recon_sdf))

    metrics_path = out_dir / "metrics" / "ae_reconstruction_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    write_per_sample_csv(out_dir / "metrics" / "ae_reconstruction_per_sample.csv", eval_meta, per_model_mses)

    for name, z, recon in model_outputs:
        plot_model_roundtrip(
            name,
            xy_eval,
            z,
            recon,
            eval_meta,
            out_dir / "plots" / f"{name}_xy_latent_xy.png",
            n_plot=args.n_plot,
        )

    print(f"saved metrics: {metrics_path}")
    for name, summary in results["models"].items():
        print(
            f"{name}: average_AE_reconstruction_xy_mse="
            f"{summary['average_AE_reconstruction_xy_mse']} valid={summary['valid_reconstruction_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
