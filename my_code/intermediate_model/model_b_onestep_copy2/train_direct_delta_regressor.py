"""
Direct delta_z regressor for Model B one-step diagnostics.

This is the controlled counter-test to the DDM transition model:

    z_curr, z_prev, c_current -> z_next - z_curr

It uses the same step=5, pair_stride=1 overlapping pairs as the DDM setup and
writes comparable per-pair and per-step metrics. The goal is diagnostic: if a
plain deterministic predictor beats the diffusion x0 predictor on direction
and magnitude, then diffusion/noise is likely hurting this small-delta task.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import pipeline
from metrics import airfoil_statistics


SEED = int(os.environ.get("MODEL_B_DIRECT_SEED", "42"))
DEVICE = os.environ.get("MODEL_B_DIRECT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = int(os.environ.get("MODEL_B_DIRECT_EPOCHS", "200"))
BATCH_SIZE = int(os.environ.get("MODEL_B_DIRECT_BATCH", "128"))
LR = float(os.environ.get("MODEL_B_DIRECT_LR", "3e-4"))
WEIGHT_DECAY = float(os.environ.get("MODEL_B_DIRECT_WEIGHT_DECAY", "1e-4"))
HIDDEN = int(os.environ.get("MODEL_B_DIRECT_HIDDEN", "512"))
DEPTH = int(os.environ.get("MODEL_B_DIRECT_DEPTH", "3"))
DROPOUT = float(os.environ.get("MODEL_B_DIRECT_DROPOUT", "0.05"))
TARGET_NORM = os.environ.get("MODEL_B_DIRECT_TARGET_NORM", "zscore").strip().lower()
FEATURE_MODE = os.environ.get("MODEL_B_DIRECT_FEATURE_MODE", "zcurr_zprevdelta_c_alpha").strip().lower()
GEOM_MODE = os.environ.get("MODEL_B_DIRECT_GEOM_MODE", "none").strip().lower()
RUN_TAG = os.environ.get("MODEL_B_DIRECT_RUN_TAG", "").strip()
OUT_ROOT = Path(__file__).resolve().parent / "outputs" / "frac100" / "metrics" / "direct_delta_regressor"
OUT_DIR = OUT_ROOT / RUN_TAG if RUN_TAG else OUT_ROOT
CSV_DIR = OUT_DIR / "csv"

if TARGET_NORM not in {"zscore", "global"}:
    raise ValueError("MODEL_B_DIRECT_TARGET_NORM must be 'zscore' or 'global'.")
if GEOM_MODE not in {"none", "current", "next", "current_next", "delta_next_current"}:
    raise ValueError(
        "MODEL_B_DIRECT_GEOM_MODE must be one of: none, current, next, current_next, delta_next_current."
    )
if FEATURE_MODE not in {
    "c_alpha",
    "zcurr_alpha",
    "zcurr_c_alpha",
    "zcurr_zprevdelta_alpha",
    "zcurr_zprevdelta_c_alpha",
    "zcurr_zprevabs_alpha",
    "zcurr_zprevabs_c_alpha",
}:
    raise ValueError(
        "MODEL_B_DIRECT_FEATURE_MODE must be one of: "
        "c_alpha, zcurr_alpha, zcurr_c_alpha, zcurr_zprevdelta_alpha, "
        "zcurr_zprevdelta_c_alpha, zcurr_zprevabs_alpha, zcurr_zprevabs_c_alpha."
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


class DirectDeltaMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        dim = in_dim
        for _ in range(max(int(depth), 1)):
            layers.extend(
                [
                    nn.Linear(dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            dim = hidden
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_features(split: dict, max_slice: int) -> np.ndarray:
    z_curr = np.asarray(split["z_curr"], dtype=np.float32)
    z_prev = np.asarray(split["z_prev"], dtype=np.float32)
    c_input = model.build_condition_inputs(
        split["c_curr"],
        split["c_next"],
        split["slice_curr"],
        split["slice_next"],
        max_slice,
        step_compressions_np=split.get("step_compressions"),
        current_airfoils_np=split.get("x_curr"),
    ).astype(np.float32)
    alpha_curr = np.asarray(split["alpha_curr"], dtype=np.float32).reshape(len(z_curr), 1)
    parts = []
    if FEATURE_MODE.startswith("zcurr"):
        parts.append(z_curr.reshape(len(z_curr), -1))
    if "zprevdelta" in FEATURE_MODE:
        parts.append((z_curr - z_prev).reshape(len(z_curr), -1))
    elif "zprevabs" in FEATURE_MODE:
        parts.append(z_prev.reshape(len(z_curr), -1))
    if "_c_" in FEATURE_MODE or FEATURE_MODE.startswith("c_"):
        parts.append(c_input)
    geom = split.get("direct_geom_features")
    if geom is not None:
        parts.append(np.asarray(geom, dtype=np.float32))
    parts.append(alpha_curr)
    return np.concatenate(parts, axis=1).astype(np.float32)


GEOM_STAT_KEYS = (
    "max_thickness",
    "mean_thickness",
    "x_max_thickness",
    "max_camber_abs",
    "mean_camber",
    "x_max_camber_abs",
    "le_thickness_mean",
    "le_thickness_max",
    "le_camber_mean",
)


def _airfoil_stats_matrix(xy_batch: np.ndarray) -> np.ndarray:
    rows = []
    for xy in np.asarray(xy_batch, dtype=np.float32):
        stats = airfoil_statistics(xy)
        if stats is None:
            rows.append([np.nan] * len(GEOM_STAT_KEYS))
        else:
            rows.append([float(stats.get(key, np.nan)) for key in GEOM_STAT_KEYS])
    return np.asarray(rows, dtype=np.float32)


def make_raw_geometry_features(split: dict) -> np.ndarray:
    if GEOM_MODE == "none":
        return np.zeros((len(split["z_curr"]), 0), dtype=np.float32)
    curr = _airfoil_stats_matrix(split["x_curr"])
    nxt = _airfoil_stats_matrix(split["x_next"])
    if GEOM_MODE == "current":
        return curr
    if GEOM_MODE == "next":
        return nxt
    if GEOM_MODE == "current_next":
        return np.concatenate([curr, nxt], axis=1).astype(np.float32)
    if GEOM_MODE == "delta_next_current":
        return (nxt - curr).astype(np.float32)
    raise AssertionError(f"Unhandled GEOM_MODE={GEOM_MODE}")


def fit_geometry_norm(train_geom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if train_geom.shape[1] == 0:
        return np.zeros((1, 0), dtype=np.float32), np.ones((1, 0), dtype=np.float32)
    mean = np.nanmean(train_geom, axis=0, keepdims=True).astype(np.float32)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    filled = np.where(np.isfinite(train_geom), train_geom, mean)
    std = filled.std(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)
    return mean, std


def normalize_geometry(raw_geom: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if raw_geom.shape[1] == 0:
        return raw_geom.astype(np.float32)
    filled = np.where(np.isfinite(raw_geom), raw_geom, mean)
    return ((filled - mean) / std).astype(np.float32)


def make_targets(split: dict) -> np.ndarray:
    z_curr = np.asarray(split["z_curr"], dtype=np.float32)
    z_next = np.asarray(split["z_next"], dtype=np.float32)
    return (z_next - z_curr).reshape(len(z_curr), -1).astype(np.float32)


def fit_feature_norm(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True).astype(np.float32)
    std = x_train.std(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)
    return mean, std


def fit_target_norm(y_train: np.ndarray) -> dict:
    if TARGET_NORM == "global":
        scale = np.float32(max(float(y_train.std()), 1e-6))
        return {"mode": TARGET_NORM, "mean": np.zeros((1, y_train.shape[1]), dtype=np.float32), "std": np.full((1, y_train.shape[1]), scale, dtype=np.float32)}
    mean = y_train.mean(axis=0, keepdims=True).astype(np.float32)
    std = y_train.std(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(std, 1e-6).astype(np.float32)
    return {"mode": TARGET_NORM, "mean": mean, "std": std}


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def denormalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x * std + mean).astype(np.float32)


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=False)


def safe_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)


def evaluate(
    net: nn.Module,
    x_norm: np.ndarray,
    y_true_raw: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    split: dict,
    name: str,
) -> tuple[pd.DataFrame, dict]:
    net.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in make_loader(x_norm, np.zeros_like(y_true_raw, dtype=np.float32), shuffle=False):
            pred = net(xb.to(DEVICE).float()).cpu().numpy()
            preds.append(pred)
    y_pred_raw = denormalize(np.concatenate(preds, axis=0), y_mean, y_std)

    z_curr_flat = np.asarray(split["z_curr"], dtype=np.float32).reshape(len(y_true_raw), -1)
    z_next_flat = np.asarray(split["z_next"], dtype=np.float32).reshape(len(y_true_raw), -1)
    z_pred_next = z_curr_flat + y_pred_raw

    true_norm = np.linalg.norm(y_true_raw, axis=1)
    pred_norm = np.linalg.norm(y_pred_raw, axis=1)
    delta_cos = safe_cos(y_true_raw, y_pred_raw)
    ratio = pred_norm / np.maximum(true_norm, 1e-8)
    latent_mse = np.mean((z_pred_next - z_next_flat) ** 2, axis=1)
    curr_latent_mse = np.mean((z_curr_flat - z_next_flat) ** 2, axis=1)
    closer_latent = latent_mse < curr_latent_mse

    rows = pd.DataFrame(
        {
            "split": name,
            "case_num": np.asarray(split.get("case_nums", np.arange(len(y_true_raw))), dtype=np.int64),
            "step_curr": np.asarray(split["slice_curr"], dtype=np.int64),
            "step_next": np.asarray(split["slice_next"], dtype=np.int64),
            "phase_bin": np.clip((4.0 * np.asarray(split["c_curr"], dtype=np.float32)[:, model.CONDITION_COLUMN_NAMES_FULL.index("progress")]).astype(np.int64), 0, 3),
            "true_delta_norm_l2": true_norm,
            "pred_delta_norm_l2": pred_norm,
            "delta_raw_l2_ratio": ratio,
            "delta_cosine": delta_cos,
            "latent_mse": latent_mse,
            "curr_latent_mse": curr_latent_mse,
            "latent_closer": closer_latent.astype(np.float32),
        }
    )
    summary = summarize_rows(rows, prefix=name)
    return rows, summary


def summarize_rows(df: pd.DataFrame, prefix: str) -> dict:
    cos = pd.to_numeric(df["delta_cosine"], errors="coerce")
    ratio = pd.to_numeric(df["delta_raw_l2_ratio"], errors="coerce")
    if "latent_closer" in df.columns:
        latent_closer = pd.to_numeric(df["latent_closer"], errors="coerce")
    elif "latent_closer_frac" in df.columns:
        latent_closer = pd.to_numeric(df["latent_closer_frac"], errors="coerce")
    elif "latent_mse" in df.columns and "latent_baseline_mse" in df.columns:
        latent_mse = pd.to_numeric(df["latent_mse"], errors="coerce")
        baseline_mse = pd.to_numeric(df["latent_baseline_mse"], errors="coerce")
        latent_closer = (latent_mse < baseline_mse).astype(float)
    elif "latent_mse" in df.columns and "curr_latent_mse" in df.columns:
        latent_mse = pd.to_numeric(df["latent_mse"], errors="coerce")
        baseline_mse = pd.to_numeric(df["curr_latent_mse"], errors="coerce")
        latent_closer = (latent_mse < baseline_mse).astype(float)
    else:
        latent_closer = pd.Series(np.nan, index=df.index, dtype=np.float64)
    return {
        "split": prefix,
        "n": int(len(df)),
        "delta_cosine_mean": float(cos.mean()),
        "delta_cosine_median": float(cos.median()),
        "wrong_direction_frac": float((cos < 0.0).mean()),
        "weak_direction_frac": float((cos < 0.3).mean()),
        "delta_raw_l2_ratio_median": float(ratio.median()),
        "delta_raw_l2_ratio_filtered_mean": float(ratio[(ratio > 0.05) & (ratio < 20.0)].mean()),
        "latent_mse_mean": float(pd.to_numeric(df["latent_mse"], errors="coerce").mean()),
        "latent_closer_frac": float(latent_closer.mean()),
    }


def group_summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in df.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        record = {name: key for name, key in zip(by, keys)}
        record.update(summarize_rows(sub, prefix="group"))
        record.pop("split", None)
        rows.append(record)
    return pd.DataFrame(rows)


def load_ddm_comparison() -> dict:
    path = Path(__file__).resolve().parent / "outputs" / "frac100" / "metrics" / "csv" / "overlapping_one_step_all_pair_metrics.csv"
    if not path.exists():
        return {"available": False, "path": str(path)}
    df = pd.read_csv(path)
    return {
        "available": True,
        "path": str(path),
        "overall": summarize_rows(df, prefix="ddm_test"),
        "by_step_csv": str(path.with_name("overlapping_step_curr_metrics.csv")),
    }


def train() -> None:
    set_seed(SEED)
    ensure_dir(CSV_DIR)
    model.LOADING_AE = True
    model.LOADING_DDM = False

    print("Direct delta_z regressor")
    print(f"  step_compression={model.STEP_COMPRESSION}, pair_stride={model.TRAJECTORY_PAIR_STRIDE}")
    print(f"  feature_mode={FEATURE_MODE}, geom_mode={GEOM_MODE}, target_norm={TARGET_NORM}, device={DEVICE}")

    prepared = pipeline.prepare_data_b(step=model.STEP_COMPRESSION, pair_stride=model.TRAJECTORY_PAIR_STRIDE)
    bae_model = model.build_ae(DEVICE)
    bae_model.eval()

    splits = {
        "train": model.build_latent_split(bae_model, prepared["train_trajectory"], DEVICE),
        "val": model.build_latent_split(bae_model, prepared["val_trajectory"], DEVICE),
        "test": model.build_latent_split(bae_model, prepared["test_trajectory"], DEVICE),
    }
    max_slice = int(
        max(
            max(np.max(s["slice_curr"]) for s in splits.values()),
            max(np.max(s["slice_next"]) for s in splits.values()),
        )
    )

    condition_mean, condition_std = model.compute_condition_normalization(
        splits["train"]["c_curr"], splits["train"]["c_next"]
    )
    model.set_condition_norm_stats(condition_mean, condition_std)
    geom_feature_mean, geom_feature_std = model.compute_geometry_feature_normalization(
        splits["train"]["x_curr"]
    )
    model.set_geometry_feature_norm_stats(geom_feature_mean, geom_feature_std)
    raw_geom = {name: make_raw_geometry_features(split) for name, split in splits.items()}
    direct_geom_mean, direct_geom_std = fit_geometry_norm(raw_geom["train"])
    for name, split in splits.items():
        split["direct_geom_features"] = normalize_geometry(raw_geom[name], direct_geom_mean, direct_geom_std)

    x_raw = {name: make_features(split, max_slice) for name, split in splits.items()}
    y_raw = {name: make_targets(split) for name, split in splits.items()}
    x_mean, x_std = fit_feature_norm(x_raw["train"])
    y_norm = fit_target_norm(y_raw["train"])
    x = {name: normalize(arr, x_mean, x_std) for name, arr in x_raw.items()}
    y = {name: normalize(arr, y_norm["mean"], y_norm["std"]) for name, arr in y_raw.items()}

    net = DirectDeltaMLP(
        in_dim=x["train"].shape[1],
        out_dim=y["train"].shape[1],
        hidden=HIDDEN,
        depth=DEPTH,
        dropout=DROPOUT,
    ).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    train_loader = make_loader(x["train"], y["train"], shuffle=True)
    val_loader = make_loader(x["val"], y["val"], shuffle=False)
    history = []
    best_val = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        net.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(DEVICE).float()
            yb = yb.to(DEVICE).float()
            pred = net(xb)
            loss = F.huber_loss(pred, yb, delta=0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))

        net.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = net(xb.to(DEVICE).float())
                loss = F.huber_loss(pred, yb.to(DEVICE).float(), delta=0.5)
                val_losses.append(float(loss.detach().cpu()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch == 1 or epoch % 25 == 0 or epoch == EPOCHS:
            print(f"DIRECT[{epoch}] train={train_loss:.4e}, val={val_loss:.4e}")

    if best_state is not None:
        net.load_state_dict(best_state)

    all_summaries = {}
    for split_name in ["train", "val", "test"]:
        rows, summary = evaluate(net, x[split_name], y_raw[split_name], y_norm["mean"], y_norm["std"], splits[split_name], split_name)
        rows.to_csv(CSV_DIR / f"{split_name}_pair_metrics.csv", index=False)
        group_summary(rows, ["step_curr", "step_next"]).to_csv(CSV_DIR / f"{split_name}_by_step.csv", index=False)
        group_summary(rows.assign(parity=rows["step_curr"] % 2), ["parity"]).to_csv(CSV_DIR / f"{split_name}_by_parity.csv", index=False)
        group_summary(rows, ["phase_bin"]).to_csv(CSV_DIR / f"{split_name}_by_phase.csv", index=False)
        all_summaries[split_name] = summary

    pd.DataFrame(history).to_csv(CSV_DIR / "training_history.csv", index=False)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "config": {
                "feature_mode": FEATURE_MODE,
                "geom_mode": GEOM_MODE,
                "target_norm": TARGET_NORM,
                "hidden": HIDDEN,
                "depth": DEPTH,
                "dropout": DROPOUT,
                "input_dim": int(x["train"].shape[1]),
                "output_dim": int(y["train"].shape[1]),
                "run_tag": RUN_TAG,
                "step_compression": int(model.STEP_COMPRESSION),
                "pair_stride": int(model.TRAJECTORY_PAIR_STRIDE),
            },
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_norm["mean"],
            "y_std": y_norm["std"],
        },
        OUT_DIR / "direct_delta_regressor_state.pt",
    )

    ddm_comparison = load_ddm_comparison()
    summary = {
        "config": {
            "seed": SEED,
            "device": DEVICE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "hidden": HIDDEN,
            "depth": DEPTH,
            "dropout": DROPOUT,
            "feature_mode": FEATURE_MODE,
            "geom_mode": GEOM_MODE,
            "run_tag": RUN_TAG,
            "target_norm": TARGET_NORM,
            "step_compression": int(model.STEP_COMPRESSION),
            "pair_stride": int(model.TRAJECTORY_PAIR_STRIDE),
        },
        "direct_delta": all_summaries,
        "ddm_existing_comparison": ddm_comparison,
        "outputs": {
            "csv_dir": str(CSV_DIR),
            "state": str(OUT_DIR / "direct_delta_regressor_state.pt"),
            "summary_json": str(OUT_DIR / "summary.json"),
            "summary_md": str(OUT_DIR / "summary.md"),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_summary(summary)
    print(f"Direct delta summary: {OUT_DIR / 'summary.md'}")


def summarize_existing_outputs() -> None:
    ensure_dir(OUT_DIR)
    required = {
        "train": CSV_DIR / "train_pair_metrics.csv",
        "val": CSV_DIR / "val_pair_metrics.csv",
        "test": CSV_DIR / "test_pair_metrics.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot run MODEL_B_DIRECT_SUMMARY_ONLY=1 because metrics are missing: "
            + ", ".join(missing)
        )

    all_summaries = {}
    for split_name, path in required.items():
        all_summaries[split_name] = summarize_rows(pd.read_csv(path), prefix=split_name)

    summary = {
        "config": {
            "seed": SEED,
            "device": DEVICE,
            "epochs": "summary_only",
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "hidden": HIDDEN,
            "depth": DEPTH,
            "dropout": DROPOUT,
            "feature_mode": FEATURE_MODE,
            "geom_mode": GEOM_MODE,
            "run_tag": RUN_TAG,
            "target_norm": TARGET_NORM,
            "step_compression": int(model.STEP_COMPRESSION),
            "pair_stride": int(model.TRAJECTORY_PAIR_STRIDE),
        },
        "direct_delta": all_summaries,
        "ddm_existing_comparison": load_ddm_comparison(),
        "outputs": {
            "csv_dir": str(CSV_DIR),
            "state": str(OUT_DIR / "direct_delta_regressor_state.pt"),
            "summary_json": str(OUT_DIR / "summary.json"),
            "summary_md": str(OUT_DIR / "summary.md"),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    write_markdown_summary(summary)
    print(f"Direct delta summary regenerated: {OUT_DIR / 'summary.md'}")


def write_markdown_summary(summary: dict) -> None:
    test = summary["direct_delta"]["test"]
    ddm = summary["ddm_existing_comparison"]
    lines = [
        "# Direct Delta Regressor Diagnostic",
        "",
        f"- step_compression: {summary['config']['step_compression']}",
        f"- pair_stride: {summary['config']['pair_stride']}",
        f"- feature_mode: `{summary['config']['feature_mode']}`",
        f"- geom_mode: `{summary['config'].get('geom_mode', 'none')}`",
        f"- target_norm: `{summary['config']['target_norm']}`",
        f"- epochs: {summary['config']['epochs']}",
        "",
        "## Test Metrics",
        "",
        "| model | n | delta_cosine_mean | wrong_direction_frac | weak_direction_frac | mag_ratio_median | latent_mse_mean | latent_closer_frac |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| direct_delta | {test['n']} | {test['delta_cosine_mean']:.4f} | "
            f"{test['wrong_direction_frac']:.4f} | {test['weak_direction_frac']:.4f} | "
            f"{test['delta_raw_l2_ratio_median']:.4f} | {test['latent_mse_mean']:.4e} | "
            f"{test['latent_closer_frac']:.4f} |"
        ),
    ]
    if ddm.get("available"):
        d = ddm["overall"]
        lines.append(
            f"| existing_ddm_csv | {d['n']} | {d['delta_cosine_mean']:.4f} | "
            f"{d['wrong_direction_frac']:.4f} | {d['weak_direction_frac']:.4f} | "
            f"{d['delta_raw_l2_ratio_median']:.4f} | {d['latent_mse_mean']:.4e} | "
            f"{d['latent_closer_frac']:.4f} |"
        )
        lines += [
            "",
            "The DDM row is read from the latest existing overlapping-pair CSV. Ensure it belongs to the checkpoint being compared.",
        ]
    else:
        lines += ["", f"No existing DDM comparison CSV found at `{ddm.get('path')}`."]
    lines += [
        "",
        "## Outputs",
        "",
        f"- per-pair CSVs: `{summary['outputs']['csv_dir']}`",
        f"- JSON summary: `{summary['outputs']['summary_json']}`",
    ]
    (OUT_DIR / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    if os.environ.get("MODEL_B_DIRECT_SUMMARY_ONLY", "0").strip().lower() in {"1", "true", "yes", "y", "on"}:
        summarize_existing_outputs()
    else:
        train()
