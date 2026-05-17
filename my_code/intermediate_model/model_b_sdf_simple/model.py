from __future__ import annotations

import json
import random
import socket
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .components import SDF
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
DEVICE = "auto"

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 300
LR = 1e-3
WEIGHT_DECAY = 1e-5

STEP_COMPRESSION = 5
USE_PROGRESS_CONDITION = True
USE_INITIAL_CASE_CONDITIONS_ONLY = True
REENCODE_EACH_STEP = False

LOADING_AE = True
LOADING_REGRESSOR = False

H = 64
W = 64
SDF_AE_LATENT_H = 16
SDF_AE_LATENT_W = 16
SDF_AE_LATENT_CHANNELS = 4
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 120
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_GRAD_CLIP = 1.0
SDF_AE_CHECKPOINT_TAG = "64x64_spatial16x16x4_v1_basemse_copy"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0

SOURCE_SWEEP_NAME = "ddm_model_a_refine_best_night"
SOURCE_RUN_TAG = "no_alpha_anywhere_mse_aw0p5_ap1e-05_T150_endx0p0075_lr0p0005_ep200_r0_condshape"
MODEL_TAG = "sdf_simple_latent_delta_regressor"
PLOT_INDICES = [108, 67, 139, 42, 13]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def resolve_source_shared_ae_path(repo_root: Path) -> Path | None:
    local_candidate = Path(__file__).resolve().parent / "checkpoints" / "shared_ae" / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
    if local_candidate.exists():
        return local_candidate
    candidate_roots = [Path("/cluster/home/pdeboer/thesis"), repo_root]
    for root in candidate_roots:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / "shared_ae"
            / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        )
        if candidate.exists():
            return candidate
    return None


class LatentDeltaDataset(Dataset):
    def __init__(self, z_curr, z_next, c_curr, c_next):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.z_next = np.asarray(z_next, dtype=np.float32)
        self.c_curr = np.asarray(c_curr, dtype=np.float32)
        self.c_next = np.asarray(c_next, dtype=np.float32)

    def __len__(self):
        return int(self.z_curr.shape[0])

    def __getitem__(self, idx):
        z_curr = torch.from_numpy(self.z_curr[idx].copy())
        z_next = torch.from_numpy(self.z_next[idx].copy())
        c_curr = torch.from_numpy(self.c_curr[idx].copy())
        c_next = torch.from_numpy(self.c_next[idx].copy())
        return z_curr, z_next, c_curr, c_next


class DeltaRegressor(nn.Module):
    def __init__(self, latent_shape: tuple[int, int, int], cond_dim: int, hidden_dim: int = 1024):
        super().__init__()
        self.latent_shape = tuple(int(v) for v in latent_shape)
        latent_dim = int(np.prod(self.latent_shape))
        input_dim = latent_dim + cond_dim * 3
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_curr_norm: torch.Tensor, cond_input: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_curr_norm.flatten(start_dim=1), cond_input], dim=1)
        out = self.net(x)
        return out.view(z_curr_norm.shape[0], *self.latent_shape)


def build_condition_inputs(c_curr: np.ndarray, c_next: np.ndarray) -> np.ndarray:
    delta = c_next - c_curr
    return np.concatenate([c_curr, c_next, delta], axis=1).astype(np.float32)


def normalize_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def denormalize_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x * std + mean).astype(np.float32)


def normalize_unit_np(x: np.ndarray, x_min: np.ndarray, x_max: np.ndarray) -> np.ndarray:
    denom = np.maximum(x_max - x_min, 1e-6)
    return ((x - x_min) / denom).astype(np.float32)


def denormalize_unit_np(x: np.ndarray, x_min: np.ndarray, x_max: np.ndarray) -> np.ndarray:
    return (x * np.maximum(x_max - x_min, 1e-6) + x_min).astype(np.float32)


def encode_sdf_batches(ae_model: SDF.SpatialSDFAutoencoder, sdf_np: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    zs = []
    ae_model.eval()
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            z = ae_model.encode_sdf(batch)
            zs.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(zs, axis=0)


def decode_latents_to_sdf(ae_model: SDF.SpatialSDFAutoencoder, z_np: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    recons = []
    ae_model.eval()
    with torch.no_grad():
        for start in range(0, len(z_np), batch_size):
            end = min(start + batch_size, len(z_np))
            batch = torch.from_numpy(np.asarray(z_np[start:end], dtype=np.float32)).to(device)
            recon, _, _ = ae_model.decode_z(batch)
            recons.append(recon.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(recons, axis=0)


def _resample_curve(points_xy: np.ndarray | None, target_points: int) -> np.ndarray | None:
    if points_xy is None:
        return None
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] != 2 or pts.shape[1] < 2:
        return None
    diffs = np.diff(pts, axis=1)
    seg = np.sqrt((diffs ** 2).sum(axis=0))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-8:
        return None
    samples = np.linspace(0.0, total, target_points, dtype=np.float32)
    x = np.interp(samples, arc, pts[0])
    y = np.interp(samples, arc, pts[1])
    return np.stack([x, y], axis=0).astype(np.float32)


def sdf_batch_to_xy(sdf_np: np.ndarray, spec, target_points: int | None = None) -> tuple[list[np.ndarray | None], float]:
    xy_list = []
    success = 0
    for sdf in np.asarray(sdf_np, dtype=np.float32):
        pts = SDF.sdf_to_airfoil_points_xy(sdf, spec)
        if target_points is not None:
            pts = _resample_curve(pts, target_points)
        if pts is not None:
            success += 1
        xy_list.append(pts)
    rate = float(success / max(1, len(xy_list)))
    return xy_list, rate


def _plot_airfoil(ax, airfoil_xy: np.ndarray | None, color: str, linewidth: float = 1.2):
    if airfoil_xy is None:
        ax.text(0.5, 0.5, "no contour", ha="center", va="center", transform=ax.transAxes, fontsize=8)
    else:
        pts = np.asarray(airfoil_xy, dtype=np.float32)
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def plot_comparison_grid(current_xy_list, target_xy_list, generated_xy_list, title_triplet: tuple[str, str, str], path: Path, indices: list[int]):
    valid_indices = [idx for idx in indices if idx < len(current_xy_list)]
    if not valid_indices:
        return
    fig, ax = plt.subplots(len(valid_indices), 3, figsize=(12, 2.6 * len(valid_indices)))
    if len(valid_indices) == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(valid_indices):
        _plot_airfoil(ax[row, 0], current_xy_list[idx], color="black")
        _plot_airfoil(ax[row, 1], target_xy_list[idx], color="black")
        _plot_airfoil(ax[row, 2], generated_xy_list[idx], color="#8a5bd3")
        ax[row, 0].set_title(title_triplet[0], fontsize=10)
        ax[row, 1].set_title(title_triplet[1], fontsize=10)
        ax[row, 2].set_title(title_triplet[2], fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(history: dict, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train"], label="train")
    ax.plot(history["val"], label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("SDF Simple Model B Loss")
    ax.grid(True, alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train_or_load_sdf_autoencoder(
    sdf_model: SDF.SpatialSDFAutoencoder,
    train_sdf_np: np.ndarray,
    val_sdf_np: np.ndarray,
    checkpoint_path: Path,
    device: str,
):
    if LOADING_AE and checkpoint_path.exists():
        print(f"Loading local SDF AE checkpoint: {checkpoint_path}")
        sdf_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        return sdf_model

    if LOADING_AE:
        repo_root = Path(__file__).resolve().parents[3]
        source_path = resolve_source_shared_ae_path(repo_root)
        if source_path is not None and source_path.exists():
            print(f"Loading shared SDF AE checkpoint: {source_path}")
            sdf_model.load_state_dict(torch.load(source_path, map_location=device))
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(sdf_model.state_dict(), checkpoint_path)
            return sdf_model

    print("Training local SDF AE for model_b_sdf_simple")
    sdf_model, history, _ = SDF.SpatialSDFAutoencoder.train_model(
        sdf_model,
        train_sdf_np=train_sdf_np,
        val_sdf_np=val_sdf_np,
        epochs=SDF_AE_EPOCHS,
        batch_size=SDF_AE_BATCH_SIZE,
        lr=SDF_AE_LR,
        device=device,
        grad_clip=SDF_AE_GRAD_CLIP,
        near_zero_threshold=SDF_AE_NEAR_ZERO_THRESHOLD,
        near_zero_weight=SDF_AE_NEAR_ZERO_WEIGHT,
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sdf_model.state_dict(), checkpoint_path)
    save_json(history, checkpoint_path.with_suffix(".history.json"))
    return sdf_model


def _prepare_regression_data(ae_model, trajectory: dict, device: str):
    z_curr = encode_sdf_batches(ae_model, trajectory["pair_curr_sdf_np"], device=device)
    z_next = encode_sdf_batches(ae_model, trajectory["pair_next_sdf_np"], device=device)
    delta = z_next - z_curr
    condition_inputs = build_condition_inputs(trajectory["pair_conditions_np"], trajectory["pair_next_conditions_np"])
    return z_curr, z_next, delta, condition_inputs


def _to_loader(z_curr, z_next, c_curr, c_next, batch_size: int, shuffle: bool):
    ds = LatentDeltaDataset(z_curr, z_next, c_curr, c_next)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_or_load_regressor(
    regressor: DeltaRegressor,
    train_loader: DataLoader,
    val_loader: DataLoader,
    z_mean: np.ndarray,
    z_std: np.ndarray,
    delta_min: np.ndarray,
    delta_max: np.ndarray,
    cond_mean: np.ndarray,
    cond_std: np.ndarray,
    checkpoint_path: Path,
    device: str,
):
    if LOADING_REGRESSOR and checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location=device)
        regressor.load_state_dict(payload["model_state_dict"])
        return regressor, payload.get("history", {"train": [], "val": []})

    optimizer = torch.optim.AdamW(regressor.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    history = {"train": [], "val": []}

    z_mean_t = torch.from_numpy(z_mean).to(device)
    z_std_t = torch.from_numpy(z_std).to(device)
    delta_min_t = torch.from_numpy(delta_min).to(device)
    delta_max_t = torch.from_numpy(delta_max).to(device)
    cond_mean_t = torch.from_numpy(cond_mean).to(device)
    cond_std_t = torch.from_numpy(cond_std).to(device)

    for epoch in range(EPOCHS):
        regressor.train()
        train_losses = []
        for z_curr, z_next, c_curr, c_next in train_loader:
            z_curr = z_curr.to(device)
            z_next = z_next.to(device)
            c_curr = c_curr.to(device)
            c_next = c_next.to(device)

            delta = z_next - z_curr
            z_curr_norm = (z_curr - z_mean_t) / z_std_t
            delta_norm = (delta - delta_min_t) / torch.clamp(delta_max_t - delta_min_t, min=1e-6)
            cond_input = torch.cat([c_curr, c_next, c_next - c_curr], dim=1)
            cond_input = (cond_input - cond_mean_t) / cond_std_t

            pred = regressor(z_curr_norm, cond_input)
            loss = F.mse_loss(pred, delta_norm)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        regressor.eval()
        val_losses = []
        with torch.no_grad():
            for z_curr, z_next, c_curr, c_next in val_loader:
                z_curr = z_curr.to(device)
                z_next = z_next.to(device)
                c_curr = c_curr.to(device)
                c_next = c_next.to(device)
                delta = z_next - z_curr
                z_curr_norm = (z_curr - z_mean_t) / z_std_t
                delta_norm = (delta - delta_min_t) / torch.clamp(delta_max_t - delta_min_t, min=1e-6)
                cond_input = torch.cat([c_curr, c_next, c_next - c_curr], dim=1)
                cond_input = (cond_input - cond_mean_t) / cond_std_t
                pred = regressor(z_curr_norm, cond_input)
                val_losses.append(float(F.mse_loss(pred, delta_norm).detach().cpu()))

        history["train"].append(float(np.mean(train_losses)))
        history["val"].append(float(np.mean(val_losses)))
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(f"SDF-B[{epoch+1:03d}] train={history['train'][-1]:.4e} val={history['val'][-1]:.4e}")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": regressor.state_dict(),
            "history": history,
            "z_mean": z_mean,
            "z_std": z_std,
            "delta_min": delta_min,
            "delta_max": delta_max,
            "cond_mean": cond_mean,
            "cond_std": cond_std,
        },
        checkpoint_path,
    )
    return regressor, history


def predict_delta_batch(regressor, z_curr_np, c_curr_np, c_next_np, stats: dict, device: str) -> np.ndarray:
    z_curr_norm = normalize_np(z_curr_np, stats["z_mean"], stats["z_std"])
    cond_input = build_condition_inputs(c_curr_np, c_next_np)
    cond_input = normalize_np(cond_input, stats["cond_mean"], stats["cond_std"])
    with torch.no_grad():
        pred = regressor(
            torch.from_numpy(z_curr_norm).to(device),
            torch.from_numpy(cond_input).to(device),
        ).detach().cpu().numpy().astype(np.float32)
    delta_pred = denormalize_unit_np(np.clip(pred, 0.0, 1.0), stats["delta_min"], stats["delta_max"])
    return delta_pred


def evaluate_teacher_forced(
    name: str,
    ae_model,
    regressor,
    trajectory: dict,
    stats: dict,
    spec,
    device: str,
    metrics_dir: Path,
    plot_dir: Path,
):
    z_curr = encode_sdf_batches(ae_model, trajectory["pair_curr_sdf_np"], device=device)
    z_next = encode_sdf_batches(ae_model, trajectory["pair_next_sdf_np"], device=device)
    delta_true = z_next - z_curr
    delta_pred = predict_delta_batch(
        regressor,
        z_curr,
        trajectory["pair_conditions_np"],
        trajectory["pair_next_conditions_np"],
        stats,
        device,
    )
    z_pred = z_curr + delta_pred
    sdf_pred = decode_latents_to_sdf(ae_model, z_pred, device=device)

    latent_mse = float(np.mean((z_pred - z_next) ** 2))
    delta_mse = float(np.mean((delta_pred - delta_true) ** 2))
    sdf_mse = float(np.mean((sdf_pred - trajectory["pair_next_sdf_np"]) ** 2))
    sdf_mae = float(np.mean(np.abs(sdf_pred - trajectory["pair_next_sdf_np"])))

    target_points = int(trajectory["pair_next_airfoils_np"].shape[2])
    generated_xy, success_rate = sdf_batch_to_xy(sdf_pred, spec, target_points=target_points)
    current_xy = [np.asarray(xy, dtype=np.float32) for xy in trajectory["pair_curr_airfoils_np"]]
    target_xy = [np.asarray(xy, dtype=np.float32) for xy in trajectory["pair_next_airfoils_np"]]

    xy_mse_samples = []
    for pred_xy, true_xy in zip(generated_xy, target_xy):
        if pred_xy is None:
            continue
        xy_mse_samples.append(float(np.mean((pred_xy - true_xy) ** 2)))
    xy_mse = float(np.mean(xy_mse_samples)) if xy_mse_samples else None

    summary = {
        "metric_definition": f"{name} teacher-forced one-step",
        "generated_samples": int(len(z_pred)),
        "latent_mse": latent_mse,
        "delta_mse": delta_mse,
        "sdf_mse": sdf_mse,
        "sdf_mae": sdf_mae,
        "xy_mse": xy_mse,
        "contour_extraction_success_rate": success_rate,
    }
    save_json(summary, metrics_dir / f"teacher_forced_one_step_{name}_summary.json")
    plot_comparison_grid(current_xy, target_xy, generated_xy, ("current", "target next", "generated next"), plot_dir / f"teacher_forced_one_step_{name}.png", PLOT_INDICES)
    return summary


def rollout_cases(
    ae_model,
    regressor,
    trajectory: dict,
    stats: dict,
    device: str,
):
    z_curr = encode_sdf_batches(ae_model, trajectory["case_init_sdf_np"], device=device)
    rollout_lengths = np.asarray(trajectory["case_inference_steps_np"], dtype=np.int64)
    condition_paths = trajectory["case_rollout_conditions_list"]
    max_steps = int(np.max(rollout_lengths))

    for step_idx in range(max_steps):
        active = np.where(rollout_lengths > step_idx)[0]
        if len(active) == 0:
            break
        c_curr = np.stack([condition_paths[idx][step_idx] for idx in active], axis=0).astype(np.float32)
        c_next = np.stack([condition_paths[idx][step_idx + 1] for idx in active], axis=0).astype(np.float32)
        z_active = z_curr[active]
        delta_pred = predict_delta_batch(regressor, z_active, c_curr, c_next, stats, device=device)
        z_next = z_active + delta_pred
        if REENCODE_EACH_STEP:
            sdf_step = decode_latents_to_sdf(ae_model, z_next, device=device)
            z_next = encode_sdf_batches(ae_model, sdf_step, device=device)
        z_curr[active] = z_next

    return z_curr


def evaluate_rollout(
    ae_model,
    regressor,
    trajectory: dict,
    stats: dict,
    spec,
    device: str,
    metrics_dir: Path,
    plot_dir: Path,
):
    z_final = rollout_cases(ae_model, regressor, trajectory, stats, device)
    sdf_pred = decode_latents_to_sdf(ae_model, z_final, device=device)

    sdf_mse = float(np.mean((sdf_pred - trajectory["case_final_sdf_np"]) ** 2))
    sdf_mae = float(np.mean(np.abs(sdf_pred - trajectory["case_final_sdf_np"])))
    target_points = int(trajectory["case_final_airfoils_np"].shape[2])
    generated_xy, success_rate = sdf_batch_to_xy(sdf_pred, spec, target_points=target_points)
    initial_xy = [np.asarray(xy, dtype=np.float32) for xy in trajectory["case_init_airfoils_np"]]
    target_xy = [np.asarray(xy, dtype=np.float32) for xy in trajectory["case_final_airfoils_np"]]

    xy_mse_samples = []
    for pred_xy, true_xy in zip(generated_xy, target_xy):
        if pred_xy is None:
            continue
        xy_mse_samples.append(float(np.mean((pred_xy - true_xy) ** 2)))
    xy_mse = float(np.mean(xy_mse_samples)) if xy_mse_samples else None

    summary = {
        "metric_definition": "model_b_sdf_simple rollout final vs target final",
        "generated_samples": int(len(z_final)),
        "sdf_mse": sdf_mse,
        "sdf_mae": sdf_mae,
        "xy_mse": xy_mse,
        "contour_extraction_success_rate": success_rate,
        "rollout_cases": int(len(z_final)),
        "rollout_steps_mean": float(np.mean(trajectory["case_inference_steps_np"])),
        "rollout_steps_median": float(np.median(trajectory["case_inference_steps_np"])),
        "rollout_steps_max": int(np.max(trajectory["case_inference_steps_np"])),
    }
    save_json(summary, metrics_dir / "metrics_summary.json")
    plot_comparison_grid(initial_xy, target_xy, generated_xy, ("initial", "target final", "generated final"), plot_dir / "true_vs_generated_sdf_model_b_simple.png", PLOT_INDICES)
    return summary


def main(prepared: dict):
    repo_root = Path(__file__).resolve().parents[3]
    data_dir = resolve_path_arg(DATA_DIR, repo_root) if DATA_DIR else repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data"
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else Path(__file__).resolve().parent / "outputs" / "frac100")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else Path(__file__).resolve().parent / "checkpoints")
    metrics_dir = ensure_dir(output_dir / "metrics")
    plot_dir = ensure_dir(output_dir / "plots")

    log_path = output_dir / "run.log"
    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        set_seed(SEED)
        if DEVICE == "cpu":
            device = "cpu"
        elif DEVICE == "cuda":
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        save_json(spec_dict, metrics_dir / "sdf_spec.json")

        train_traj = prepared["train_trajectory"]
        val_traj = prepared["val_trajectory"]
        test_traj = prepared["test_trajectory"]

        target_sdf_train = np.asarray(train_traj["pair_next_sdf_np"], dtype=np.float32)
        target_sdf_val = np.asarray(val_traj["pair_next_sdf_np"], dtype=np.float32)

        ae_model = SDF.SpatialSDFAutoencoder(
            H=H,
            W=W,
            latent_channels=SDF_AE_LATENT_CHANNELS,
            latent_h=SDF_AE_LATENT_H,
            latent_w=SDF_AE_LATENT_W,
            channels=SDF_AE_CHANNELS,
        ).to(device)
        ae_checkpoint_path = checkpoint_dir / "shared_ae" / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        ae_model = train_or_load_sdf_autoencoder(ae_model, target_sdf_train, target_sdf_val, ae_checkpoint_path, device)

        z_curr_train, z_next_train, delta_train, cond_train = _prepare_regression_data(ae_model, train_traj, device)
        z_curr_val, z_next_val, delta_val, cond_val = _prepare_regression_data(ae_model, val_traj, device)

        z_mean = z_curr_train.mean(axis=0, keepdims=True).astype(np.float32)
        z_std = np.maximum(z_curr_train.std(axis=0, keepdims=True).astype(np.float32), 1e-6)
        delta_min = delta_train.min(axis=0, keepdims=True).astype(np.float32)
        delta_max = delta_train.max(axis=0, keepdims=True).astype(np.float32)
        cond_mean = cond_train.mean(axis=0, keepdims=True).astype(np.float32)
        cond_std = np.maximum(cond_train.std(axis=0, keepdims=True).astype(np.float32), 1e-6)
        stats = {
            "z_mean": z_mean,
            "z_std": z_std,
            "delta_min": delta_min,
            "delta_max": delta_max,
            "cond_mean": cond_mean,
            "cond_std": cond_std,
        }
        save_json(
            {
                "latent_shape": [SDF_AE_LATENT_CHANNELS, SDF_AE_LATENT_H, SDF_AE_LATENT_W],
                "condition_cols": prepared["condition_cols"],
                "condition_dim": int(cond_train.shape[1] // 3),
                "step_compression": STEP_COMPRESSION,
                "use_progress_condition": USE_PROGRESS_CONDITION,
                "use_initial_case_conditions_only": USE_INITIAL_CASE_CONDITIONS_ONLY,
                "reencode_each_step": REENCODE_EACH_STEP,
                "delta_normalization": "[0,1] min-max",
                "seed": SEED,
                "hostname": socket.gethostname(),
            },
            output_dir / "run_metadata.json",
        )

        train_loader = _to_loader(z_curr_train, z_next_train, train_traj["pair_conditions_np"], train_traj["pair_next_conditions_np"], BATCH_SIZE, True)
        val_loader = _to_loader(z_curr_val, z_next_val, val_traj["pair_conditions_np"], val_traj["pair_next_conditions_np"], BATCH_SIZE, False)

        regressor = DeltaRegressor(
            latent_shape=(SDF_AE_LATENT_CHANNELS, SDF_AE_LATENT_H, SDF_AE_LATENT_W),
            cond_dim=int(train_traj["pair_conditions_np"].shape[1]),
        ).to(device)
        regressor_checkpoint = checkpoint_dir / f"{MODEL_TAG}.pt"
        regressor, history = train_or_load_regressor(
            regressor,
            train_loader,
            val_loader,
            z_mean,
            z_std,
            delta_min,
            delta_max,
            cond_mean,
            cond_std,
            regressor_checkpoint,
            device,
        )
        save_json(history, metrics_dir / "training_history.json")
        plot_loss_curves(history, plot_dir / "train_val_loss_plot_sdf_model_b_simple.png")

        val_summary = evaluate_teacher_forced("val", ae_model, regressor, val_traj, stats, spec, device, metrics_dir, plot_dir)
        test_summary = evaluate_teacher_forced("test", ae_model, regressor, test_traj, stats, spec, device, metrics_dir, plot_dir)
        rollout_summary = evaluate_rollout(ae_model, regressor, test_traj, stats, spec, device, metrics_dir, plot_dir)

        summary = {
            "val_teacher_forced": val_summary,
            "test_teacher_forced": test_summary,
            "rollout": rollout_summary,
        }
        save_json(summary, metrics_dir / "summary_bundle.json")
        return summary
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
