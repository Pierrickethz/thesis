from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    if __package__:
        from ..main_bezier import model as bezier_a
        from ..main_bezier.ddm.samplers import BaselineSampler_AoA, get_index_from_list
        from ..main_bezier.ddm.unets import Unet_AoAInit
        from ..main_bezier.metrics import renorm_airfoil
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))
    from main_bezier import model as bezier_a
    from main_bezier.ddm.samplers import BaselineSampler_AoA, get_index_from_list
    from main_bezier.ddm.unets import Unet_AoAInit
    from main_bezier.metrics import renorm_airfoil


DATA_DIR = None
OUTPUT_DIR = None
DEVICE = "auto"

LOADING_AE = True
LOADING_DDM = False
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32

STEP_COMPRESSION = 1
MAX_INFERENCE_STEPS = 80
DELTA_Z_RECON_LOSS_WEIGHT = 5.0
ALPHA_NEXT_LOSS_WEIGHT = 1.0
MIN_TRAIN_STEP_NORM = 0.0

DDM_TRAIN_EPOCHS = 300
DDM_LR = 3e-4
DDM_LOSS_TYPE = "huber"
DDM_HUBER_DELTA = 0.5
DDM_GRAD_CLIP = 1.0
DDM_BATCH_TRAIN = "full"
DDM_BATCH_TEST = "full"

SAMPLER_CFG = {
    "T": 150,
    "start_x": 1e-4,
    "end_x": 0.02,
    "start_alpha": 1e-5,
    "end_alpha": 0.0015,
}

UNET_CFG = dict(bezier_a.UNET_CFG)
UNET_CFG.update(
    {
        "c_dim": 8,
        "latent_channels": 4,
        "N_dim": 30,
    }
)

LOCAL_ROOT = Path(__file__).resolve().parent
MAIN_BEZIER_ROOT = LOCAL_ROOT.parent / "main_bezier"
AE_STATE_PATH = MAIN_BEZIER_ROOT / "checkpoint_ae" / "ae_state_dict.pt"
AE_STATS_PATH = MAIN_BEZIER_ROOT / "checkpoint_ae" / "ae_stats.pt"
DDM_CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
DDM_STATE_PATH = DDM_CHECKPOINT_DIR / "ddm_model_b_unet_state_dict.pt"
DDM_STATS_PATH = DDM_CHECKPOINT_DIR / "ddm_model_b_stats.pt"


class BezierStepLatentDataset(Dataset):
    def __init__(self, z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next):
        self.z_curr = np.asarray(z_curr, dtype=np.float32)
        self.z_next = np.asarray(z_next, dtype=np.float32)
        self.c_curr = np.asarray(c_curr, dtype=np.float32)
        self.c_next = np.asarray(c_next, dtype=np.float32)
        self.alpha_curr = np.asarray(alpha_curr, dtype=np.float32).reshape(-1, 1)
        self.alpha_next = np.asarray(alpha_next, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return int(self.z_curr.shape[0])

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.z_curr[idx].copy()),
            torch.from_numpy(self.z_next[idx].copy()),
            torch.from_numpy(self.c_curr[idx].copy()),
            torch.from_numpy(self.c_next[idx].copy()),
            torch.from_numpy(self.alpha_curr[idx].copy()),
            torch.from_numpy(self.alpha_next[idx].copy()),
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


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def resolve_device() -> str:
    if DEVICE != "auto":
        return DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


def normalize_conditions(c_np: np.ndarray) -> np.ndarray:
    mean, std = bezier_a.PARAMS_MEAN_STD
    return ((np.asarray(c_np, dtype=np.float32) - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)


def compute_alpha_normalization(alpha_curr_np, alpha_next_np):
    alpha_all = np.concatenate(
        [
            np.asarray(alpha_curr_np, dtype=np.float32).reshape(-1, 1),
            np.asarray(alpha_next_np, dtype=np.float32).reshape(-1, 1),
        ],
        axis=0,
    )
    mean = alpha_all.mean(axis=0).astype(np.float32)
    scale = np.maximum(np.abs(alpha_all - mean.reshape(1, -1)).max(axis=0), 1e-6).astype(np.float32)
    return mean, scale


def normalize_alpha(alpha_np, mean, scale):
    return np.clip((np.asarray(alpha_np, dtype=np.float32).reshape(-1, 1) - mean.reshape(1, -1)) / scale.reshape(1, -1), -1.0, 1.0)


def denormalize_alpha(alpha_norm, mean, scale):
    return np.asarray(alpha_norm, dtype=np.float32).reshape(-1, 1) * scale.reshape(1, -1) + mean.reshape(1, -1)


def compute_delta_normalization(z_curr_np, z_next_np):
    delta = np.asarray(z_next_np, dtype=np.float32) - np.asarray(z_curr_np, dtype=np.float32)
    mean = delta.mean(axis=0).astype(np.float32)
    scale = np.maximum(np.abs(delta - mean.reshape(1, *mean.shape)).max(axis=0), 1e-6).astype(np.float32)
    return mean, scale


def normalize_delta(delta_raw, mean, scale):
    return torch.clamp((delta_raw - mean) / scale, -1.0, 1.0)


def denormalize_delta(delta_norm, mean, scale):
    return delta_norm * scale + mean


def reconstruct_clean_delta(delta_noisy, noise_pred, t, schedule_x):
    alpha_bar_t = get_index_from_list(schedule_x.alphas_cumprod, t, delta_noisy.shape)
    return (delta_noisy - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)


def base_loss(pred, target):
    if DDM_LOSS_TYPE == "huber":
        return F.huber_loss(pred, target, delta=DDM_HUBER_DELTA)
    return F.mse_loss(pred, target)


def build_ae(device: str):
    ae = bezier_a.build_ae().to(device)
    if not AE_STATE_PATH.exists():
        raise FileNotFoundError(f"Bezier AE checkpoint missing: {AE_STATE_PATH}")
    print(f"Loading shared Bezier AE checkpoint: {AE_STATE_PATH}")
    ae.load_state_dict(torch.load(AE_STATE_PATH, map_location=device))
    ae.eval()
    return ae


def encode_airfoils(bae_model, x_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    return bezier_a.encode_airfoils(bae_model, x_np, device=device, batch_size=batch_size)


def decode_latents(bae_model, z_np: np.ndarray, device: str, batch_size: int = 512) -> np.ndarray:
    decoded = []
    old_auto_batch = getattr(bae_model, "auto_batch", False)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    with torch.no_grad():
        try:
            for start in range(0, len(z_np), batch_size):
                end = min(start + batch_size, len(z_np))
                z = torch.from_numpy(np.asarray(z_np[start:end], dtype=np.float32)).to(device)
                xy, _, _ = bae_model.decode_z(z, z_ae_mode=True, denormalize_output=True, normalized_data=False)
                decoded.append(xy.detach().cpu().numpy())
        finally:
            if hasattr(bae_model, "change_auto_batch"):
                bae_model.change_auto_batch(old_auto_batch)
    return np.concatenate(decoded, axis=0).astype(np.float32)


def build_latent_split(bae_model, trajectory, device: str, batch_size: int = 512, filter_small_steps: bool = False):
    z_curr = encode_airfoils(bae_model, trajectory["pair_curr_airfoils_np"], device=device, batch_size=batch_size)
    z_next = encode_airfoils(bae_model, trajectory["pair_next_airfoils_np"], device=device, batch_size=batch_size)

    keep = np.ones(len(z_curr), dtype=bool)
    if filter_small_steps and MIN_TRAIN_STEP_NORM > 0.0:
        delta_norm = np.linalg.norm((z_next - z_curr).reshape(len(z_curr), -1), axis=1)
        keep = delta_norm >= float(MIN_TRAIN_STEP_NORM)

    return {
        "z_curr": z_curr[keep],
        "z_next": z_next[keep],
        "c_curr": trajectory["pair_conditions_np"][keep],
        "c_next": trajectory["pair_next_conditions_np"][keep],
        "alpha_curr": trajectory["pair_alpha_np"][keep],
        "alpha_next": trajectory["pair_next_alpha_np"][keep],
        "kept_pairs": int(keep.sum()),
        "dropped_pairs": int((~keep).sum()),
    }


def make_loader(split, shuffle: bool, batch_size: int):
    dataset = BezierStepLatentDataset(
        split["z_curr"],
        split["z_next"],
        normalize_conditions(split["c_curr"]),
        normalize_conditions(split["c_next"]),
        split["alpha_curr"],
        split["alpha_next"],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def train_or_load_ddm(unet, sampler, train_loader, val_loader, norm_stats, device: str, csv_dir: Path):
    ensure_dir(DDM_CHECKPOINT_DIR)
    if LOADING_DDM and DDM_STATE_PATH.exists() and DDM_STATS_PATH.exists():
        print(f"Loading Bezier Model B DDM checkpoint: {DDM_STATE_PATH}")
        unet.load_state_dict(torch.load(DDM_STATE_PATH, map_location=device))
        stats = torch.load(DDM_STATS_PATH, map_location=device)
        return unet, stats.get("history", {"train_total": [], "val_total": []}), True

    print("Training Bezier Model B DDM from scratch.")
    opt = torch.optim.Adam(unet.parameters(), lr=DDM_LR)
    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = torch.from_numpy(norm_stats["alpha_mean"]).to(device).view(1, 1)
    alpha_scale = torch.from_numpy(norm_stats["alpha_scale"]).to(device).view(1, 1)

    history = {
        "epoch": [],
        "train_total": [],
        "train_noise": [],
        "train_alpha": [],
        "train_delta_recon": [],
        "val_total": [],
        "val_noise": [],
        "val_alpha": [],
        "val_delta_recon": [],
    }

    def run_epoch(loader, training: bool):
        unet.train(training)
        totals = np.zeros(4, dtype=np.float64)
        n_items = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for z_curr, z_next, c_curr, c_next, alpha_curr, alpha_next in loader:
                z_curr = z_curr.to(device).float()
                z_next = z_next.to(device).float()
                c = torch.cat([c_curr.to(device).float(), c_next.to(device).float()], dim=1)
                alpha_next = alpha_next.to(device).float()
                alpha_next_norm = torch.clamp((alpha_next - alpha_mean) / alpha_scale, -1.0, 1.0)
                delta = normalize_delta(z_next - z_curr, delta_mean, delta_scale)

                bs = z_curr.shape[0]
                t = torch.randint(0, sampler.T, (bs,), device=device).long()
                delta_noisy, delta_noise = sampler.schedule_x.forward_diffusion_sample(delta, t, device=device)
                alpha_noisy, alpha_noise = sampler.schedule_AoA.forward_diffusion_sample(alpha_next_norm, t, device=device)
                noise_pred, alpha_noise_pred = unet(delta_noisy, alpha_noisy.view(bs, 1), c, z_curr, t)

                loss_noise = base_loss(noise_pred, delta_noise)
                loss_alpha = base_loss(alpha_noise_pred, alpha_noise.view(bs, 1))
                delta_pred = reconstruct_clean_delta(delta_noisy, noise_pred, t, sampler.schedule_x)
                loss_delta_recon = F.mse_loss(delta_pred, delta)
                total = loss_noise + ALPHA_NEXT_LOSS_WEIGHT * loss_alpha + DELTA_Z_RECON_LOSS_WEIGHT * loss_delta_recon

                if training:
                    opt.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), DDM_GRAD_CLIP)
                    opt.step()

                totals += np.asarray(
                    [total.item(), loss_noise.item(), loss_alpha.item(), loss_delta_recon.item()],
                    dtype=np.float64,
                ) * bs
                n_items += bs

        return totals / max(1, n_items)

    for epoch in range(1, DDM_TRAIN_EPOCHS + 1):
        train_vals = run_epoch(train_loader, training=True)
        val_vals = run_epoch(val_loader, training=False)
        history["epoch"].append(epoch)
        for key, value in zip(("train_total", "train_noise", "train_alpha", "train_delta_recon"), train_vals):
            history[key].append(float(value))
        for key, value in zip(("val_total", "val_noise", "val_alpha", "val_delta_recon"), val_vals):
            history[key].append(float(value))
        if epoch == 1 or epoch % 100 == 0 or epoch == DDM_TRAIN_EPOCHS:
            print(
                f"Epoch {epoch}, train={train_vals[0]:.6f}, val={val_vals[0]:.6f}, "
                f"noise={val_vals[1]:.6f}, alpha={val_vals[2]:.6f}, delta={val_vals[3]:.6f}"
            )

    pd.DataFrame(history).to_csv(csv_dir / "training_history_bezier_model_b.csv", index=False)
    torch.save(unet.state_dict(), DDM_STATE_PATH)
    torch.save({"history": history}, DDM_STATS_PATH)
    return unet, history, False


def rollout_cases(bae_model, unet, sampler, trajectory, norm_stats, device: str, seed: int = 42):
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))
    z_curr = encode_airfoils(bae_model, trajectory["case_init_airfoils_np"], device=device)
    condition_paths = trajectory["case_rollout_conditions_list"]

    delta_mean = torch.from_numpy(norm_stats["delta_mean"]).to(device)
    delta_scale = torch.from_numpy(norm_stats["delta_scale"]).to(device)
    alpha_mean = norm_stats["alpha_mean"]
    alpha_scale = norm_stats["alpha_scale"]

    final_latents = []
    final_alpha_norm = []
    unet.eval()
    with torch.no_grad():
        for i in range(len(z_curr)):
            z = torch.from_numpy(z_curr[i : i + 1]).to(device).float()
            c_path = normalize_conditions(np.asarray(condition_paths[i], dtype=np.float32))
            n_steps = int(min(MAX_INFERENCE_STEPS, max(1, len(c_path) - 1)))
            alpha_pred = torch.zeros((1, 1), device=device)
            for step_idx in range(n_steps):
                c = torch.from_numpy(
                    np.concatenate([c_path[step_idx : step_idx + 1], c_path[step_idx + 1 : step_idx + 2]], axis=1)
                ).to(device).float()
                noise_delta = torch.randn(z.shape, generator=rng, device=device)
                alpha_noise = torch.randn((1, 1), generator=rng, device=device)
                delta_norm, alpha_pred = sampler.sample_airfoil(unet, noise_delta, alpha_noise, c, z, T=sampler.T)
                delta_raw = denormalize_delta(torch.clamp(delta_norm, -1.0, 1.0), delta_mean, delta_scale)
                z = z + delta_raw
            final_latents.append(z.detach().cpu().numpy()[0])
            final_alpha_norm.append(alpha_pred.detach().cpu().numpy()[0])

    gen_latents = np.asarray(final_latents, dtype=np.float32)
    gen_alpha = denormalize_alpha(np.asarray(final_alpha_norm, dtype=np.float32), alpha_mean, alpha_scale)
    gen_xy = decode_latents(bae_model, gen_latents, device=device)
    return gen_xy, gen_latents, gen_alpha


def evaluate_generation(bae_model, unet, sampler, trajectory, norm_stats, device: str, plot_dir: Path):
    gen_xy, gen_latents, gen_alpha = rollout_cases(bae_model, unet, sampler, trajectory, norm_stats, device=device, seed=SEED)
    target_xy = np.asarray(trajectory["case_final_airfoils_np"], dtype=np.float32)
    init_xy = np.asarray(trajectory["case_init_airfoils_np"], dtype=np.float32)
    target_latents = encode_airfoils(bae_model, target_xy, device=device)

    gen_xy_r = np.asarray([renorm_airfoil(x) for x in gen_xy], dtype=np.float32)
    target_xy_r = np.asarray([renorm_airfoil(x) for x in target_xy], dtype=np.float32)
    diff = gen_xy_r - target_xy_r
    alpha_true = np.asarray(trajectory["case_final_alpha_np"], dtype=np.float32).reshape(-1, 1)

    metrics = {
        "generated_cases": int(len(gen_xy_r)),
        "xy_mse": float(np.mean(diff**2)),
        "xy_mae": float(np.mean(np.abs(diff))),
        "xy_rmse": float(np.sqrt(np.mean(diff**2))),
        "latent_mse": float(np.mean((gen_latents - target_latents) ** 2)),
        "aoa_mae": float(np.mean(np.abs(gen_alpha - alpha_true))),
        "aoa_rmse": float(np.sqrt(np.mean((gen_alpha - alpha_true) ** 2))),
        "aoa_bias": float(np.mean(gen_alpha - alpha_true)),
    }
    plot_true_vs_generated(init_xy, target_xy_r, gen_xy_r, alpha_true, gen_alpha, plot_dir)
    return metrics


def plot_true_vs_generated(init_xy, target_xy, gen_xy, alpha_true, alpha_pred, plot_dir: Path, selected_indices=None):
    ensure_dir(plot_dir)
    if selected_indices is None:
        selected_indices = [idx for idx in [108, 67, 139, 42, 13] if idx < len(target_xy)]
        if not selected_indices:
            selected_indices = list(range(min(5, len(target_xy))))
    fig, ax = plt.subplots(len(selected_indices), 3, figsize=(12, 2.4 * len(selected_indices)))
    if len(selected_indices) == 1:
        ax = np.asarray([ax])
    for row, idx in enumerate(selected_indices):
        for col, (xy, title, color) in enumerate(
            [
                (init_xy[idx], "initial", "black"),
                (target_xy[idx], "target final", "black"),
                (gen_xy[idx], "generated final", "#9467bd"),
            ]
        ):
            axis = ax[row, col]
            axis.plot(xy[0], xy[1], color=color, linewidth=1.2)
            axis.set_title(title)
            axis.set_aspect("equal", adjustable="box")
            axis.axis("off")
        ax[row, 2].text(
            0.02,
            0.95,
            f"alpha true={float(alpha_true[idx]):.3f}\nalpha gen={float(alpha_pred[idx]):.3f}",
            transform=ax[row, 2].transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(plot_dir / "true_vs_generated_bezier_model_b.png", dpi=200)
    plt.close(fig)


def main(prepared):
    set_seed(SEED)
    device = resolve_device()
    output_dir = ensure_dir(Path(OUTPUT_DIR or LOCAL_ROOT / "outputs" / f"frac{TRAIN_FRACTION:g}"))
    csv_dir = ensure_dir(output_dir / "metrics" / "csv")
    plot_dir = ensure_dir(output_dir / "plots")

    bae_model = build_ae(device)
    train_traj = prepared["train_trajectory"]
    val_traj = prepared["val_trajectory"]
    test_traj = prepared["test_trajectory"]

    n_train = max(1, int(len(train_traj["pair_curr_airfoils_np"]) * float(TRAIN_FRACTION) / 100.0))
    for key in list(train_traj.keys()):
        if key.startswith("pair_") and hasattr(train_traj[key], "__len__") and len(train_traj[key]) == len(train_traj["pair_curr_airfoils_np"]):
            train_traj[key] = train_traj[key][:n_train]

    train_split = build_latent_split(bae_model, train_traj, device, filter_small_steps=True)
    val_split = build_latent_split(bae_model, val_traj, device, filter_small_steps=False)
    delta_mean, delta_scale = compute_delta_normalization(train_split["z_curr"], train_split["z_next"])
    alpha_mean, alpha_scale = compute_alpha_normalization(train_split["alpha_curr"], train_split["alpha_next"])
    norm_stats = {
        "delta_mean": delta_mean,
        "delta_scale": delta_scale,
        "alpha_mean": alpha_mean,
        "alpha_scale": alpha_scale,
    }
    save_json(
        {
            "step_compression": STEP_COMPRESSION,
            "kept_pairs": train_split["kept_pairs"],
            "dropped_pairs": train_split["dropped_pairs"],
            "delta_scale_min": float(delta_scale.min()),
            "delta_scale_max": float(delta_scale.max()),
            "delta_scale_mean": float(delta_scale.mean()),
            "alpha_mean": alpha_mean.tolist(),
            "alpha_scale": alpha_scale.tolist(),
        },
        output_dir / "metrics" / "bezier_model_b_normalization.json",
    )

    batch_train = len(train_split["z_curr"]) if DDM_BATCH_TRAIN == "full" else BATCH_SIZE
    batch_val = len(val_split["z_curr"]) if DDM_BATCH_TEST == "full" else BATCH_SIZE
    train_loader = make_loader(train_split, shuffle=True, batch_size=batch_train)
    val_loader = make_loader(val_split, shuffle=False, batch_size=batch_val)

    unet = Unet_AoAInit(**UNET_CFG).to(device)
    sampler = BaselineSampler_AoA(**SAMPLER_CFG)
    unet, history, loaded_ddm = train_or_load_ddm(unet, sampler, train_loader, val_loader, norm_stats, device, csv_dir)

    test_metrics = evaluate_generation(bae_model, unet, sampler, test_traj, norm_stats, device, plot_dir)
    summary = {
        "AE": {
            "shared_main_bezier_ae": True,
            "checkpoint": str(AE_STATE_PATH),
            "loaded_from_checkpoint": True,
        },
        "DDM_Model_B": {
            "step_compression": STEP_COMPRESSION,
            "epochs": DDM_TRAIN_EPOCHS,
            "sampler": SAMPLER_CFG,
            "unet": UNET_CFG,
            "loaded_from_checkpoint": bool(loaded_ddm),
            "history_csv": "csv/training_history_bezier_model_b.csv",
            "generation_metrics": test_metrics,
        },
    }
    save_json(summary, output_dir / "metrics" / "metrics_summary.json")
    print(f"Bezier Model B metrics: {output_dir / 'metrics' / 'metrics_summary.json'}")
