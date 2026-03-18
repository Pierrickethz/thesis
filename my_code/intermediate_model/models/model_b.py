from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from components import SDF, sampler2D, unet2D
from metrics.model_b_metrics import evaluate_block_a_b, save_rows_to_csv, test_evaluation_b
from plotting.plotting import (
    plot_forward_diffusion_b,
    plot_reverse_diffusion_b,
    plot_training_curves,
    plot_true_vs_generated_airfoils_b,
)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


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


OPT_DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
H = 32
W = 32
T = 1000
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
SDF_CACHE_CHUNK_SIZE = 512
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True

STEP_COMPRESSION = 1
NUM_REFERENCE_STEPS = 10
MAX_INFERENCE_STEPS = 10
STEP_STOP_THRESHOLD = 1e-3
USE_NOISE_AUGMENTATION = True
NOISE_AUG_FACTOR = 1.0 / 3.0
STEP_CLIP = None


class TrajectoryStepDataset(Dataset):
    def __init__(self, current_sdf_np: np.ndarray, delta_sdf_np: np.ndarray, conditions_np: np.ndarray):
        self.current_sdf_np = np.asarray(current_sdf_np, dtype=np.float32)
        self.delta_sdf_np = np.asarray(delta_sdf_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        x_curr = torch.from_numpy(self.current_sdf_np[idx].copy())
        delta = torch.from_numpy(self.delta_sdf_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        return x_curr, c, delta


class StepUNet2D(nn.Module):
    def __init__(self, H=32, W=32, c_dim=4, hid_dim=64, time_dim=64, cond_dim=32):
        super().__init__()
        self.H = H
        self.W = W
        self.c_dim = c_dim
        self.time_dim = time_dim
        self.cond_dim = cond_dim

        self.c_mlp = nn.Sequential(
            nn.Linear(c_dim, cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
            nn.GELU(),
        )

        self.emb_mlp = nn.Sequential(
            nn.Linear(time_dim + cond_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
        )

        in_ch = 1 + 1 + cond_dim
        self.in_conv = nn.Conv2d(in_ch, hid_dim, kernel_size=3, padding=1)
        self.down1 = unet2D.BuildBlock(hid_dim, hid_dim, hid_dim)
        self.pool1 = nn.AvgPool2d(2)
        self.down2 = unet2D.BuildBlock(hid_dim, hid_dim * 2, hid_dim)
        self.pool2 = nn.AvgPool2d(2)
        self.mid = unet2D.BuildBlock(hid_dim * 2, hid_dim * 2, hid_dim)
        self.dec2 = unet2D.BuildBlock(hid_dim * 4, hid_dim, hid_dim)
        self.dec1 = unet2D.BuildBlock(hid_dim * 2, hid_dim, hid_dim)
        self.out_head = nn.Conv2d(hid_dim, 1, kernel_size=1)

    def forward(self, delta_noisy, c, x_curr, t):
        B, _, H, W = delta_noisy.shape
        t_emb = unet2D.time_embed(t, self.time_dim, device=delta_noisy.device)
        c_emb = self.c_mlp(c)
        emb = self.emb_mlp(torch.cat([t_emb, c_emb], dim=1))
        c_map = c_emb.unsqueeze(-1).unsqueeze(-1).expand(B, self.cond_dim, H, W)

        h = torch.cat([delta_noisy, x_curr, c_map], dim=1)
        h = self.in_conv(h)

        s1 = self.down1(h, emb)
        h = self.pool1(s1)
        s2 = self.down2(h, emb)
        h = self.pool2(s2)
        h = self.mid(h, emb)

        h = F.interpolate(h, size=s2.shape[-2:], mode="nearest")
        h = torch.cat([h, s2], dim=1)
        h = self.dec2(h, emb)

        h = F.interpolate(h, size=s1.shape[-2:], mode="nearest")
        h = torch.cat([h, s1], dim=1)
        h = self.dec1(h, emb)
        return self.out_head(h)


class StepDiffusionSampler2D:
    def __init__(self, T, start_delta=2e-5, end_delta=6e-3, device="cpu"):
        self.T = T
        self.device = device
        self.schedule = sampler2D.SimpleDiffusionSchedule(T, start_delta, end_delta, device=device)

    @torch.no_grad()
    def sample(self, model, x_curr, c, snapshot_steps=None, return_snapshots=False):
        B = x_curr.shape[0]
        device = x_curr.device
        delta = torch.randn_like(x_curr)

        snapshots = {} if return_snapshots else None
        snapshot_steps = set(snapshot_steps or []) if return_snapshots else set()
        if return_snapshots and (self.T - 1) in snapshot_steps:
            snapshots[self.T - 1] = delta.clone()

        for i in reversed(range(self.T)):
            t = torch.full((B,), i, device=device, dtype=torch.long)
            delta_noise_pred = model(delta, c, x_curr, t)

            gamma_t = self.schedule.get(self.schedule.gammas, t, delta.shape)
            alpha_t = self.schedule.get(self.schedule.alphas, t, delta.shape)
            alpha_bar_t = self.schedule.get(self.schedule.alpha_bars, t, delta.shape)
            z = torch.randn_like(delta) if i > 0 else torch.zeros_like(delta)
            delta = (1.0 / torch.sqrt(alpha_t)) * (
                delta - (gamma_t / torch.sqrt(1.0 - alpha_bar_t)) * delta_noise_pred
            ) + torch.sqrt(gamma_t) * z

            if return_snapshots and i in snapshot_steps:
                snapshots[i] = delta.clone()

        if return_snapshots:
            return delta, snapshots
        return delta


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "optimized_data").resolve()


def build_step_pairs(init_sdf_np, opt_sdf_np, conditions_np, num_reference_steps: int, step_compression: int):
    if step_compression < 1 or step_compression > num_reference_steps:
        raise ValueError("STEP_COMPRESSION must be in [1, NUM_REFERENCE_STEPS].")

    diff = opt_sdf_np - init_sdf_np
    current_list = []
    delta_list = []
    condition_list = []

    for step_idx in range(num_reference_steps - step_compression + 1):
        frac_curr = step_idx / float(num_reference_steps)
        frac_next = (step_idx + step_compression) / float(num_reference_steps)
        x_curr = init_sdf_np + frac_curr * diff
        x_next = init_sdf_np + frac_next * diff
        delta = x_next - x_curr

        current_list.append(np.asarray(x_curr, dtype=np.float32))
        delta_list.append(np.asarray(delta, dtype=np.float32))
        condition_list.append(np.asarray(conditions_np, dtype=np.float32))

    current_sdf_np = np.concatenate(current_list, axis=0)
    delta_sdf_np = np.concatenate(delta_list, axis=0)
    conditions_out_np = np.concatenate(condition_list, axis=0)
    return current_sdf_np, delta_sdf_np, conditions_out_np


def normalize_steps(train_delta_np, val_delta_np, test_delta_np):
    step_scale = float(np.max(np.abs(train_delta_np)) + 1e-8)
    return (
        train_delta_np / step_scale,
        val_delta_np / step_scale,
        test_delta_np / step_scale,
        step_scale,
    )


def maybe_apply_noise_augmentation(x_curr, delta_batch):
    if not USE_NOISE_AUGMENTATION:
        return x_curr, delta_batch

    step_mag = delta_batch.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    sigma = NOISE_AUG_FACTOR * step_mag
    eps = torch.randn_like(x_curr) * sigma
    return x_curr + eps, delta_batch - eps


def train_or_load_model_b(unet, sampler, train_loader, val_loader, checkpoint_path: Path,
                          history_path: Path, device: str, T: int, num_epochs: int, lr: float):
    history = {
        "train_total": [],
        "val_total": [],
    }

    if checkpoint_path.exists():
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        return history

    opt = torch.optim.Adam(unet.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
        sys.stdout.flush()
        unet.train()

        train_total = 0.0
        n_train = 0
        for x_curr, c_batch, delta_batch in train_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            delta_batch = delta_batch.to(device).float()

            x_curr_aug, delta_aug = maybe_apply_noise_augmentation(x_curr, delta_batch)
            if STEP_CLIP is not None:
                delta_aug = torch.clamp(delta_aug, -STEP_CLIP, STEP_CLIP)

            bs = x_curr_aug.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            delta_noisy, delta_noise = sampler.schedule.forward_diffusion_sample(delta_aug, t)
            delta_noise_pred = unet(delta_noisy, c_batch, x_curr_aug, t)
            total_loss = F.mse_loss(delta_noise_pred, delta_noise)

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            n_train += bs

        history["train_total"].append(train_total / max(1, n_train))

        unet.eval()
        val_total = 0.0
        n_val = 0
        with torch.no_grad():
            for x_curr, c_batch, delta_batch in val_loader:
                x_curr = x_curr.to(device).float()
                c_batch = c_batch.to(device).float()
                delta_batch = delta_batch.to(device).float()

                if STEP_CLIP is not None:
                    delta_batch = torch.clamp(delta_batch, -STEP_CLIP, STEP_CLIP)

                bs = x_curr.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                delta_noisy, delta_noise = sampler.schedule.forward_diffusion_sample(delta_batch, t)
                delta_noise_pred = unet(delta_noisy, c_batch, x_curr, t)
                total_loss = F.mse_loss(delta_noise_pred, delta_noise)

                val_total += total_loss.item() * bs
                n_val += bs

        history["val_total"].append(val_total / max(1, n_val))

    print()
    torch.save(unet.state_dict(), checkpoint_path)
    save_json(history, history_path)
    return history


@torch.no_grad()
def run_iterative_optimization_b(model, sampler, x_seed, c, step_scale,
                                 max_steps=20, stop_threshold=1e-3, step_clip=None):
    x_curr = x_seed.clone()
    trajectory = [x_curr.clone()]
    step_predictions = []

    for _ in range(max_steps):
        delta_pred_norm = sampler.sample(model=model, x_curr=x_curr, c=c)
        delta_pred = delta_pred_norm * step_scale
        if step_clip is not None:
            delta_pred = torch.clamp(delta_pred, -step_clip, step_clip)

        step_predictions.append(delta_pred.clone())
        x_curr = x_curr + delta_pred
        trajectory.append(x_curr.clone())

        step_norm = delta_pred.flatten(1).norm(dim=1).mean().item()
        if step_norm < stop_threshold:
            break

    return x_curr, trajectory, step_predictions


def main(prepared):
    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()

    data_dir = resolve_data_dir(repo_root, OPT_DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_b")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "checkpoints" / "model_b")
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")

    log_path = output_dir / "run.log"
    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        set_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

        init_train_sdf_np = prepared["init_train_sdf_np"]
        init_val_sdf_np = prepared["init_val_sdf_np"]
        init_test_sdf_np = prepared["init_test_sdf_np"]
        opt_train_sdf_np = prepared["opt_train_sdf_np"]
        opt_val_sdf_np = prepared["opt_val_sdf_np"]
        opt_test_sdf_np = prepared["opt_test_sdf_np"]
        c_train_np = prepared["c_train_np"]
        c_val_np = prepared["c_val_np"]
        c_test_np = prepared["c_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]

        save_json(spec_dict, metrics_dir / "sdf_spec_b.json")

        n_train_total = len(init_train_sdf_np)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction]

        init_train_frac_np = init_train_sdf_np[train_idx]
        opt_train_frac_np = opt_train_sdf_np[train_idx]
        c_train_frac_np = c_train_np[train_idx]

        train_curr_np, train_delta_np, train_cond_np = build_step_pairs(
            init_train_frac_np, opt_train_frac_np, c_train_frac_np, NUM_REFERENCE_STEPS, STEP_COMPRESSION
        )
        val_curr_np, val_delta_np, val_cond_np = build_step_pairs(
            init_val_sdf_np, opt_val_sdf_np, c_val_np, NUM_REFERENCE_STEPS, STEP_COMPRESSION
        )
        test_curr_np, test_delta_np, test_cond_np = build_step_pairs(
            init_test_sdf_np, opt_test_sdf_np, c_test_np, NUM_REFERENCE_STEPS, STEP_COMPRESSION
        )

        train_delta_np, val_delta_np, test_delta_np, step_scale = normalize_steps(
            train_delta_np, val_delta_np, test_delta_np
        )

        train_dataset = TrajectoryStepDataset(train_curr_np, train_delta_np, train_cond_np)
        val_dataset = TrajectoryStepDataset(val_curr_np, val_delta_np, val_cond_np)
        test_dataset = TrajectoryStepDataset(test_curr_np, test_delta_np, test_cond_np)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_dataset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        unet = StepUNet2D(
            H=H,
            W=W,
            c_dim=train_cond_np.shape[1],
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)

        sampler = StepDiffusionSampler2D(
            T=T,
            start_delta=2e-5,
            end_delta=6e-3,
            device=device,
        )

        checkpoint_path = checkpoint_dir / "model_b_unet.pt"
        history_path = checkpoint_dir / "model_b_unet_history.json"

        if FORCE_TRAIN and checkpoint_path.exists():
            checkpoint_path.unlink()
            if history_path.exists():
                history_path.unlink()

        history = train_or_load_model_b(
            unet=unet,
            sampler=sampler,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
            device=device,
            T=T,
            num_epochs=EPOCHS,
            lr=LR,
        )

        save_json(history, metrics_dir / "training_history_b.json")

        test_metrics = test_evaluation_b(unet, sampler, test_loader, device, T)
        test_metrics["step_scale"] = step_scale
        save_json(test_metrics, metrics_dir / "test_noise_metrics_b.json")

        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_b.png")

        block_a_metrics, rows = evaluate_block_a_b(
            unet=unet,
            sampler=sampler,
            init_sdf_np=init_test_sdf_np,
            opt_sdf_np=opt_test_sdf_np,
            c_np=c_test_np,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            iterative_optimizer=run_iterative_optimization_b,
            step_scale=step_scale,
            max_inference_steps=MAX_INFERENCE_STEPS,
            step_stop_threshold=STEP_STOP_THRESHOLD,
            num_reference_steps=NUM_REFERENCE_STEPS,
            step_clip=STEP_CLIP,
            batch_size=BATCH_SIZE,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_b.json")
        save_rows_to_csv(rows, metrics_dir / "block_a_airfoil_statistics_per_sample_b.csv")

        if SAVE_DIFFUSION_PLOTS and len(test_dataset) > 0:
            delta_example = torch.from_numpy(test_delta_np[:1]).to(device).float()
            plot_forward_diffusion_b(delta_example, sampler, plot_dir, filename="forward_diffusion_sdf_b.png")

            x_curr_example = torch.from_numpy(np.asarray(init_test_sdf_np[:1], dtype=np.float32)).to(device).float()
            c_example = torch.from_numpy(np.asarray(c_test_np[:1], dtype=np.float32)).to(device).float()
            plot_reverse_diffusion_b(
                x_curr=x_curr_example,
                c_tensor=c_example,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                step_scale=step_scale,
                plot_dir=plot_dir,
                filename="reverse_diffusion_sdf_b.png",
            )

            plot_true_vs_generated_airfoils_b(
                init_sdf=init_test_sdf_np,
                opt_sdf=opt_test_sdf_np,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_b.png",
                iterative_optimizer=run_iterative_optimization_b,
                step_scale=step_scale,
                max_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                n_samples=5,
                seed=SEED,
            )

        save_json({
            "data_dir": str(data_dir),
            "train_fraction": TRAIN_FRACTION,
            "n_train_fraction": n_train_fraction,
            "checkpoint_path": str(checkpoint_path),
            "seed": SEED,
            "step_scale": step_scale,
            "num_reference_steps": NUM_REFERENCE_STEPS,
            "step_compression": STEP_COMPRESSION,
            "max_inference_steps": MAX_INFERENCE_STEPS,
        }, output_dir / "run_metadata.json")
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
