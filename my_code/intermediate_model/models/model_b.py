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

from components import SDF
from components import sampler2D_b, unet2D_b
from metrics.model_b_metrics import evaluate_block_a_b, save_rows_to_csv, test_evaluation_b
from plotting.plotting import (
    plot_forward_diffusion_b,
    plot_reverse_diffusion_b,
    plot_training_curves,
    plot_trajectory_airfoils_b,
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
T = 100
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
SDF_CACHE_CHUNK_SIZE = 512
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
FORWARD_PLOT_IDX = 222

STEP_COMPRESSION = 3
MAX_INFERENCE_STEPS = 10
STEP_STOP_THRESHOLD = 1e-3
USE_NOISE_AUGMENTATION = True
NOISE_AUG_FACTOR = 1.0 / 3.0
STEP_SCALE = 0.15
STEP_CLIP = 0.02
MODEL_B_CHECKPOINT_TAG = "delta_traj_v1"


class TrajectoryStepDataset(Dataset):
    def __init__(
        self,
        current_sdf_np: np.ndarray,
        delta_sdf_np: np.ndarray,
        next_sdf_np: np.ndarray,
        conditions_np: np.ndarray,
    ):
        self.current_sdf_np = np.asarray(current_sdf_np, dtype=np.float32)
        self.delta_sdf_np = np.asarray(delta_sdf_np, dtype=np.float32)
        self.next_sdf_np = np.asarray(next_sdf_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        x_curr = torch.from_numpy(self.current_sdf_np[idx].copy())
        delta = torch.from_numpy(self.delta_sdf_np[idx].copy())
        x_next = torch.from_numpy(self.next_sdf_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        return x_curr, c, delta, x_next


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()

def train_or_load_model_b(unet, sampler, train_loader, val_loader, checkpoint_path: Path,
                          history_path: Path, device: str, T: int, num_epochs: int, lr: float):
    #history
    history = {
        "train_total": [],
        "train_x": [],
        "train_alpha": [],
        "val_total": [],
        "val_x": [],
        "val_alpha": [],
    }

    #if trained already
    if checkpoint_path.exists():
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        return history

    opt = torch.optim.Adam(unet.parameters(), lr=lr)


    for epoch in range(1, num_epochs + 1):
        #loggin
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
        sys.stdout.flush()
        unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        #train loop
        for x_curr, c_batch, delta_batch, _ in train_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            delta_batch = delta_batch.to(device).float()
            alpha_next_batch = c_batch[:, 3:4]

            bs = x_curr.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy_next, x_next_noise = sampler.schedule_x.forward_diffusion_sample(delta_batch, t)
            alpha_noisy_next, alpha_next_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_next_batch, t)
            alpha_noisy_next = alpha_noisy_next.view(bs, 1)
            alpha_next_noise = alpha_next_noise.view(bs, 1)
            x_next_noise_pred, alpha_next_noise_pred = unet(
                x_noisy_next, alpha_noisy_next, c_batch, x_curr, t
            ) #predict the specific noise t added to the x_next_batch as a trajectory path 20->>30_t
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_next_noise,
                x_noise_pred=x_next_noise_pred,
                alpha_noise=alpha_next_noise,
                alpha_noise_pred=alpha_next_noise_pred,
                return_components=True,
            )

            #adjust the weights    
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / max(1, n_train))
        history["train_x"].append(train_x / max(1, n_train))
        history["train_alpha"].append(train_alpha / max(1, n_train))

        #validation loop
        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0
        with torch.no_grad():
            for x_curr, c_batch, delta_batch, _ in val_loader:

                x_curr = x_curr.to(device).float()
                c_batch = c_batch.to(device).float()
                delta_batch = delta_batch.to(device).float()
                alpha_next_batch = c_batch[:, 3:4]

                bs = x_curr.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy_next, x_next_noise = sampler.schedule_x.forward_diffusion_sample(delta_batch, t)
                alpha_noisy_next, alpha_next_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_next_batch, t)
                alpha_noisy_next = alpha_noisy_next.view(bs, 1)
                alpha_next_noise = alpha_next_noise.view(bs, 1)

                x_next_noise_pred, alpha_next_noise_pred = unet(x_noisy_next, alpha_noisy_next, c_batch, x_curr, t)
                total_loss, loss_x, loss_alpha = sampler.loss(
                    x_noise=x_next_noise,
                    x_noise_pred=x_next_noise_pred,
                    alpha_noise=alpha_next_noise,
                    alpha_noise_pred=alpha_next_noise_pred,
                    return_components=True,
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / max(1, n_val))
        history["val_x"].append(val_x / max(1, n_val))
        history["val_alpha"].append(val_alpha / max(1, n_val))

    print()
    torch.save(unet.state_dict(), checkpoint_path)
    save_json(history, history_path)
    return history


@torch.no_grad()
def run_iterative_optimization_b(model, sampler, x_seed, c, step_scale,
                                 max_steps=20, stop_threshold=1e-3, step_clip=None,
                                 delta_scale: float = 1.0):
    x_curr = x_seed.clone()
    trajectory = [x_curr.clone()]
    delta_predictions = []
    alpha_fixed = c[:, 3:4].clone()

    for _ in range(max_steps):
        delta_pred_norm, _ = sampler.sample(model=model, x_curr=x_curr, c=c, alpha_start=alpha_fixed)
        delta_pred = delta_pred_norm * delta_scale
        if step_clip is not None:
            delta_pred = torch.clamp(delta_pred, -step_clip, step_clip)

        x_next_pred = x_curr + step_scale * delta_pred
        delta_predictions.append(delta_pred.clone())
        x_curr = x_next_pred
        trajectory.append(x_curr.clone())

        step_norm = (step_scale * delta_pred).flatten(1).norm(dim=1).mean().item()
        if step_norm < stop_threshold:
            break

    return x_curr, alpha_fixed, trajectory, delta_predictions


def main(prepared):
    #Path directory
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

        airfoils_train_np = prepared["airfoils_train_np"]
        airfoils_val_np = prepared["airfoils_val_np"]
        airfoils_test_np = prepared["airfoils_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_train = prepared["cache_train"]
        cache_val = prepared["cache_val"]
        cache_test = prepared["cache_test"]
        sdf_train_np = prepared["sdf_train_np"]
        sdf_val_np = prepared["sdf_val_np"]
        sdf_test_np = prepared["sdf_test_np"]
        train_trajectory = prepared["train_trajectory"]
        val_trajectory = prepared["val_trajectory"]
        test_trajectory = prepared["test_trajectory"]
        save_json(spec_dict, metrics_dir / "sdf_spec_b.json")

        n_train_total = len(train_trajectory["pair_curr_sdf_np"])
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction]
        train_delta_np = train_trajectory["pair_delta_sdf_np"][train_idx]
        delta_scale = max(1e-6, float(np.std(train_delta_np)))

        train_dataset = TrajectoryStepDataset(
            train_trajectory["pair_curr_sdf_np"][train_idx],
            train_trajectory["pair_delta_sdf_np"][train_idx] / delta_scale,
            train_trajectory["pair_next_sdf_np"][train_idx],
            train_trajectory["pair_conditions_np"][train_idx],
        )
        val_dataset = TrajectoryStepDataset(
            val_trajectory["pair_curr_sdf_np"],
            val_trajectory["pair_delta_sdf_np"] / delta_scale,
            val_trajectory["pair_next_sdf_np"],
            val_trajectory["pair_conditions_np"],
        )
        test_dataset = TrajectoryStepDataset(
            test_trajectory["pair_curr_sdf_np"],
            test_trajectory["pair_delta_sdf_np"] / delta_scale,
            test_trajectory["pair_next_sdf_np"],
            test_trajectory["pair_conditions_np"],
        )

        #train loader with the three elements (x_t,x_{t+1},condition)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_dataset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        unet = unet2D_b.SimpleUNetStep_b(
            H=H,
            W=W,
            c_dim=train_trajectory["pair_conditions_np"].shape[1],
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)

        sampler = sampler2D_b.SimpleSampler_B(
            T=T,
            start_x=2e-5,
            end_x=6e-3,
            start_alpha=2e-5,
            end_alpha=6e-3,
            device=device,
        )

        checkpoint_path = checkpoint_dir / f"model_b_unet_{MODEL_B_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_b_unet_history_{MODEL_B_CHECKPOINT_TAG}.json"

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
        test_metrics["step_scale"] = STEP_SCALE
        test_metrics["delta_scale"] = delta_scale
        save_json(test_metrics, metrics_dir / "test_noise_metrics_b.json")

        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_b.png")

        block_a_metrics, rows = evaluate_block_a_b(
            unet=unet,
            sampler=sampler,
            init_sdf_np=test_trajectory["case_init_sdf_np"],
            first_next_sdf_np=test_trajectory["case_first_next_sdf_np"],
            final_sdf_np=test_trajectory["case_final_sdf_np"],
            c_np=test_trajectory["case_conditions_np"],
            inference_steps_np=test_trajectory["case_inference_steps_np"],
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            iterative_optimizer=run_iterative_optimization_b,
            step_scale=STEP_SCALE,
            max_inference_steps=MAX_INFERENCE_STEPS,
            step_stop_threshold=STEP_STOP_THRESHOLD,
            step_compression=STEP_COMPRESSION,
            step_clip=STEP_CLIP,
            batch_size=BATCH_SIZE,
            delta_scale=delta_scale,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_b.json")
        save_rows_to_csv(rows, metrics_dir / "block_a_airfoil_statistics_per_sample_b.csv")

        if SAVE_DIFFUSION_PLOTS and len(test_dataset) > 0:
            plot_forward_diffusion_b(
                current_sdf=test_trajectory["pair_curr_sdf_np"],
                delta_sdf=test_trajectory["pair_delta_sdf_np"],
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="forward_diffusion_sdf_b.png",
                idx=FORWARD_PLOT_IDX,
            )

            plot_idx = max(0, min(FORWARD_PLOT_IDX, len(test_trajectory["case_init_sdf_np"]) - 1))
            x_curr_example = torch.from_numpy(np.asarray(test_trajectory["case_init_sdf_np"][plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            c_example = torch.from_numpy(np.asarray(test_trajectory["case_conditions_np"][plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            plot_reverse_diffusion_b(
                x_curr=x_curr_example,
                c_tensor=c_example,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                step_scale=STEP_SCALE,
                plot_dir=plot_dir,
                filename="reverse_diffusion_sdf_b.png",
                max_outer_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                delta_scale=delta_scale,
            )

            plot_true_vs_generated_airfoils_b(
                init_sdf=test_trajectory["case_init_sdf_np"],
                opt_sdf=test_trajectory["case_final_sdf_np"],
                c_test=test_trajectory["case_conditions_np"],
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_b.png",
                iterative_optimizer=run_iterative_optimization_b,
                step_scale=STEP_SCALE,
                max_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                n_samples=4,
                seed=SEED,
                delta_scale=delta_scale,
            )
            plot_trajectory_airfoils_b(
                init_sdf=test_trajectory["case_init_sdf_np"],
                c_test=test_trajectory["case_conditions_np"],
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="trajectory_airfoils_b.png",
                iterative_optimizer=run_iterative_optimization_b,
                step_scale=STEP_SCALE,
                max_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                n_samples=4,
                seed=SEED,
                step_compression=STEP_COMPRESSION,
                delta_scale=delta_scale,
            )

        save_json({
            "data_dir": str(data_dir),
            "train_fraction": TRAIN_FRACTION,
            "n_train_fraction": n_train_fraction,
            "checkpoint_path": str(checkpoint_path),
            "cache_train": str(cache_train),
            "cache_val": str(cache_val),
            "cache_test": str(cache_test),
            "n_airfoils_train": int(len(airfoils_train_np)),
            "n_airfoils_val": int(len(airfoils_val_np)),
            "n_airfoils_test": int(len(airfoils_test_np)),
            "n_train_pairs_total": int(train_trajectory["num_pairs"]),
            "n_val_pairs_total": int(val_trajectory["num_pairs"]),
            "n_test_pairs_total": int(test_trajectory["num_pairs"]),
            "n_test_cases_total": int(test_trajectory["num_cases"]),
            "seed": SEED,
            "step_scale": STEP_SCALE,
            "delta_scale": delta_scale,
            "step_compression": STEP_COMPRESSION,
            "max_inference_steps": MAX_INFERENCE_STEPS,
            "checkpoint_tag": MODEL_B_CHECKPOINT_TAG,
        }, output_dir / "run_metadata.json")
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
