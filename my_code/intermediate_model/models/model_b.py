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

STEP_COMPRESSION = 2
NUM_REFERENCE_STEPS = 10
MAX_INFERENCE_STEPS = 10
STEP_STOP_THRESHOLD = 1e-3
USE_NOISE_AUGMENTATION = True
NOISE_AUG_FACTOR = 1.0 / 3.0
STEP_CLIP = None


class TrajectoryStepDataset(Dataset):
    def __init__(self, current_sdf_np: np.ndarray, next_sdf_np: np.ndarray, conditions_np: np.ndarray):
        self.current_sdf_np = np.asarray(current_sdf_np, dtype=np.float32)
        self.next_sdf_np = np.asarray(next_sdf_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        x_curr = torch.from_numpy(self.current_sdf_np[idx].copy())
        x_next = torch.from_numpy(self.next_sdf_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        return x_curr, c, x_next


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()

#lets say i have 1 Airfoil: Noisy start -> optimized one
def build_step_pairs(init_sdf_np, opt_sdf_np, conditions_np, num_reference_steps: int, step_compression: int):
    
    diff = opt_sdf_np - init_sdf_np #global difference

    #history
    current_list = []
    next_list = []
    condition_list = []

    #run over the global change by 10 steps : 0->10 , 10->20 , 20-30, ... by 10 steps and the pair we call 0->10 for example
    for step_idx in range(num_reference_steps - step_compression + 1):
        frac_curr = step_idx / float(num_reference_steps)
        frac_next = (step_idx + step_compression) / float(num_reference_steps)
        x_curr = init_sdf_np + frac_curr * diff #step between 0->10 something like 3
        x_next = init_sdf_np + frac_next * diff #then next will be 4
        current_list.append(np.asarray(x_curr, dtype=np.float32))
        next_list.append(np.asarray(x_next, dtype=np.float32))
        condition_list.append(np.asarray(conditions_np, dtype=np.float32))

    current_sdf_np = np.concatenate(current_list, axis=0)
    next_sdf_np = np.concatenate(next_list, axis=0)
    conditions_out_np = np.concatenate(condition_list, axis=0)
    return current_sdf_np, next_sdf_np, conditions_out_np #then all entries (Airfoils noisy and goal) will be 10x100 = 1000 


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
        for x_curr, c_batch, x_next_batch in train_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            x_next_batch = x_next_batch.to(device).float()
            alpha_next_batch = c_batch[:, 3:4]

            bs = x_curr.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy_next, x_next_noise = sampler.schedule_x.forward_diffusion_sample(x_next_batch, t) #take the x_next_batch add noise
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
            for x_curr, c_batch, x_next_batch in val_loader:

                x_curr = x_curr.to(device).float()
                c_batch = c_batch.to(device).float()
                x_next_batch = x_next_batch.to(device).float()
                alpha_next_batch = c_batch[:, 3:4]

                bs = x_curr.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy_next, x_next_noise = sampler.schedule_x.forward_diffusion_sample(x_next_batch, t)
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
                                 max_steps=20, stop_threshold=1e-3, step_clip=None):
    #initial noisy airfoil
    x_curr = x_seed.clone()
    trajectory = [x_curr.clone()]
    step_predictions = []
    alpha_curr = c[:, 3:4].clone()

    for _ in range(max_steps):
        x_next_pred, alpha_curr = sampler.sample(model=model, x_curr=x_curr, c=c, alpha_start=alpha_curr)#reverse diffusion 100 steps damit 10x100 = 1000 gleich wie modelA
        if step_clip is not None:
            x_next_pred = torch.clamp(x_next_pred, -step_clip, step_clip)

        step_predictions.append(x_next_pred.clone())
        x_curr = x_next_pred #move further to the next optimization step
        trajectory.append(x_curr.clone())

        step_norm = (trajectory[-1] - trajectory[-2]).flatten(1).norm(dim=1).mean().item()
        if step_norm < stop_threshold:
            break

    return x_curr, alpha_curr, trajectory, step_predictions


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
        init_train_sdf_np = prepared["init_train_sdf_np"]
        init_val_sdf_np = prepared["init_val_sdf_np"]
        init_test_sdf_np = prepared["init_test_sdf_np"]
        sdf_train_np = prepared["sdf_train_np"]
        sdf_val_np = prepared["sdf_val_np"]
        sdf_test_np = prepared["sdf_test_np"]
        c_train_np = prepared["c_train_np"]
        c_val_np = prepared["c_val_np"]
        c_test_np = prepared["c_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_train = prepared["cache_train"]
        cache_val = prepared["cache_val"]
        cache_test = prepared["cache_test"]
        save_json(spec_dict, metrics_dir / "sdf_spec_b.json")

        #split up the training data into fractions (by taking for example 10% of the training data (randomnly))
        n_train_total = len(sdf_train_np)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction]
        init_train_frac_np = init_train_sdf_np[train_idx]
        sdf_train_frac_np = sdf_train_np[train_idx]
        c_train_frac_np = c_train_np[train_idx]

        #build step pairs x_t and x_{t+1} for train- , val- and test dataset with NUM_REFERENCE_STEPS  = 10 and step = 1
        #lets say we have 100 Airfoils then the index 1 has another array of 10 steps inside like [Airfoil1 :[0->10,10->20],...]
        train_curr_np, train_next_np, train_cond_np = build_step_pairs(
            init_train_frac_np, sdf_train_frac_np, c_train_frac_np, NUM_REFERENCE_STEPS, STEP_COMPRESSION
        )
        val_curr_np, val_next_np, val_cond_np = build_step_pairs(
            init_val_sdf_np, sdf_val_np, c_val_np, NUM_REFERENCE_STEPS, STEP_COMPRESSION
        )
        test_curr_np, test_next_np, test_cond_np = build_step_pairs(
            init_test_sdf_np, sdf_test_np, c_test_np, NUM_REFERENCE_STEPS, STEP_COMPRESSION
        )

        train_dataset = TrajectoryStepDataset(train_curr_np, train_next_np, train_cond_np)
        val_dataset = TrajectoryStepDataset(val_curr_np, val_next_np, val_cond_np)
        test_dataset = TrajectoryStepDataset(test_curr_np, test_next_np, test_cond_np)

        #train loader with the three elements (x_t,x_{t+1},condition)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_dataset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        unet = unet2D_b.SimpleUNetStep_b(
            H=H,
            W=W,
            c_dim=train_cond_np.shape[1],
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
        test_metrics["step_scale"] = 1.0
        save_json(test_metrics, metrics_dir / "test_noise_metrics_b.json")

        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_b.png")

        block_a_metrics, rows = evaluate_block_a_b(
            unet=unet,
            sampler=sampler,
            init_sdf_np=init_test_sdf_np,
            opt_sdf_np=sdf_test_np,
            c_np=c_test_np,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            iterative_optimizer=run_iterative_optimization_b,
            step_scale=1.0,
            max_inference_steps=MAX_INFERENCE_STEPS,
            step_stop_threshold=STEP_STOP_THRESHOLD,
            num_reference_steps=NUM_REFERENCE_STEPS,
            step_clip=STEP_CLIP,
            batch_size=BATCH_SIZE,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_b.json")
        save_rows_to_csv(rows, metrics_dir / "block_a_airfoil_statistics_per_sample_b.csv")

        if SAVE_DIFFUSION_PLOTS and len(test_dataset) > 0:
            plot_forward_diffusion_b(
                next_sdf=test_next_np,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="forward_diffusion_sdf_b.png",
                idx=FORWARD_PLOT_IDX,
            )

            plot_idx = max(0, min(FORWARD_PLOT_IDX, len(init_test_sdf_np) - 1))
            x_curr_example = torch.from_numpy(np.asarray(init_test_sdf_np[plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            c_example = torch.from_numpy(np.asarray(c_test_np[plot_idx:plot_idx + 1], dtype=np.float32)).to(device).float()
            plot_reverse_diffusion_b(
                x_curr=x_curr_example,
                c_tensor=c_example,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                step_scale=1.0,
                plot_dir=plot_dir,
                filename="reverse_diffusion_sdf_b.png",
                max_outer_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
            )

            plot_true_vs_generated_airfoils_b(
                init_sdf=init_test_sdf_np,
                opt_sdf=sdf_test_np,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_b.png",
                iterative_optimizer=run_iterative_optimization_b,
                step_scale=1.0,
                max_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                n_samples=4,
                seed=SEED,
                num_reference_steps=NUM_REFERENCE_STEPS,
            )
            plot_trajectory_airfoils_b(
                init_sdf=init_test_sdf_np,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="trajectory_airfoils_b.png",
                iterative_optimizer=run_iterative_optimization_b,
                step_scale=1.0,
                max_steps=MAX_INFERENCE_STEPS,
                stop_threshold=STEP_STOP_THRESHOLD,
                step_clip=STEP_CLIP,
                n_samples=4,
                seed=SEED,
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
            "seed": SEED,
            "step_scale": 1.0,
            "num_reference_steps": NUM_REFERENCE_STEPS,
            "step_compression": STEP_COMPRESSION,
            "max_inference_steps": MAX_INFERENCE_STEPS,
        }, output_dir / "run_metadata.json")
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
