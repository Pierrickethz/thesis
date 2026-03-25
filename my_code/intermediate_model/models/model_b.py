from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from components import SDF, sampler2D_a, unet2D_a
from metrics.model_b_metrics import airfoil_statistics, mean_stat, save_rows_to_csv
from models import model_a as latent_shared
from plotting.plotting import _plot_airfoil_columns, plot_latent_chain_b_new as plot_latent_chain_b, plot_training_curves, stack_pngs_vertical


OPT_DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
H = 64
W = 64
T = 120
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
STEP_SCALE = 1.0
STEP_CLIP = None
MODEL_B_CHECKPOINT_TAG = "latent_traj_sharedae_t120_v1"
CHAIN_PLOT_IDXS = [0, 1, 2]
CHAIN_PLOT_SLICE_CURR = 5
CHAIN_PLOT_SLICE_NEXT = 6

A_START_X = 1e-4
A_END_X = 6e-3
A_START_ALPHA = 1e-5
A_END_ALPHA = 1.5e-3

SDF_AE_LATENT_H = 16
SDF_AE_LATENT_W = 16
SDF_AE_LATENT_CHANNELS = 4
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 120
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_CHECKPOINT_TAG = "64x64_spatial16x16x4_v1_basemse"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True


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


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()


class TrajectoryNextDataset(Dataset):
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


def train_or_load_model_b(
    unet,
    sampler,
    sdf_model,
    train_loader,
    val_loader,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }

    if SAVE_DIFFUSION_CHECKPOINT and checkpoint_path.exists():
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        return history

    opt = torch.optim.Adam(unet.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        print(epoch if epoch == 1 else f",{epoch}", end="")
        sys.stdout.flush()
        unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for x_curr, c_batch, x_next in train_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            x_next = x_next.to(device).float()
            with torch.no_grad():
                x0_cond = sdf_model.encode_sdf(x_curr)
                x_0 = sdf_model.encode_sdf(x_next)
            alpha_0 = c_batch[:, 3:4]
            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)

        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0
        with torch.no_grad():
            for x_curr, c_batch, x_next in val_loader:
                x_curr = x_curr.to(device).float()
                c_batch = c_batch.to(device).float()
                x_next = x_next.to(device).float()
                x0_cond = sdf_model.encode_sdf(x_curr)
                x_0 = sdf_model.encode_sdf(x_next)
                alpha_0 = c_batch[:, 3:4]
                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()

                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                total_loss, loss_x, loss_alpha = sampler.loss(
                    x_noise=x_noise,
                    x_noise_pred=x_noise_pred,
                    alpha_noise=alpha_noise,
                    alpha_noise_pred=alpha_noise_pred,
                    return_components=True,
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)

    print()

    if SAVE_DIFFUSION_CHECKPOINT:
        torch.save(unet.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return history


@torch.no_grad()
def run_iterative_optimization_b(model, sampler, sdf_model, x_seed, c, max_steps=20):
    x_curr = x_seed.clone()
    trajectory = [x_curr.clone()]
    alpha_final = c[:, 3:4].clone()

    for _ in range(max_steps):
        curr_latent = sdf_model.encode_sdf(x_curr)
        next_latent, alpha_final = sampler.sample(model=model, x0_cond=curr_latent, c=c, alpha_start=None)
        x_curr, _, _ = sdf_model.decode_z(next_latent)
        trajectory.append(x_curr.clone())

    return x_curr, alpha_final, trajectory


def test_evaluation_b(unet, sampler, sdf_model, test_loader, device: str):
    unet.eval()
    sdf_model.eval()
    test_total = 0.0
    test_x = 0.0
    test_alpha = 0.0
    n_test = 0

    with torch.no_grad():
        for x_curr, c_batch, x_next in test_loader:
            x_curr = x_curr.to(device).float()
            c_batch = c_batch.to(device).float()
            x_next = x_next.to(device).float()
            x0_cond = sdf_model.encode_sdf(x_curr)
            x_0 = sdf_model.encode_sdf(x_next)
            alpha_0 = c_batch[:, 3:4]

            bs = x_curr.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)
            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )
            test_total += loss.item() * bs
            test_x += loss_x.item() * bs
            test_alpha += loss_alpha.item() * bs
            n_test += bs

    return {
        "test_total_loss": test_total / max(1, n_test),
        "test_latent_noise_loss": test_x / max(1, n_test),
        "test_alpha_noise_loss": test_alpha / max(1, n_test),
        "n_test": int(n_test),
    }


def evaluate_block_b(
    unet,
    sampler,
    sdf_model,
    init_sdf_np,
    first_next_sdf_np,
    final_sdf_np,
    c_np,
    inference_steps_np,
    device: str,
    spec,
    sdf_to_airfoil_points_xy,
    batch_size: int = 32,
):
    unet.eval()
    sdf_model.eval()

    step_mse_sum = 0.0
    step_mae_sum = 0.0
    init_sdf_mse_sum = 0.0
    init_sdf_mae_sum = 0.0
    final_sdf_mse_sum = 0.0
    final_sdf_mae_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    improved_over_init_count = 0
    relative_improvement_sum = 0.0
    n_gen = 0
    contour_ok = 0
    optimizer_steps_total = 0
    geom_gen_list = []
    geom_true_list = []
    rows = []
    sdf_numel = int(np.prod(init_sdf_np.shape[1:]))

    for start in range(0, len(init_sdf_np), batch_size):
        end = min(start + batch_size, len(init_sdf_np))
        x_init = torch.from_numpy(np.asarray(init_sdf_np[start:end], dtype=np.float32)).to(device)
        x_first_next = torch.from_numpy(np.asarray(first_next_sdf_np[start:end], dtype=np.float32)).to(device)
        x_final = torch.from_numpy(np.asarray(final_sdf_np[start:end], dtype=np.float32)).to(device)
        c_batch = torch.from_numpy(np.asarray(c_np[start:end], dtype=np.float32)).to(device)
        inference_steps_batch = np.asarray(inference_steps_np[start:end], dtype=np.int64)

        for local_idx in range(end - start):
            single_init = x_init[local_idx:local_idx + 1]
            single_first_next = x_first_next[local_idx:local_idx + 1]
            single_final = x_final[local_idx:local_idx + 1]
            single_c = c_batch[local_idx:local_idx + 1]
            rollout_steps = max(1, min(int(inference_steps_batch[local_idx]), MAX_INFERENCE_STEPS))

            final_pred, alpha_final, trajectory = run_iterative_optimization_b(
                model=unet,
                sampler=sampler,
                sdf_model=sdf_model,
                x_seed=single_init,
                c=single_c,
                max_steps=rollout_steps,
            )
            pred_step = trajectory[1] - trajectory[0] if len(trajectory) > 1 else torch.zeros_like(single_init)
            used_steps = max(0, len(trajectory) - 1)
            true_step = single_first_next - single_init

            step_mse_sum += F.mse_loss(pred_step, true_step, reduction="sum").item()
            step_mae_sum += F.l1_loss(pred_step, true_step, reduction="sum").item()
            init_sdf_mse_sum += F.mse_loss(single_init, single_final, reduction="sum").item()
            init_sdf_mae_sum += F.l1_loss(single_init, single_final, reduction="sum").item()
            final_sdf_mse_sum += F.mse_loss(final_pred, single_final, reduction="sum").item()
            final_sdf_mae_sum += F.l1_loss(final_pred, single_final, reduction="sum").item()
            alpha_true = single_c[:, 3:4]
            aoa_mae_sum += F.l1_loss(alpha_final.view(1, 1), alpha_true, reduction="sum").item()
            aoa_rmse_sum += F.mse_loss(alpha_final.view(1, 1), alpha_true, reduction="sum").item()
            optimizer_steps_total += used_steps

            init_target_l1 = F.l1_loss(single_init, single_final, reduction="mean").item()
            gen_target_l1 = F.l1_loss(final_pred, single_final, reduction="mean").item()
            init_target_mse = F.mse_loss(single_init, single_final, reduction="mean").item()
            gen_target_mse = F.mse_loss(final_pred, single_final, reduction="mean").item()
            gen_closer_than_init = gen_target_l1 < init_target_l1
            improved_over_init_count += int(gen_closer_than_init)
            relative_improvement_sum += 1.0 - (gen_target_l1 / max(init_target_l1, 1e-8))

            final_pred_np = final_pred.detach().cpu().numpy()
            x_final_np = single_final.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()
            global_idx = start + local_idx
            pts_gen = sdf_to_airfoil_points_xy(final_pred_np[0], spec=spec, level=0.0, min_points=10, upsample_factor=8, return_all_contours=False)
            pts_true = sdf_to_airfoil_points_xy(x_final_np[0], spec=spec, level=0.0, min_points=10, upsample_factor=8, return_all_contours=False)
            stats_gen = airfoil_statistics(pts_gen)
            stats_true = airfoil_statistics(pts_true)
            if stats_gen is not None:
                contour_ok += 1
                geom_gen_list.append(stats_gen)
            if stats_true is not None:
                geom_true_list.append(stats_true)

            rows.append({
                "sample_index": global_idx,
                "aoa_true": float(alpha_true_np[0]),
                "aoa_pred": float(alpha_final_np[0]),
                "geom_gen_ok": stats_gen is not None,
                "geom_true_ok": stats_true is not None,
                "contour_extraction_ok": stats_gen is not None,
                "optimizer_steps_used": used_steps,
                "step_compression": int(STEP_COMPRESSION),
                "sdf_mae": float(gen_target_l1),
                "sdf_mse": float(gen_target_mse),
                "gen_closer_than_init": bool(gen_closer_than_init),
                "relative_distance_improvement": float(1.0 - (gen_target_l1 / max(init_target_l1, 1e-8))),
            })

        n_gen += end - start

    metrics = {
        "generated_samples": int(n_gen),
        "sdf_mse": float(final_sdf_mse_sum / (n_gen * sdf_numel)),
        "sdf_mae": float(final_sdf_mae_sum / (n_gen * sdf_numel)),
        "init_to_target_sdf_mse_distance": float(init_sdf_mse_sum / (n_gen * sdf_numel)),
        "init_to_target_sdf_l1_distance": float(init_sdf_mae_sum / (n_gen * sdf_numel)),
        "gen_to_target_sdf_mse_distance": float(final_sdf_mse_sum / (n_gen * sdf_numel)),
        "gen_to_target_sdf_l1_distance": float(final_sdf_mae_sum / (n_gen * sdf_numel)),
        "gen_closer_than_init_rate": float(improved_over_init_count / n_gen),
        "mean_relative_distance_improvement": float(relative_improvement_sum / n_gen),
        "aoa_mae": float(aoa_mae_sum / n_gen),
        "aoa_rmse": float((aoa_rmse_sum / n_gen) ** 0.5),
        "contour_extraction_success_rate": float(contour_ok / n_gen),
        "step_mse": float(step_mse_sum / (n_gen * sdf_numel)),
        "step_mae": float(step_mae_sum / (n_gen * sdf_numel)),
        "avg_optimizer_steps_used": float(optimizer_steps_total / n_gen),
        "airfoil_statistics_generated_vs_true": {
            "max_thickness_generated": mean_stat(geom_gen_list, "max_thickness"),
            "max_thickness_true": mean_stat(geom_true_list, "max_thickness"),
            "mean_thickness_generated": mean_stat(geom_gen_list, "mean_thickness"),
            "mean_thickness_true": mean_stat(geom_true_list, "mean_thickness"),
            "x_max_thickness_generated": mean_stat(geom_gen_list, "x_max_thickness"),
            "x_max_thickness_true": mean_stat(geom_true_list, "x_max_thickness"),
            "max_camber_abs_generated": mean_stat(geom_gen_list, "max_camber_abs"),
            "max_camber_abs_true": mean_stat(geom_true_list, "max_camber_abs"),
            "mean_camber_generated": mean_stat(geom_gen_list, "mean_camber"),
            "mean_camber_true": mean_stat(geom_true_list, "mean_camber"),
        },
    }
    return metrics, rows


def plot_true_vs_generated_airfoils_b(
    init_sdf,
    opt_sdf,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    n_samples: int = 4,
    seed: int = 42,
):
    n_samples = max(1, min(n_samples, len(opt_sdf)))
    idx = np.random.RandomState(seed).choice(len(opt_sdf), size=n_samples, replace=False)
    init_sample = np.asarray(init_sdf[idx], dtype=np.float32)
    target_sample = np.asarray(opt_sdf[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x_seed = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    gen_list = []
    alpha_list = []
    with torch.no_grad():
        for i in range(n_samples):
            final_pred, alpha_final, _ = run_iterative_optimization_b(
                model=unet,
                sampler=sampler,
                sdf_model=sdf_model,
                x_seed=x_seed[i:i + 1],
                c=c_tensor[i:i + 1],
                max_steps=MAX_INFERENCE_STEPS,
            )
            gen_list.append(final_pred[0].detach().cpu().numpy())
            alpha_list.append(float(alpha_final[0, 0].detach().cpu().item()))

    gen_np = np.asarray(gen_list, dtype=np.float32)
    text_overlays = []
    for row in range(n_samples):
        text_overlays.append([
            "",
            "",
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_list[row]:.3f}",
        ])
    _plot_airfoil_columns(
        columns=[init_sample, target_sample, gen_np],
        titles=["initial", "target final", "generated final"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )


def main(prepared):
    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = resolve_data_dir(repo_root, OPT_DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_b")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "checkpoints" / "model_b")
    shared_ae_dir = ensure_dir(repo_root / "checkpoints" / "shared_latent_ae")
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

        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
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

        train_dataset = TrajectoryNextDataset(
            train_trajectory["pair_curr_sdf_np"][train_idx],
            train_trajectory["pair_next_sdf_np"][train_idx],
            train_trajectory["pair_conditions_np"][train_idx],
        )
        val_dataset = TrajectoryNextDataset(
            val_trajectory["pair_curr_sdf_np"],
            val_trajectory["pair_next_sdf_np"],
            val_trajectory["pair_conditions_np"],
        )
        test_dataset = TrajectoryNextDataset(
            test_trajectory["pair_curr_sdf_np"],
            test_trajectory["pair_next_sdf_np"],
            test_trajectory["pair_conditions_np"],
        )
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_dataset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        sdf_model = SDF.SpatialSDFAutoencoder(
            H=H,
            W=W,
            latent_channels=SDF_AE_LATENT_CHANNELS,
            latent_h=SDF_AE_LATENT_H,
            latent_w=SDF_AE_LATENT_W,
            channels=SDF_AE_CHANNELS,
        ).to(device)

        latent_shared.SDF_AE_EPOCHS = SDF_AE_EPOCHS
        latent_shared.SDF_AE_BATCH_SIZE = SDF_AE_BATCH_SIZE
        latent_shared.SDF_AE_LR = SDF_AE_LR
        latent_shared.SDF_AE_NEAR_ZERO_THRESHOLD = SDF_AE_NEAR_ZERO_THRESHOLD
        latent_shared.SDF_AE_NEAR_ZERO_WEIGHT = SDF_AE_NEAR_ZERO_WEIGHT

        ae_checkpoint_path = shared_ae_dir / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        ae_history_path = shared_ae_dir / f"sdf_ae_history_{SDF_AE_CHECKPOINT_TAG}.json"
        sdf_model, ae_history = latent_shared.train_or_load_sdf_autoencoder(
            sdf_model=sdf_model,
            train_sdf_np=sdf_train_np,
            val_sdf_np=sdf_val_np,
            checkpoint_path=ae_checkpoint_path,
            history_path=ae_history_path,
            device=device,
            save_checkpoint=SAVE_AE_CHECKPOINT,
        )
        save_json(ae_history, metrics_dir / "sdf_ae_history_b.json")
        save_json(latent_shared.evaluate_sdf_autoencoder(sdf_model, sdf_test_np, device=device), metrics_dir / "sdf_ae_test_metrics_b.json")

        unet = unet2D_a.SpatialLatentUNetAoAInit_a(
            latent_channels=SDF_AE_LATENT_CHANNELS,
            c_dim=train_trajectory["pair_conditions_np"].shape[1],
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        sampler = sampler2D_a.SpatialSampler_AoA_a(
            T=T,
            start_x=A_START_X,
            end_x=A_END_X,
            start_alpha=A_START_ALPHA,
            end_alpha=A_END_ALPHA,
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
            sdf_model=sdf_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
            device=device,
        )
        save_json(history, metrics_dir / "training_history_b.json")

        test_metrics = test_evaluation_b(unet, sampler, sdf_model, test_loader, device)
        save_json(test_metrics, metrics_dir / "test_noise_metrics_b.json")
        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_b.png")

        block_metrics, rows = evaluate_block_b(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            init_sdf_np=test_trajectory["case_init_sdf_np"],
            first_next_sdf_np=test_trajectory["case_first_next_sdf_np"],
            final_sdf_np=test_trajectory["case_final_sdf_np"],
            c_np=test_trajectory["case_conditions_np"],
            inference_steps_np=test_trajectory["case_inference_steps_np"],
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            batch_size=BATCH_SIZE,
        )
        save_json(block_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_b.json")
        save_json(block_metrics, metrics_dir / "generation_metrics_b.json")
        save_rows_to_csv(rows, metrics_dir / "block_a_airfoil_statistics_per_sample_b.csv")

        if SAVE_DIFFUSION_PLOTS:
            plot_true_vs_generated_airfoils_b(
                init_sdf=test_trajectory["case_init_sdf_np"],
                opt_sdf=test_trajectory["case_final_sdf_np"],
                c_test=test_trajectory["case_conditions_np"],
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_b.png",
                n_samples=4,
                seed=SEED,
            )
            pair_mask = (
                (test_trajectory["pair_slice_curr_np"] == CHAIN_PLOT_SLICE_CURR)
                & (test_trajectory["pair_slice_next_np"] == CHAIN_PLOT_SLICE_NEXT)
            )
            pair_indices = np.where(pair_mask)[0]
            if len(pair_indices) == 0:
                pair_indices = np.arange(min(len(test_trajectory["pair_curr_sdf_np"]), len(CHAIN_PLOT_IDXS)))
            chain_paths = []
            for out_idx, pair_idx in enumerate(pair_indices[: len(CHAIN_PLOT_IDXS)]):
                chain_path = plot_dir / f"latent_chain_b_idx{int(pair_idx):03d}.png"
                plot_latent_chain_b(
                    current_sdf=test_trajectory["pair_curr_sdf_np"],
                    c_test=test_trajectory["pair_conditions_np"],
                    sdf_model=sdf_model,
                    sampler=sampler,
                    unet=unet,
                    spec=spec,
                    sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                    plot_dir=plot_dir,
                    device=device,
                    filename=chain_path.name,
                    idx=int(pair_idx),
                    seed=SEED + out_idx,
                )
                chain_paths.append(chain_path)

            stack_pngs_vertical(
                chain_paths,
                plot_dir / "latent_chain_b.png",
                delete_sources=True,
            )

        save_json({
            "data_dir": str(data_dir),
            "train_fraction": TRAIN_FRACTION,
            "n_train_fraction": n_train_fraction,
            "checkpoint_path": str(checkpoint_path),
            "ae_checkpoint_path": str(ae_checkpoint_path),
            "n_train_pairs_total": int(train_trajectory["num_pairs"]),
            "n_val_pairs_total": int(val_trajectory["num_pairs"]),
            "n_test_pairs_total": int(test_trajectory["num_pairs"]),
            "n_test_cases_total": int(test_trajectory["num_cases"]),
            "seed": SEED,
            "step_compression": STEP_COMPRESSION,
            "max_inference_steps": MAX_INFERENCE_STEPS,
            "checkpoint_tag": MODEL_B_CHECKPOINT_TAG,
            "latent_shape": [SDF_AE_LATENT_CHANNELS, SDF_AE_LATENT_H, SDF_AE_LATENT_W],
        }, output_dir / "run_metadata.json")
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
