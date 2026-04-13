from __future__ import annotations

import json
import platform
import random
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

if __package__:
    from .components import CST, SDF, sampler1D_a, unet1D_a
    from .metrics import evaluate_block_a_latent_new, test_evaluation_latent_new
    from .plotting.plotting_a import (
        plot_forward_diffusion_a_new,
        plot_latent_chain_a_new,
        plot_reverse_diffusion_a_new,
        plot_sdf_autoencoder_reconstructions,
        plot_sdf_test_samples,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a_new,
    )
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import CST, SDF, sampler1D_a, unet1D_a
    from metrics import evaluate_block_a_latent_new, test_evaluation_latent_new
    from plotting.plotting_a import (
        plot_forward_diffusion_a_new,
        plot_latent_chain_a_new,
        plot_reverse_diffusion_a_new,
        plot_sdf_autoencoder_reconstructions,
        plot_sdf_test_samples,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a_new,
    )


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
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def collect_rng_state(device: str) -> dict:
    state = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if device == "cuda" and torch.cuda.is_available():
        state["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def build_repro_metadata(device: str) -> dict:
    meta = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": device,
        "seed": SEED,
        "python_version": sys.version,
        "python_executable": sys.executable,
        "torch_module_path": str(Path(torch.__file__).resolve()),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
    }
    if device == "cuda" and torch.cuda.is_available():
        meta["cuda_device_name"] = torch.cuda.get_device_name(0)
        meta["cuda_version"] = torch.version.cuda
    return meta


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None
DEVICE = "auto"

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 200
LR = 5e-4
T = 150
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = True
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True

CONDITIONING_MODE = "no_alpha_anywhere"
ALPHA_LOSS_WEIGHT = 0.5
ALPHA_LOSS_TYPE = "mse"
ALPHA_PENALTY_WEIGHT = 1e-5
RUN_TAG = "cst_v2_no_alpha_anywhere_mse_aw0p5_ap1e-05_T150_endx0p05_lr0p0005_ep200_r0"
MODEL_A_NEW_CHECKPOINT_TAG = RUN_TAG
A_NEW_START_X = 1e-4
A_NEW_END_X = 5e-2
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1e-2

CST_N_COEFF = 12
CST_HIDDEN = (512, 256, 128)
CST_BOTTLENECK_DIM = 3
CST_BOTTLENECK_HIDDEN = 64
CST_AE_EPOCHS = 300
CST_AE_BATCH_SIZE = 64
CST_AE_LR = 1e-3
CST_AE_GRAD_CLIP = 1.0
CST_AE_REG_FAC = 1e-6
CST_AE_CHECKPOINT_TAG = "cst12_spatial3_v2"
LATENT_REPEAT_DIM = 30


class AirfoilPairConditionDataset(Dataset):
    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        conditions_np: np.ndarray,
        init_sdf_cache_path: Path,
        target_sdf_cache_path: Path,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)
        self.init_sdf_cache_path = Path(init_sdf_cache_path)
        self.target_sdf_cache_path = Path(target_sdf_cache_path)
        self._init_sdf_np = None
        self._target_sdf_np = None

    def _ensure_sdf_open(self):
        if self._init_sdf_np is None:
            self._init_sdf_np = np.load(self.init_sdf_cache_path, mmap_mode="r")
        if self._target_sdf_np is None:
            self._target_sdf_np = np.load(self.target_sdf_cache_path, mmap_mode="r")

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        self._ensure_sdf_open()
        x_init = torch.from_numpy(self.init_airfoils_np[idx].copy())
        x_target = torch.from_numpy(self.target_airfoils_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        init_sdf = torch.from_numpy(np.asarray(self._init_sdf_np[idx], dtype=np.float32))
        target_sdf = torch.from_numpy(np.asarray(self._target_sdf_np[idx], dtype=np.float32))
        return x_init, x_target, c, init_sdf, target_sdf


class ConditioningModeWrapper(nn.Module):
    def __init__(self, base_unet: nn.Module, conditioning_mode: str):
        super().__init__()
        self.base_unet = base_unet
        self.conditioning_mode = conditioning_mode

    def _transform(self, alpha, c):
        alpha_in = alpha
        c_in = c

        if self.conditioning_mode in {"zero_alpha_in_c", "no_alpha_anywhere"} and c.shape[1] >= 4:
            c_in = c.clone()
            c_in[:, 3] = 0.0

        if self.conditioning_mode in {"no_alpha_input", "no_alpha_anywhere"}:
            alpha_in = torch.zeros_like(alpha)

        return alpha_in, c_in

    def forward(self, x, alpha, c, x0, t):
        alpha_in, c_in = self._transform(alpha, c)
        return self.base_unet(x, alpha_in, c_in, x0, t)


def train_or_load_cst_autoencoder(
    cst_model,
    train_xy_np,
    val_xy_np,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
    save_checkpoint: bool = True,
):
    if checkpoint_path.exists():
        print(f"Loading local CST AE checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        cst_model.load_state_dict(state_dict)
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        else:
            history = {"train": [], "val": []}
        return cst_model, history

    cst_model, history, _ = CST.CSTAutoencoder.train_model(
        model=cst_model,
        train_np=train_xy_np,
        val_np=val_xy_np,
        epochs=CST_AE_EPOCHS,
        batch_size=CST_AE_BATCH_SIZE,
        lr=CST_AE_LR,
        reg_fac=CST_AE_REG_FAC,
        device=device,
        grad_clip=CST_AE_GRAD_CLIP,
        verbose_every=10,
    )
    if save_checkpoint:
        torch.save(cst_model.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return cst_model, history


def evaluate_cst_autoencoder(cst_model, x_np, sdf_np, spec, device: str, batch_size: int = 128):
    cst_model.eval()
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    sdf_mse_sum = 0.0
    sdf_mae_sum = 0.0
    n_items = 0

    with torch.no_grad():
        for start in range(0, len(x_np), batch_size):
            end = min(start + batch_size, len(x_np))
            x_batch = torch.from_numpy(np.asarray(x_np[start:end], dtype=np.float32)).to(device)
            target_sdf = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            z = cst_model.encode(x_batch)
            recon_xy, _, _ = cst_model.decode_z(z)
            recon_sdf_np = SDF.batch_airfoils_to_sdf(recon_xy.detach().cpu().numpy().astype(np.float32), spec, verbose=False)
            recon_sdf = torch.from_numpy(recon_sdf_np).to(device)

            xy_mse_sum += F.mse_loss(recon_xy, x_batch, reduction="sum").item()
            xy_mae_sum += F.l1_loss(recon_xy, x_batch, reduction="sum").item()
            sdf_mse_sum += F.mse_loss(recon_sdf, target_sdf, reduction="sum").item()
            sdf_mae_sum += F.l1_loss(recon_sdf, target_sdf, reduction="sum").item()
            n_items += int(x_batch.shape[0])

    xy_numel = n_items * int(np.prod(x_np.shape[1:]))
    sdf_numel = n_items * int(np.prod(sdf_np.shape[1:]))
    return {
        "recon_mse": float(sdf_mse_sum / sdf_numel),
        "recon_mae": float(sdf_mae_sum / sdf_numel),
        "xy_recon_mse": float(xy_mse_sum / xy_numel),
        "xy_recon_mae": float(xy_mae_sum / xy_numel),
        "recon_valid_sdf_rate": 1.0,
        "n_test": int(n_items),
    }


def compute_alpha_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=0.25)
    return F.mse_loss(pred, target)


def train_ddm_config(wrapper_unet, sampler, cst_model, train_loader, val_loader, device: str):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=LR)
    best_val_total = float("inf")

    for epoch in range(1, EPOCHS + 1):
        print(epoch if epoch == 1 else f",{epoch}", end="")
        sys.stdout.flush()

        wrapper_unet.train()
        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for x_init_batch, x_target_batch, c_batch, _, _ in train_loader:
            x_init_batch = x_init_batch.to(device).float()
            x_target_batch = x_target_batch.to(device).float()
            c_batch = c_batch.to(device).float()
            with torch.no_grad():
                x0_cond_vec = cst_model.encode_ddm(x_init_batch)
                x_0_vec = cst_model.encode_ddm(x_target_batch)
                x0_cond = x0_cond_vec.unsqueeze(-1).repeat(1, 1, LATENT_REPEAT_DIM)
                x_0 = x_0_vec.unsqueeze(-1).repeat(1, 1, LATENT_REPEAT_DIM)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)

            x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, ALPHA_LOSS_TYPE)
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)

        wrapper_unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0

        with torch.no_grad():
            for x_init_batch, x_target_batch, c_batch, _, _ in val_loader:
                x_init_batch = x_init_batch.to(device).float()
                x_target_batch = x_target_batch.to(device).float()
                c_batch = c_batch.to(device).float()
                x0_cond_vec = cst_model.encode_ddm(x_init_batch)
                x_0_vec = cst_model.encode_ddm(x_target_batch)
                x0_cond = x0_cond_vec.unsqueeze(-1).repeat(1, 1, LATENT_REPEAT_DIM)
                x_0 = x_0_vec.unsqueeze(-1).repeat(1, 1, LATENT_REPEAT_DIM)
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)

                loss_x = F.mse_loss(x_noise_pred, x_noise)
                loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, ALPHA_LOSS_TYPE)
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)
        best_val_total = min(best_val_total, history["val_total"][-1])

    print()
    return history, opt, best_val_total


def main(prepared):
    script_path = Path(__file__).resolve()
    local_root = script_path.parent
    output_dir = ensure_dir(Path(OUTPUT_DIR) if OUTPUT_DIR else local_root / "outputs" / "frac100")
    checkpoint_dir = ensure_dir(Path(CHECKPOINT_DIR) if CHECKPOINT_DIR else local_root / "checkpoints")
    plot_dir = ensure_dir(output_dir / "plots")
    sdf_test_plot_dir = ensure_dir(plot_dir / "sdf_test")
    metrics_dir = ensure_dir(output_dir / "metrics")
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
            if not torch.cuda.is_available():
                raise RuntimeError("Requested cuda for model_kandidat1_1_cst, but CUDA is not available.")
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        init_airfoils_train_np = prepared["init_airfoils_train_np"]
        target_airfoils_train_np = prepared["target_airfoils_train_np"]
        init_airfoils_val_np = prepared["init_airfoils_val_np"]
        target_airfoils_val_np = prepared["target_airfoils_val_np"]
        init_airfoils_test_np = prepared["init_airfoils_test_np"]
        target_airfoils_test_np = prepared["target_airfoils_test_np"]
        c_train_np = prepared["c_train_np"]
        c_val_np = prepared["c_val_np"]
        c_test_np = prepared["c_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_init_train = prepared["cache_init_train"]
        cache_target_train = prepared["cache_target_train"]
        cache_init_val = prepared["cache_init_val"]
        cache_target_val = prepared["cache_target_val"]
        cache_init_test = prepared["cache_init_test"]
        cache_target_test = prepared["cache_target_test"]

        save_json(spec_dict, metrics_dir / "sdf_spec_a_new.json")

        train_dataset = AirfoilPairConditionDataset(
            init_airfoils_train_np,
            target_airfoils_train_np,
            c_train_np,
            cache_init_train,
            cache_target_train,
        )
        val_dataset = AirfoilPairConditionDataset(
            init_airfoils_val_np,
            target_airfoils_val_np,
            c_val_np,
            cache_init_val,
            cache_target_val,
        )
        test_dataset = AirfoilPairConditionDataset(
            init_airfoils_test_np,
            target_airfoils_test_np,
            c_test_np,
            cache_init_test,
            cache_target_test,
        )

        n_train_total = len(train_dataset)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction].tolist()
        train_subset = Subset(train_dataset, train_idx)

        loader_generator = torch.Generator()
        loader_generator.manual_seed(SEED)
        train_loader = DataLoader(
            train_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=len(train_subset) >= BATCH_SIZE,
            generator=loader_generator,
        )
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        n_points = int(target_airfoils_train_np.shape[2])
        cst_model = CST.CSTAutoencoder(
            n_coeff=CST_N_COEFF,
            n_data_points=n_points,
            hidden=CST_HIDDEN,
            learn_te_thickness=True,
            compress_latent=True,
            bottleneck_dim=CST_BOTTLENECK_DIM,
            bottleneck_hidden=CST_BOTTLENECK_HIDDEN,
        ).to(device)

        ae_root = ensure_dir(checkpoint_dir / "shared_ae")
        ae_checkpoint_path = ae_root / f"cst_ae_{CST_AE_CHECKPOINT_TAG}.pt"
        ae_history_path = ae_root / f"cst_ae_history_{CST_AE_CHECKPOINT_TAG}.json"
        target_sdf_test_np = np.load(cache_target_test, mmap_mode="r")

        cst_model, ae_history = train_or_load_cst_autoencoder(
            cst_model=cst_model,
            train_xy_np=target_airfoils_train_np,
            val_xy_np=target_airfoils_val_np,
            checkpoint_path=ae_checkpoint_path,
            history_path=ae_history_path,
            device=device,
            save_checkpoint=SAVE_AE_CHECKPOINT,
        )
        save_json(ae_history, metrics_dir / "sdf_ae_history_a_new.json")

        ae_test_metrics = evaluate_cst_autoencoder(cst_model, target_airfoils_test_np, target_sdf_test_np, spec, device=device)
        save_json(ae_test_metrics, metrics_dir / "sdf_ae_test_metrics_a_new.json")

        base_unet = unet1D_a.SimpleUNetAoAInit(
            N_dim=LATENT_REPEAT_DIM,
            x_channels=CST_BOTTLENECK_DIM,
            c_dim=4,
            hidden_dim=96,
            time_dim=64,
            cond_dim=48,
        ).to(device)
        unet = ConditioningModeWrapper(base_unet, CONDITIONING_MODE).to(device)
        sampler = sampler1D_a.SimpleSampler_AoA(
            T=T,
            start_x=A_NEW_START_X,
            end_x=A_NEW_END_X,
            start_alpha=A_NEW_START_ALPHA,
            end_alpha=A_NEW_END_ALPHA,
            device=device,
        )

        checkpoint_path = checkpoint_dir / f"model_a_unet_{MODEL_A_NEW_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_a_unet_history_{MODEL_A_NEW_CHECKPOINT_TAG}.json"

        if checkpoint_path.exists():
            print(f"Loading local CST DDM checkpoint: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device)
            unet.load_state_dict(state_dict)
            if history_path.exists():
                with open(history_path, "r", encoding="utf-8") as f:
                    history = json.load(f)
            else:
                history = {
                    "train_total": [],
                    "train_latent": [],
                    "train_alpha": [],
                    "val_total": [],
                    "val_latent": [],
                    "val_alpha": [],
                }
            best_val_total = float(np.min(history.get("val_total", [float('nan')])))
        else:
            history, optimizer, best_val_total = train_ddm_config(unet, sampler, cst_model, train_loader, val_loader, device)
            if SAVE_DIFFUSION_CHECKPOINT:
                torch.save(unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
                torch.save(
                    {
                        "epoch": EPOCHS,
                        "model_state_dict": unet.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "history": history,
                        "rng_state": collect_rng_state(device),
                    },
                    checkpoint_dir / f"resume_checkpoint_final_{MODEL_A_NEW_CHECKPOINT_TAG}.pt",
                )

        pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)
        save_json(history, metrics_dir / "training_history_a_new.json")

        test_metrics = test_evaluation_latent_new(
            unet=unet,
            sampler=sampler,
            cst_model=cst_model,
            test_loader=test_loader,
            device=device,
            T=T,
            latent_repeat_dim=LATENT_REPEAT_DIM,
        )
        save_json(test_metrics, metrics_dir / "test_noise_metrics_a_new.json")

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {"train_total": history["train_total"], "val_total": history["val_total"]}
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_a_new.png")

        block_a_metrics, airfoil_stats_df = evaluate_block_a_latent_new(
            unet=unet,
            sampler=sampler,
            cst_model=cst_model,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_utils=SDF,
            latent_repeat_dim=LATENT_REPEAT_DIM,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_a_new.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_a_new.json")
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)
        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        torch.save(collect_rng_state(device), output_dir / "rng_state_final.pt")

        if SAVE_DIFFUSION_PLOTS:
            plot_sdf_autoencoder_reconstructions(
                x_batch=target_airfoils_test_np,
                cst_model=cst_model,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="sdf_ae_reconstructions_a_new.png",
                seed=SEED,
            )
            plot_sdf_test_samples(
                x_batch=target_airfoils_test_np,
                plot_dir=sdf_test_plot_dir,
                n_samples=5,
                seed=SEED,
                prefix="target_sdf_test_a_new",
            )
            plot_forward_diffusion_a_new(
                target_airfoils_xy=target_airfoils_val_np,
                cst_model=cst_model,
                sampler=sampler,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="forward_diffusion_sdf_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(target_airfoils_val_np) - 1),
                latent_repeat_dim=LATENT_REPEAT_DIM,
                seed=SEED,
            )
            plot_true_vs_generated_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_test=c_test_np,
                cst_model=cst_model,
                sampler=sampler,
                unet=unet,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 139, 119, 42],
                latent_repeat_dim=LATENT_REPEAT_DIM,
            )
            plot_latent_chain_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                c_test=c_test_np,
                cst_model=cst_model,
                sampler=sampler,
                unet=unet,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="latent_chain_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(init_airfoils_test_np) - 1),
                latent_repeat_dim=LATENT_REPEAT_DIM,
            )
            plot_reverse_diffusion_a_new(
                init_airfoils_xy=init_airfoils_val_np,
                target_airfoils_xy=target_airfoils_val_np,
                c_val=c_val_np,
                cst_model=cst_model,
                sampler=sampler,
                unet=unet,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="reverse_diffusion_sdf_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(init_airfoils_val_np) - 1),
                latent_repeat_dim=LATENT_REPEAT_DIM,
            )

        save_json(
            {
                "train_fraction": TRAIN_FRACTION,
                "n_train_fraction": n_train_fraction,
                "checkpoint_path": str(checkpoint_path),
                "ae_checkpoint_path": str(ae_checkpoint_path),
                "latent_repeat_dim": LATENT_REPEAT_DIM,
                "cst_n_coeff": CST_N_COEFF,
                "cst_bottleneck_dim": CST_BOTTLENECK_DIM,
                "best_val_total": best_val_total,
            },
            output_dir / "run_summary.json",
        )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
