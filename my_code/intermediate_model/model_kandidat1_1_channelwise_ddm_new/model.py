from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

if __package__:
    from .components import SDF, sampler2D_a, unet2D_a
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
    from components import SDF, sampler2D_a, unet2D_a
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


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 200
LR = 4e-4
H = 64
W = 64
T = 150
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = True
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True

CONDITIONING_MODE = "no_alpha_anywhere"
ALPHA_LOSS_WEIGHT = 0.5
ALPHA_PENALTY_WEIGHT = 0.0
RUN_TAG = "no_alpha_anywhere_aw0p5_ap0p0_T150_endx0p0065_lr4e-4_ep200_channelwise"
MODEL_A_NEW_CHECKPOINT_TAG = RUN_TAG
CHANNEL_FOCUS_WEIGHTS = [
    [3.0, 1.0, 1.0, 1.0],
    [1.0, 3.0, 1.0, 1.0],
    [1.0, 1.0, 3.0, 1.0],
    [1.0, 1.0, 1.0, 3.0],
]
A_NEW_START_X = 1e-4
A_NEW_END_X = 6.5e-3
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1.5e-3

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

SOURCE_SWEEP_NAME = "ddm_model_a_alpha_study_200"


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def resolve_source_shared_ae_path(repo_root: Path) -> Path | None:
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


class AirfoilPairConditionSDFDataset(Dataset):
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


class ChannelwiseEnsembleWrapper(nn.Module):
    def __init__(self, wrappers: list[nn.Module], focus_channels: list[int]):
        super().__init__()
        self.wrappers = nn.ModuleList(wrappers)
        self.focus_channels = list(focus_channels)

    def forward(self, x, alpha, c, x0, t):
        latent_preds = []
        alpha_preds = []
        for wrapper in self.wrappers:
            x_noise_pred, alpha_noise_pred = wrapper(x, alpha, c, x0, t)
            latent_preds.append(x_noise_pred)
            alpha_preds.append(alpha_noise_pred)

        combined = torch.zeros_like(latent_preds[0])
        assigned = torch.zeros(combined.shape[1], device=combined.device, dtype=torch.bool)
        for focus_channel, pred in zip(self.focus_channels, latent_preds):
            combined[:, focus_channel:focus_channel + 1] = pred[:, focus_channel:focus_channel + 1]
            assigned[focus_channel] = True

        if not torch.all(assigned):
            stacked = torch.stack(latent_preds, dim=0).mean(dim=0)
            for ch in range(combined.shape[1]):
                if not bool(assigned[ch]):
                    combined[:, ch:ch + 1] = stacked[:, ch:ch + 1]

        alpha_out = torch.stack(alpha_preds, dim=0).mean(dim=0)
        return combined, alpha_out


def weighted_latent_loss(x_noise_pred: torch.Tensor, x_noise: torch.Tensor, channel_weights: list[float]):
    per_elem = (x_noise_pred - x_noise) ** 2
    weights = torch.tensor(channel_weights, device=per_elem.device, dtype=per_elem.dtype).view(1, -1, 1, 1)
    if weights.shape[1] != per_elem.shape[1]:
        raise ValueError(
            f"Expected {per_elem.shape[1]} channel weights, got {weights.shape[1]}."
        )
    weighted = per_elem * weights
    loss = weighted.mean()
    per_channel = per_elem.mean(dim=(0, 2, 3))
    return loss, per_channel


def train_or_load_sdf_autoencoder(
    sdf_model,
    train_sdf_np,
    val_sdf_np,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
    save_checkpoint: bool = True,
):
    source_checkpoint = resolve_source_shared_ae_path(Path(__file__).resolve().parents[3])
    if source_checkpoint is not None:
        print(f"Loading shared AE from sweep: {source_checkpoint}")
        state_dict = torch.load(source_checkpoint, map_location=device)
        sdf_model.load_state_dict(state_dict)
        history = load_json(history_path) if history_path.exists() else {"train": [], "val": []}
        if save_checkpoint and not checkpoint_path.exists():
            torch.save(sdf_model.state_dict(), checkpoint_path)
            save_json(history, history_path)
        return sdf_model, history

    if checkpoint_path.exists():
        print(f"Loading local AE checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location=device)
        sdf_model.load_state_dict(state_dict)
        history = load_json(history_path) if history_path.exists() else {"train": [], "val": []}
        return sdf_model, history

    history = {"train": [], "val": []}
    sdf_model, history, _ = SDF.SpatialSDFAutoencoder.train_model(
        model=sdf_model,
        sdf_train_np=train_sdf_np,
        sdf_val_np=val_sdf_np,
        epochs=SDF_AE_EPOCHS,
        batch_size=SDF_AE_BATCH_SIZE,
        lr=SDF_AE_LR,
        device=device,
        grad_clip=SDF_AE_GRAD_CLIP,
        verbose_every=10,
        near_zero_threshold=SDF_AE_NEAR_ZERO_THRESHOLD,
        near_zero_weight=SDF_AE_NEAR_ZERO_WEIGHT,
    )
    if save_checkpoint:
        torch.save(sdf_model.state_dict(), checkpoint_path)
        save_json(history, history_path)
    return sdf_model, history


def evaluate_sdf_autoencoder(sdf_model, sdf_np, device: str, batch_size: int = 128):
    sdf_model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    n_items = 0
    valid_sum = 0.0

    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            batch = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            latent = sdf_model.encode_sdf(batch)
            recon, _, _ = sdf_model.decode_z(latent)
            mse_sum += F.mse_loss(recon, batch, reduction="sum").item()
            mae_sum += F.l1_loss(recon, batch, reduction="sum").item()
            _, valid_mask = SDF.sdf_validity_rate(recon)
            valid_sum += float(valid_mask.float().sum().item())
            n_items += int(batch.shape[0])

    num_values = n_items * int(np.prod(sdf_np.shape[1:]))
    return {
        "recon_mse": float(mse_sum / num_values),
        "recon_mae": float(mae_sum / num_values),
        "recon_valid_sdf_rate": float(valid_sum / n_items),
        "n_test": int(n_items),
    }


def train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device: str, channel_weights: list[float], focus_name: str):
    history = {
        "focus_name": focus_name,
        "channel_weights": list(channel_weights),
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    n_channels = len(channel_weights)
    for ch in range(n_channels):
        history[f"train_latent_l{ch+1}"] = []
        history[f"val_latent_l{ch+1}"] = []

    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        if epoch == 1 or epoch % 25 == 0 or epoch == EPOCHS:
            print(f"[DDM:{focus_name}] epoch={epoch:03d}")
        wrapper_unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        train_per_channel = np.zeros(n_channels, dtype=np.float64)
        n_train = 0

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            with torch.no_grad():
                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            loss_x, per_channel = weighted_latent_loss(x_noise_pred, x_noise, channel_weights)
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            train_per_channel += per_channel.detach().cpu().numpy() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)
        for ch in range(n_channels):
            history[f"train_latent_l{ch+1}"].append(float(train_per_channel[ch] / n_train))

        wrapper_unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        val_per_channel = np.zeros(n_channels, dtype=np.float64)
        n_val = 0

        with torch.no_grad():
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()
                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                loss_x, per_channel = weighted_latent_loss(x_noise_pred, x_noise, channel_weights)
                loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha + ALPHA_PENALTY_WEIGHT * alpha_penalty

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                val_per_channel += per_channel.detach().cpu().numpy() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)
        for ch in range(n_channels):
            history[f"val_latent_l{ch+1}"].append(float(val_per_channel[ch] / n_val))

        if epoch == 1 or epoch % 25 == 0 or epoch == EPOCHS:
            weights_str = ", ".join([f"l{i+1}:{channel_weights[i]:.1f}" for i in range(n_channels)])
            val_str = ", ".join([f"l{i+1}:{history[f'val_latent_l{i+1}'][-1]:.4f}" for i in range(n_channels)])
            print(
                f"[DDM:{focus_name}] train_total={history['train_total'][-1]:.4e} "
                f"val_total={history['val_total'][-1]:.4e} weights=[{weights_str}] val_per_channel=[{val_str}]"
            )

    return history


def main(prepared):
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_kandidat1_1_channelwise_ddm_new")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "my_code" / "checkpoints" / "model_kandidat1_1_channelwise_ddm_new")
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / "my_code" / "cache" / "model_kandidat1_1_channelwise_ddm_new")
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
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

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
        pair_counts = prepared.get("pair_counts", {})

        save_json(spec_dict, metrics_dir / "sdf_spec_a_new.json")

        train_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_train_np,
            target_airfoils_train_np,
            c_train_np,
            cache_init_train,
            cache_target_train,
        )
        val_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_val_np,
            target_airfoils_val_np,
            c_val_np,
            cache_init_val,
            cache_target_val,
        )
        test_dataset = AirfoilPairConditionSDFDataset(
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

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_subset) >= BATCH_SIZE)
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
        ae_root = ensure_dir(checkpoint_dir / "shared_ae")
        ae_checkpoint_path = ae_root / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        ae_history_path = ae_root / f"sdf_ae_history_{SDF_AE_CHECKPOINT_TAG}.json"

        target_sdf_train_np = np.load(cache_target_train, mmap_mode="r")
        target_sdf_val_np = np.load(cache_target_val, mmap_mode="r")
        target_sdf_test_np = np.load(cache_target_test, mmap_mode="r")

        sdf_model, ae_history = train_or_load_sdf_autoencoder(
            sdf_model=sdf_model,
            train_sdf_np=target_sdf_train_np,
            val_sdf_np=target_sdf_val_np,
            checkpoint_path=ae_checkpoint_path,
            history_path=ae_history_path,
            device=device,
            save_checkpoint=SAVE_AE_CHECKPOINT,
        )
        save_json(ae_history, metrics_dir / "sdf_ae_history_a_new.json")

        ae_test_metrics = evaluate_sdf_autoencoder(sdf_model, target_sdf_test_np, device=device)
        save_json(ae_test_metrics, metrics_dir / "sdf_ae_test_metrics_a_new.json")

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=T,
            start_x=A_NEW_START_X,
            end_x=A_NEW_END_X,
            start_alpha=A_NEW_START_ALPHA,
            end_alpha=A_NEW_END_ALPHA,
            device=device,
        )

        focused_unets = []
        focus_channel_indices = []
        all_histories = {}
        for focus_idx, channel_weights in enumerate(CHANNEL_FOCUS_WEIGHTS):
            focus_name = f"l{focus_idx + 1}"
            print(f"\nTraining focused DDM for {focus_name} with weights={channel_weights}")
            base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
                latent_channels=SDF_AE_LATENT_CHANNELS,
                c_dim=4,
                hid_dim=64,
                time_dim=64,
                cond_dim=32,
            ).to(device)
            focused_unet = ConditioningModeWrapper(base_unet, CONDITIONING_MODE).to(device)
            checkpoint_path = checkpoint_dir / f"model_a_unet_{MODEL_A_NEW_CHECKPOINT_TAG}_{focus_name}.pt"
            history_path = checkpoint_dir / f"model_a_unet_history_{MODEL_A_NEW_CHECKPOINT_TAG}_{focus_name}.json"
            history = train_ddm_config(
                focused_unet,
                sampler,
                sdf_model,
                train_loader,
                val_loader,
                device,
                channel_weights=channel_weights,
                focus_name=focus_name,
            )
            if SAVE_DIFFUSION_CHECKPOINT:
                torch.save(focused_unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
            pd.DataFrame(history).to_csv(metrics_dir / f"training_history_{focus_name}_a_new.csv", index=False)
            save_json(history, metrics_dir / f"training_history_{focus_name}_a_new.json")
            all_histories[focus_name] = history
            focused_unets.append(focused_unet)
            focus_channel_indices.append(focus_idx)

        unet = ChannelwiseEnsembleWrapper(focused_unets, focus_channel_indices).to(device)
        save_json(all_histories, metrics_dir / "training_history_a_new.json")

        test_metrics = test_evaluation_latent_new(unet, sampler, sdf_model, test_loader, device, T)
        save_json(test_metrics, metrics_dir / "test_noise_metrics_a_new.json")

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {"train_total": history["train_total"], "val_total": history["val_total"]}
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_a_new.png")

        block_a_metrics, airfoil_stats_df = evaluate_block_a_latent_new(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_a_new.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_a_new.json")
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)

        if SAVE_DIFFUSION_PLOTS:
            init_sdf_val_for_plot = np.load(cache_init_val, mmap_mode="r")
            target_sdf_val_for_plot = np.load(cache_target_val, mmap_mode="r")
            init_sdf_test_for_plot = np.load(cache_init_test, mmap_mode="r")
            target_sdf_test_for_plot = np.load(cache_target_test, mmap_mode="r")

            plot_sdf_autoencoder_reconstructions(
                sdf_batch=target_sdf_test_for_plot,
                sdf_model=sdf_model,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="sdf_ae_reconstructions_a_new.png",
                seed=SEED,
            )
            plot_sdf_test_samples(
                sdf_batch=target_sdf_test_for_plot,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                n_samples=5,
                seed=SEED,
                prefix="target_sdf_test_a_new",
            )
            plot_forward_diffusion_a_new(
                target_sdf_val=target_sdf_val_for_plot,
                sdf_model=sdf_model,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="forward_diffusion_sdf_a_new.png",
                idx=FORWARD_PLOT_IDX,
            )
            plot_true_vs_generated_airfoils_a_new(
                init_sdf_test=init_sdf_test_for_plot,
                target_sdf_test=target_sdf_test_for_plot,
                c_test=c_test_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 139, 119, 42],
            )
            plot_latent_chain_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                init_sdf=init_sdf_test_for_plot,
                c_test=c_test_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="latent_chain_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_test_for_plot) - 1),
                seed=SEED,
            )
            plot_reverse_diffusion_a_new(
                init_sdf_val=init_sdf_val_for_plot,
                target_sdf_val=target_sdf_val_for_plot,
                c_val=c_val_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="reverse_diffusion_sdf_a_new.png",
                idx=FORWARD_PLOT_IDX,
            )

        save_json(
            {
                "data_dir": str(data_dir),
                "train_fraction": TRAIN_FRACTION,
                "n_train_fraction": n_train_fraction,
                "checkpoint_path": str(checkpoint_path),
                "ae_checkpoint_path": str(ae_checkpoint_path),
                "cache_init_train": str(cache_init_train),
                "cache_target_train": str(cache_target_train),
                "cache_init_val": str(cache_init_val),
                "cache_target_val": str(cache_target_val),
                "cache_init_test": str(cache_init_test),
                "cache_target_test": str(cache_target_test),
                "pair_counts": pair_counts,
                "seed": SEED,
                "checkpoint_tag": MODEL_A_NEW_CHECKPOINT_TAG,
                "latent_shape": [SDF_AE_LATENT_CHANNELS, SDF_AE_LATENT_H, SDF_AE_LATENT_W],
                "start_x": A_NEW_START_X,
                "end_x": A_NEW_END_X,
                "start_alpha": A_NEW_START_ALPHA,
                "end_alpha": A_NEW_END_ALPHA,
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "channel_focus_weights": CHANNEL_FOCUS_WEIGHTS,
                "num_focused_ddms": len(CHANNEL_FOCUS_WEIGHTS),
            },
            output_dir / "run_metadata.json",
        )
        save_json(
            {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "T": T,
                "end_x": A_NEW_END_X,
                "lr": LR,
                "epochs": EPOCHS,
                "run_tag": RUN_TAG,
                "channel_focus_weights": CHANNEL_FOCUS_WEIGHTS,
                "num_focused_ddms": len(CHANNEL_FOCUS_WEIGHTS),
            },
            output_dir / "ddm_run_config.json",
        )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
