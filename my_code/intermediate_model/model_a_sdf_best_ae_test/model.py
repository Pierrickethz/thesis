from __future__ import annotations

import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from components import SDF
from components import sampler2D_a, unet2D_a
from metrics.model_a_metrics import evaluate_block_a, test_evaluation, xy_profile_error
from plotting.plotting import (
    plot_forward_diffusion_a,
    plot_reverse_diffusion_a,
    plot_sdf_ae_reconstruction_triptych,
    plot_training_curves,
    plot_true_vs_generated_airfoils_a,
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
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)


# paths
DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None
AE_CHECKPOINT_DIR = None
DDM_CHECKPOINT_DIR = None

# run setup
TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
LOADING_AE = True
LOADING_DDM = False
H = 64
W = 64
T = 1000
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
SDF_CACHE_CHUNK_SIZE = 512
FORWARD_PLOT_IDX = 108
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
PLOT_SAMPLE_INDICES = [108, 67, 139, 42, 13]

# standalone SDF AE
BEST_AE_RUN_TAG = "ch24-40-64_lr2e-3_bs16_nzt0p02_nzw0p005_ep90_gc0p5_wd1e-6_lossl1_nzlossmse_schcosine_actleaky_relu_normnone_do0p0_upbilinear"
BEST_AE_SOURCE_CHECKPOINT = "/cluster/home/pdeboer/thesis/outputs/model_a_copy/ae_sweeps/ae_only_model_a_copy_overnight_1000/ch24-40-64_lr2e-3_bs16_nzt0p02_nzw0p005_ep90_gc0p5_wd1e-6_lossl1_nzlossmse_schcosine_actleaky_relu_normnone_do0p0_upbilinear/checkpoints/sdf_ae_64x64_spatial16x16x4_copy_ch24-40-64_lr2e-3_bs16_nzt0p02_nzw0p005_ep90_gc0p5_wd1e-6_lossl1_nzlossmse_schcosine_actleaky_relu_normnone_do0p0_upbilinear.pt"
BEST_AE_SOURCE_STATS = "/cluster/home/pdeboer/thesis/outputs/model_a_copy/ae_sweeps/ae_only_model_a_copy_overnight_1000/ch24-40-64_lr2e-3_bs16_nzt0p02_nzw0p005_ep90_gc0p5_wd1e-6_lossl1_nzlossmse_schcosine_actleaky_relu_normnone_do0p0_upbilinear/metrics/ae_train_history.json"
AE_LATENT_CHANNELS = 4
AE_LATENT_H = 16
AE_LATENT_W = 16
AE_CHANNELS = (24, 40, 64)
AE_BATCH_SIZE = 16
AE_EPOCHS = 90
AE_LR = 2e-3
AE_GRAD_CLIP = 0.5
AE_ACTIVATION = "leaky_relu"
AE_NORM_TYPE = "none"
AE_DROPOUT = 0.0
AE_UPSAMPLE_MODE = "bilinear"
AE_NEAR_ZERO_THRESHOLD = 0.02
AE_NEAR_ZERO_WEIGHT = 0.005
AE_LOSS_TYPE = "l1"
AE_NEAR_ZERO_LOSS_TYPE = "mse"
AE_SCHEDULER_TYPE = "cosine"
AE_SCHEDULER_PATIENCE = 10
AE_SCHEDULER_FACTOR = 0.5
AE_WEIGHT_DECAY = 1e-6
AE_EARLY_STOPPING_PATIENCE = 30
AE_MIN_DELTA = 1e-4


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / 'data' / 'biased_data').resolve()


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def resolve_existing_path(*candidates) -> Path | None:
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.exists():
            return path.resolve()
    return None


def load_data(data_dir: Path):
    df_train, df_test, df_val = pd.read_pickle(data_dir / 'train_test_val.pkl')
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / 'train_test_val_airfoils.pkl')
    return df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val


def filtered_plot_indices(n_samples: int):
    indices = [idx for idx in PLOT_SAMPLE_INDICES if idx < int(n_samples)]
    if not indices:
        indices = list(range(min(5, int(n_samples))))
    return indices


class AirfoilConditionSDFDataset(Dataset):
    def __init__(self, airfoils_np: np.ndarray, conditions_np: np.ndarray, sdf_cache_path: Path):
        self.airfoils_np = np.asarray(airfoils_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)
        self.sdf_cache_path = Path(sdf_cache_path)
        self._sdf_np = None

    def _ensure_sdf_open(self):
        if self._sdf_np is None:
            self._sdf_np = np.load(self.sdf_cache_path, mmap_mode='r')

    def __len__(self):
        return int(self.conditions_np.shape[0])

    def __getitem__(self, idx: int):
        self._ensure_sdf_open()
        x = torch.from_numpy(self.airfoils_np[idx].copy())
        c = torch.from_numpy(self.conditions_np[idx].copy())
        sdf = torch.from_numpy(np.asarray(self._sdf_np[idx], dtype=np.float32))
        return x, c, sdf


def train_or_load_model(unet, sampler, train_loader, val_loader, checkpoint_path: Path,
                        history_path: Path, device: str, T: int, num_epochs: int, lr: float):
    history = {
        'train_total': [],
        'train_x': [],
        'train_alpha': [],
        'val_total': [],
        'val_x': [],
        'val_alpha': [],
    }

    if LOADING_DDM and checkpoint_path.exists():
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            with open(history_path, 'r', encoding='utf-8') as f:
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
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for _, c_batch, sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            sdf_batch = sdf_batch.to(device).float()
            #takes the sdf batches
            x_0 = sdf_batch
            alpha_0 = c_batch[:, 3:4]

            #creating a array with randomn diffusionsteps for each sdf in the batch
            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            #the forward process that adds the specific noice level t to the x_0
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t) #stores the geometry-loss
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)#stores the AoA-loss
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            #now the unet predicts the noice for the geometry (sdf) and the AoA and evaluates the loss by MSE
            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x_0, t)

            #weighted total diffusionloss, training diffusionloss of geometry, training diffusionloss of AoA 
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )
            #adjust weights of the unet
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history['train_total'].append(train_total / n_train)
        history['train_x'].append(train_x / n_train)
        history['train_alpha'].append(train_alpha / n_train)

        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0

        with torch.no_grad():
            for _, c_batch, sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                sdf_batch = sdf_batch.to(device).float()

               
                x_0 = sdf_batch
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()

                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x_0, t)
                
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

        history['val_total'].append(val_total / n_val)
        history['val_x'].append(val_x / n_val)
        history['val_alpha'].append(val_alpha / n_val)

    print()

    torch.save(unet.state_dict(), checkpoint_path)
    save_json(history, history_path)
    return history


def train_or_load_sdf_ae(ae_model, sdf_train_np, sdf_val_np, checkpoint_path: Path, stats_path: Path, device: str):
    stats = {"train": [], "val": []}
    if LOADING_AE and checkpoint_path.exists():
        ae_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        ae_model.eval()
        if stats_path.exists():
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
        return ae_model, stats

    if LOADING_AE:
        source_checkpoint = resolve_existing_path(
            BEST_AE_SOURCE_CHECKPOINT,
            Path(__file__).resolve().parent / "checkpoint_ae" / "ae_state_dict.pt",
        )
        source_stats = resolve_existing_path(BEST_AE_SOURCE_STATS)
        if source_checkpoint is not None:
            print(f"Loading best SDF AE checkpoint: {source_checkpoint}")
            ae_model.load_state_dict(torch.load(source_checkpoint, map_location=device))
            ae_model.eval()
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ae_model.state_dict(), checkpoint_path)
            if source_stats is not None:
                try:
                    with open(source_stats, "r", encoding="utf-8") as f:
                        stats = json.load(f)
                except Exception:
                    stats = {"train": [], "val": []}
                save_json(stats, stats_path)
            return ae_model, stats

    ae_model, stats, _ = SDF.SpatialSDFAutoencoder.train_model(
        model=ae_model,
        sdf_train_np=sdf_train_np,
        sdf_val_np=sdf_val_np,
        epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        lr=AE_LR,
        device=device,
        grad_clip=AE_GRAD_CLIP,
        verbose_every=max(1, AE_EPOCHS // 12),
        near_zero_threshold=AE_NEAR_ZERO_THRESHOLD,
        near_zero_weight=AE_NEAR_ZERO_WEIGHT,
        weight_decay=AE_WEIGHT_DECAY,
        loss_type=AE_LOSS_TYPE,
        near_zero_loss_type=AE_NEAR_ZERO_LOSS_TYPE,
        scheduler_type=AE_SCHEDULER_TYPE,
        scheduler_patience=AE_SCHEDULER_PATIENCE,
        scheduler_factor=AE_SCHEDULER_FACTOR,
        early_stopping_patience=AE_EARLY_STOPPING_PATIENCE,
        min_delta=AE_MIN_DELTA,
    )
    torch.save(ae_model.state_dict(), checkpoint_path)
    save_json(stats, stats_path)
    return ae_model, stats


def evaluate_sdf_ae_xy_reconstruction(ae_model, airfoils_np, sdf_np, device: str, spec, sdf_to_airfoil_points_xy):
    ae_model.eval()
    recon_sdf_batches = []
    sample_rows = []
    xy_mse_values = []
    xy_mae_values = []
    xy_rmse_values = []
    dropped_invalid = 0

    batch_size = max(1, min(128, BATCH_SIZE))
    with torch.no_grad():
        for start in range(0, len(sdf_np), batch_size):
            end = min(start + batch_size, len(sdf_np))
            xb = torch.from_numpy(np.asarray(sdf_np[start:end], dtype=np.float32)).to(device)
            recon_sdf, _, _, _, _ = ae_model(xb)
            recon_sdf_batches.append(recon_sdf.detach().cpu().numpy())

    recon_sdf_np = np.concatenate(recon_sdf_batches, axis=0) if recon_sdf_batches else np.zeros_like(sdf_np)
    sdf_diff = recon_sdf_np - np.asarray(sdf_np, dtype=np.float32)
    sdf_mse = float(np.mean(sdf_diff ** 2))
    sdf_mae = float(np.mean(np.abs(sdf_diff)))

    for i in range(len(airfoils_np)):
        true_xy = np.asarray(airfoils_np[i], dtype=np.float32)
        recon_xy = sdf_to_airfoil_points_xy(
            recon_sdf_np[i],
            spec=spec,
            level=0.0,
            min_points=10,
            upsample_factor=8,
            return_all_contours=False,
        )
        metric = xy_profile_error(recon_xy, true_xy)
        if metric is None:
            dropped_invalid += 1
            sample_rows.append(
                {
                    "sample_index": int(i),
                    "valid_reconstruction": False,
                }
            )
            continue

        xy_mse_values.append(metric["xy_mse"])
        xy_mae_values.append(metric["xy_mae"])
        xy_rmse_values.append(metric["xy_rmse"])
        sample_rows.append(
            {
                "sample_index": int(i),
                "valid_reconstruction": True,
                **metric,
            }
        )

    metrics = {
        "metric_definition": "best sdf ae xy reconstruction from sweep-selected checkpoint",
        "generated_samples": int(len(airfoils_np) - dropped_invalid),
        "dropped_invalid_samples": int(dropped_invalid),
        "sdf_recon_mse": sdf_mse,
        "sdf_recon_mae": sdf_mae,
        "xy_mse": float(np.nanmean(xy_mse_values)) if xy_mse_values else float("nan"),
        "xy_mae": float(np.nanmean(xy_mae_values)) if xy_mae_values else float("nan"),
        "xy_rmse": float(np.nanmean(xy_rmse_values)) if xy_rmse_values else float("nan"),
        "xy_mse_sample_mean": float(np.nanmean(xy_mse_values)) if xy_mse_values else float("nan"),
        "xy_mse_sample_median": float(np.nanmedian(xy_mse_values)) if xy_mse_values else float("nan"),
        "xy_mse_sample_p90": float(np.nanpercentile(xy_mse_values, 90)) if xy_mse_values else float("nan"),
        "xy_mse_sample_p95": float(np.nanpercentile(xy_mse_values, 95)) if xy_mse_values else float("nan"),
        "xy_mse_sample_max": float(np.nanmax(xy_mse_values)) if xy_mse_values else float("nan"),
    }
    return metrics, pd.DataFrame(sample_rows), recon_sdf_np


def main(prepared):

    #Path directions
    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / 'outputs' / 'model_a')
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / 'checkpoints' / 'model_a')
    ae_checkpoint_dir = ensure_dir(resolve_path_arg(AE_CHECKPOINT_DIR, repo_root) if AE_CHECKPOINT_DIR else checkpoint_dir / "checkpoint_ae")
    ddm_checkpoint_dir = ensure_dir(resolve_path_arg(DDM_CHECKPOINT_DIR, repo_root) if DDM_CHECKPOINT_DIR else checkpoint_dir / "checkpoint_ddm")
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / 'cache' / 'sdf')
    plot_dir = ensure_dir(output_dir / 'plots')
    metrics_dir = ensure_dir(output_dir / 'metrics')
    csv_dir = ensure_dir(metrics_dir / "csv")
    log_path = output_dir / 'run.log'
    log_file = open(log_path, 'w', encoding='utf-8')
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        set_seed(SEED)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

        airfoils_train_np = prepared['airfoils_train_np']
        airfoils_val_np = prepared['airfoils_val_np']
        airfoils_test_np = prepared['airfoils_test_np']
        c_train_np = prepared['c_train_np']
        c_val_np = prepared['c_val_np']
        c_test_np = prepared['c_test_np']
        spec = prepared['spec']
        spec_dict = prepared['spec_dict']
        cache_train = prepared['cache_train']
        cache_val = prepared['cache_val']
        cache_test = prepared['cache_test']
        sdf_train_np = np.asarray(np.load(cache_train, mmap_mode='r'), dtype=np.float32)
        sdf_val_np = np.asarray(np.load(cache_val, mmap_mode='r'), dtype=np.float32)
        sdf_test_np = np.asarray(np.load(cache_test, mmap_mode='r'), dtype=np.float32)

        save_json(spec_dict, metrics_dir / 'sdf_spec_a.json')

        ae_model = SDF.SpatialSDFAutoencoder(
            H=H,
            W=W,
            latent_channels=AE_LATENT_CHANNELS,
            latent_h=AE_LATENT_H,
            latent_w=AE_LATENT_W,
            channels=AE_CHANNELS,
            activation=AE_ACTIVATION,
            norm_type=AE_NORM_TYPE,
            dropout=AE_DROPOUT,
            upsample_mode=AE_UPSAMPLE_MODE,
        ).to(device)
        ae_checkpoint_path = ae_checkpoint_dir / 'ae_state_dict.pt'
        ae_stats_path = ae_checkpoint_dir / 'ae_stats.json'
        ae_model, ae_stats = train_or_load_sdf_ae(
            ae_model=ae_model,
            sdf_train_np=sdf_train_np,
            sdf_val_np=sdf_val_np,
            checkpoint_path=ae_checkpoint_path,
            stats_path=ae_stats_path,
            device=device,
        )
        save_json(ae_stats, metrics_dir / 'ae_training_history.json')
        ae_metrics, ae_samples_df, recon_sdf_test_np = evaluate_sdf_ae_xy_reconstruction(
            ae_model=ae_model,
            airfoils_np=airfoils_test_np,
            sdf_np=sdf_test_np,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        )
        save_json(ae_metrics, metrics_dir / 'sdf_ae_test_metrics.json')
        ae_samples_df.to_csv(csv_dir / 'sdf_ae_xy_reconstruction_per_sample.csv', index=False)
        plot_sdf_ae_reconstruction_triptych(
            airfoils_xy=airfoils_test_np,
            sdf_batch=sdf_test_np,
            recon_sdf_batch=recon_sdf_test_np,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            plot_dir=plot_dir,
            filename='sdf_ae_xy_reconstruction_triptych.png',
            selected_indices=filtered_plot_indices(len(airfoils_test_np)),
        )

        train_dataset = AirfoilConditionSDFDataset(airfoils_train_np, c_train_np, cache_train)
        val_dataset = AirfoilConditionSDFDataset(airfoils_val_np, c_val_np, cache_val)
        test_dataset = AirfoilConditionSDFDataset(airfoils_test_np, c_test_np, cache_test)

        #get fractional data only with shuffle and pack them into train/val/test loader
        n_train_total = len(train_dataset)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction].tolist()
        train_subset = Subset(train_dataset, train_idx)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_subset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        hid_dim = 64
        unet = unet2D_a.SimpleUNetAoAInit_a(
            H=H,
            W=W,
            x_channels=1,
            c_dim=4,
            hid_dim=hid_dim,
            time_dim=64,
            cond_dim=32,
        ).to(device)

        sampler = sampler2D_a.SimpleSampler_AoA_a(
            T=T,
            start_x=2e-5,
            end_x=6e-3,
            start_alpha=2e-5,
            end_alpha=6e-3,
            device=device,
        )

        checkpoint_path = ddm_checkpoint_dir / 'model_a_unet.pt'
        history_path = ddm_checkpoint_dir / 'model_a_unet_history.json'

        #history saving
        if FORCE_TRAIN and checkpoint_path.exists():
            checkpoint_path.unlink()
            if history_path.exists(): #if already exist deleate this
                history_path.unlink()

        #call training
        history = train_or_load_model(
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
        pd.DataFrame(history).to_csv(metrics_dir / 'training_history_a.csv', index=False)
        save_json(history, metrics_dir / 'training_history_a.json')

        # Test evaluation
        test_metrics = test_evaluation(unet, sampler, test_loader, device, T)
        save_json(test_metrics, metrics_dir / 'test_noise_metrics_a.json')

        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history, test_metrics['test_total_loss'], plot_dir, filename='train_val_test_log_a.png')

        block_a_metrics, airfoil_stats_df = evaluate_block_a(
            unet=unet,
            sampler=sampler,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        )
        save_json(block_a_metrics, metrics_dir / 'block_a_reconstruction_shape_metrics_a.json')
        airfoil_stats_df.to_csv(metrics_dir / 'block_a_airfoil_statistics_per_sample_a.csv', index=False)

        if SAVE_DIFFUSION_PLOTS:
            sdf_val_for_plot = np.load(cache_val, mmap_mode='r')
            sdf_test_for_plot = np.load(cache_test, mmap_mode='r')
            plot_forward_diffusion_a(
                sdf_val=sdf_val_for_plot,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename='forward_diffusion_sdf_a.png',
                idx=FORWARD_PLOT_IDX,
            )
            plot_true_vs_generated_airfoils_a(
                sdf_test=sdf_test_for_plot,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename='true_vs_generated_airfoils_a.png',
                seed=SEED,
                selected_indices=filtered_plot_indices(len(sdf_test_for_plot)),
            )
            plot_reverse_diffusion_a(
                sdf_val=sdf_val_for_plot,
                c_val=c_val_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename='reverse_diffusion_sdf_a.png',
                idx=FORWARD_PLOT_IDX,
            )

        save_json({
            'data_dir': str(data_dir),
            'train_fraction': TRAIN_FRACTION,
            'n_train_fraction': n_train_fraction,
            'checkpoint_path': str(checkpoint_path),
            'ae_checkpoint_path': str(ae_checkpoint_path),
            'cache_train': str(cache_train),
            'cache_val': str(cache_val),
            'cache_test': str(cache_test),
            'seed': SEED,
            'loading_ae': bool(LOADING_AE),
            'loading_ddm': bool(LOADING_DDM),
        }, output_dir / 'run_metadata.json')
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()


if __name__ == '__main__':
    main()
