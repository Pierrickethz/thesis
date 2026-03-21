from __future__ import annotations

import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from components import SDF
from components import sampler2D_a, unet2D_a
from metrics.model_a_metrics import evaluate_block_a, test_evaluation
from plotting.plotting import (
    plot_forward_diffusion_a,
    plot_reverse_diffusion_a,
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

# run setup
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
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
MODEL_A_CHECKPOINT_TAG = "init_to_final_weighted_v2"
NEAR_ZERO_BAND = 0.02
NEAR_ZERO_WEIGHT = 6.0
INSIDE_WEIGHT = 3.0
ALPHA_LOSS_WEIGHT = 0.25


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / 'data' / 'biased_data').resolve()


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def load_data(data_dir: Path):
    df_train, df_test, df_val = pd.read_pickle(data_dir / 'train_test_val.pkl')
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / 'train_test_val_airfoils.pkl')
    return df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val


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
            self._init_sdf_np = np.load(self.init_sdf_cache_path, mmap_mode='r')
        if self._target_sdf_np is None:
            self._target_sdf_np = np.load(self.target_sdf_cache_path, mmap_mode='r')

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


def weighted_sdf_noise_loss(
    x_noise_pred: torch.Tensor,
    x_noise_true: torch.Tensor,
    clean_sdf: torch.Tensor,
    near_zero_band: float = NEAR_ZERO_BAND,
    near_zero_weight: float = NEAR_ZERO_WEIGHT,
    inside_weight: float = INSIDE_WEIGHT,
):
    weights = torch.ones_like(clean_sdf)
    weights = weights + near_zero_weight * (clean_sdf.abs() < near_zero_band).float()
    weights = weights + inside_weight * (clean_sdf < 0.0).float()
    sq_err = (x_noise_pred - x_noise_true) ** 2
    return (weights * sq_err).sum() / weights.sum().clamp_min(1.0)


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

    if checkpoint_path.exists():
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

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            x_0 = target_sdf_batch
            x0_cond = init_sdf_batch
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
            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)

            #weighted total diffusionloss, training diffusionloss of geometry, training diffusionloss of AoA 
            loss_x = weighted_sdf_noise_loss(
                x_noise_pred=x_noise_pred,
                x_noise_true=x_noise,
                clean_sdf=x_0,
            )
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha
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
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()

                x_0 = target_sdf_batch
                x0_cond = init_sdf_batch
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()

                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                
                loss_x = weighted_sdf_noise_loss(
                    x_noise_pred=x_noise_pred,
                    x_noise_true=x_noise,
                    clean_sdf=x_0,
                )
                loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
                total_loss = loss_x + ALPHA_LOSS_WEIGHT * loss_alpha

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


def main(prepared):

    #Path directions
    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / 'outputs' / 'model_a')
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / 'checkpoints' / 'model_a')
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / 'cache' / 'sdf')
    plot_dir = ensure_dir(output_dir / 'plots')
    metrics_dir = ensure_dir(output_dir / 'metrics')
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

        init_airfoils_train_np = prepared['init_airfoils_train_np']
        target_airfoils_train_np = prepared['target_airfoils_train_np']
        init_airfoils_val_np = prepared['init_airfoils_val_np']
        target_airfoils_val_np = prepared['target_airfoils_val_np']
        init_airfoils_test_np = prepared['init_airfoils_test_np']
        target_airfoils_test_np = prepared['target_airfoils_test_np']
        c_train_np = prepared['c_train_np']
        c_val_np = prepared['c_val_np']
        c_test_np = prepared['c_test_np']
        spec = prepared['spec']
        spec_dict = prepared['spec_dict']
        cache_init_train = prepared['cache_init_train']
        cache_target_train = prepared['cache_target_train']
        cache_init_val = prepared['cache_init_val']
        cache_target_val = prepared['cache_target_val']
        cache_init_test = prepared['cache_init_test']
        cache_target_test = prepared['cache_target_test']
        pair_counts = prepared.get('pair_counts', {})

        save_json(spec_dict, metrics_dir / 'sdf_spec_a.json')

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
            x_clip=CLAMP,
            alpha_clip=5.0,
        )

        checkpoint_path = checkpoint_dir / f'model_a_unet_{MODEL_A_CHECKPOINT_TAG}.pt'
        history_path = checkpoint_dir / f'model_a_unet_history_{MODEL_A_CHECKPOINT_TAG}.json'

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
            init_sdf_val_for_plot = np.load(cache_init_val, mmap_mode='r')
            target_sdf_val_for_plot = np.load(cache_target_val, mmap_mode='r')
            init_sdf_test_for_plot = np.load(cache_init_test, mmap_mode='r')
            target_sdf_test_for_plot = np.load(cache_target_test, mmap_mode='r')
            plot_forward_diffusion_a(
                target_sdf_val=target_sdf_val_for_plot,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename='forward_diffusion_sdf_a.png',
                idx=FORWARD_PLOT_IDX,
            )
            plot_true_vs_generated_airfoils_a(
                init_sdf_test=init_sdf_test_for_plot,
                target_sdf_test=target_sdf_test_for_plot,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename='true_vs_generated_airfoils_a.png',
                seed=SEED,
            )
            plot_reverse_diffusion_a(
                init_sdf_val=init_sdf_val_for_plot,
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
            'cache_init_train': str(cache_init_train),
            'cache_target_train': str(cache_target_train),
            'cache_init_val': str(cache_init_val),
            'cache_target_val': str(cache_target_val),
            'cache_init_test': str(cache_init_test),
            'cache_target_test': str(cache_target_test),
            'pair_counts': pair_counts,
            'seed': SEED,
            'checkpoint_tag': MODEL_A_CHECKPOINT_TAG,
            'near_zero_band': NEAR_ZERO_BAND,
            'near_zero_weight': NEAR_ZERO_WEIGHT,
            'inside_weight': INSIDE_WEIGHT,
            'alpha_loss_weight': ALPHA_LOSS_WEIGHT,
        }, output_dir / 'run_metadata.json')
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()


if __name__ == '__main__':
    main()
