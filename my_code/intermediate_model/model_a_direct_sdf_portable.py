from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ============================================================
# utility
# ============================================================

class Tee:
    """Mirror stdout/stderr to terminal and log file."""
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


def save_json(obj: Dict, path: Path) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)



# geometry helper functions for Block A --------------------------


def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3):
    if points_xy is None or points_xy.shape[1] < 20:
        return None

    x = points_xy[0]
    y = points_xy[1]

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None

    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    x_unique = []
    y_upper = []
    y_lower = []

    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1

        xs = x[i:j]
        ys = y[i:j]

        x_unique.append(xs.mean())
        y_upper.append(np.max(ys))
        y_lower.append(np.min(ys))
        i = j

    x_unique = np.asarray(x_unique, dtype=np.float32)
    y_upper = np.asarray(y_upper, dtype=np.float32)
    y_lower = np.asarray(y_lower, dtype=np.float32)

    mask = (x_unique >= x_min) & (x_unique <= x_max)
    x_unique = x_unique[mask]
    y_upper = y_upper[mask]
    y_lower = y_lower[mask]

    if len(x_unique) < 20:
        return None

    return x_unique, y_upper, y_lower

#able to calculate the airfoils thickness, chamber curvature, max thickness, mean thickness, position of max thickness, etc
def airfoil_statistics(points_xy, le_x_threshold=0.10):
    split = split_upper_lower(points_xy)
    if split is None:
        return None

    x, yu, yl = split
    thickness = yu - yl
    camber = 0.5 * (yu + yl)

    if len(x) < 5:
        return None

    max_thickness = float(np.max(thickness))
    mean_thickness = float(np.mean(thickness))
    x_max_thickness = float(x[np.argmax(thickness)])

    max_camber_abs = float(np.max(np.abs(camber)))
    mean_camber = float(np.mean(camber))
    x_max_camber_abs = float(x[np.argmax(np.abs(camber))])

    le_mask = x <= le_x_threshold
    if np.sum(le_mask) >= 3:
        le_thickness_mean = float(np.mean(thickness[le_mask]))
        le_thickness_max = float(np.max(thickness[le_mask]))
        le_camber_mean = float(np.mean(camber[le_mask]))
    else:
        le_thickness_mean = np.nan
        le_thickness_max = np.nan
        le_camber_mean = np.nan

    return {
        'max_thickness': max_thickness,
        'mean_thickness': mean_thickness,
        'x_max_thickness': x_max_thickness,
        'max_camber_abs': max_camber_abs,
        'mean_camber': mean_camber,
        'x_max_camber_abs': x_max_camber_abs,
        'le_thickness_mean': le_thickness_mean,
        'le_thickness_max': le_thickness_max,
        'le_camber_mean': le_camber_mean,
    }


def mean_stat(dict_list, key):
    vals = [d[key] for d in dict_list if key in d and np.isfinite(d[key])]
    if len(vals) == 0:
        return float('nan')
    return float(np.mean(vals))



# core pipeline ------------------------------------------------

#returns the path to the data directory of the train / test / val data of the Airfoils and Coorinates
def resolve_data_dir(repo_root: Path, data_dir_arg: Optional[str]) -> Path:
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root.parent / 'external' / 'OptimizingDiffusionSciTech2024-main' / 'data' / 'biased_data').resolve()

def resolve_path_arg(path_arg: str, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


#loades the  SDF, unet2D and sampler2D in a loader 
def load_local_modules(module_root: Path):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

    SDF = importlib.import_module('SDF')
    unet2D = importlib.import_module('unet2D')
    sampler2D = importlib.import_module('sampler2D')

    importlib.reload(SDF)
    importlib.reload(unet2D)
    importlib.reload(sampler2D)
    return SDF, unet2D, sampler2D


#dataloader for the train / test / val data of the Airfoils and Coorinates
def load_data(data_dir: Path):
    df_train, df_test, df_val = pd.read_pickle(data_dir / 'train_test_val.pkl')
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / 'train_test_val_airfoils.pkl')
    return df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val


#specification how the SDF Grid should look like 
def build_sdf_spec(x_train: torch.Tensor, SDFGridSpec, H: int, W: int, clamp: float,
                   pad_x_frac: float, pad_y_frac: float):
    #must contain the maximal range of the (x,y) coordiantes
    xmin = float(x_train[:, 0, :].min().item())
    xmax = float(x_train[:, 0, :].max().item())
    ymin = float(x_train[:, 1, :].min().item())
    ymax = float(x_train[:, 1, :].max().item())

    #padding
    pad_x = pad_x_frac * (xmax - xmin + 1e-9)
    pad_y = pad_y_frac * (ymax - ymin + 1e-9)

    #calles the constructor of the SDFGridSpec to generate a item with the given parameters
    spec = SDFGridSpec(
        H=H,
        W=W,
        x_min=xmin - pad_x,
        x_max=xmax + pad_x,
        y_min=ymin - pad_y,
        y_max=ymax + pad_y,
        clamp=clamp,
    )
    #spec directions
    spec_dict = dict(
        H=H,
        W=W,
        clamp=clamp,
        x_min=float(spec.x_min),
        x_max=float(spec.x_max),
        y_min=float(spec.y_min),
        y_max=float(spec.y_max),
    )
    #spec key is a hash of the spec dict to uniquely identify the SDF specification and use it for caching
    spec_key = hashlib.md5(json.dumps(spec_dict, sort_keys=True).encode('utf-8')).hexdigest()[:10]
    return spec, spec_dict, spec_key


#load the SDF if they are already stored in the cache. 
def load_or_create_sdf_cache(split_name: str,
                             airfoils_np: np.ndarray,
                             spec,
                             spec_key: str,
                             H: int,
                             W: int,
                             clamp: float,
                             batch_airfoils_to_sdf,
                             cache_dir: Path,
                             chunk_size: int):
    cache_path = cache_dir / f'sdf_{split_name}_{H}x{W}_cl{clamp}_{spec_key}.npy'
    if cache_path.exists():
        sdf_np = np.load(cache_path, mmap_mode='r')
        print(f'Loaded cached SDF {split_name}: {sdf_np.shape} from {cache_path} (mmap)')
    else:
        n_samples = int(airfoils_np.shape[0])
        sdf_np = np.lib.format.open_memmap(
            cache_path,
            mode='w+',
            dtype=np.float32,
            shape=(n_samples, 1, spec.H, spec.W),
        )
        print(
            f'Creating cached SDF {split_name} in chunks: '
            f'{n_samples} samples, chunk_size={chunk_size}'
        )
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            sdf_np[start:end] = batch_airfoils_to_sdf(
                airfoils_np[start:end],
                spec,
                verbose=False,
            )
            sdf_np.flush()
            print(f'SDF {split_name}: {end}/{n_samples}')

        del sdf_np
        gc.collect()
        sdf_np = np.load(cache_path, mmap_mode='r')
        print(f'Saved cached SDF {split_name}: {sdf_np.shape} to {cache_path}')
    return sdf_np, cache_path


class ConditionSDFDataset(Dataset):
    def __init__(self, conditions_np: np.ndarray, sdf_cache_path: Path):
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
        c = torch.from_numpy(self.conditions_np[idx].copy())
        sdf = torch.from_numpy(np.asarray(self._sdf_np[idx], dtype=np.float32))
        dummy_x = torch.empty((0,), dtype=torch.float32)
        return dummy_x, c, sdf



def train_or_load_model(unet, sampler, train_loader, val_loader, checkpoint_path: Path,
                        history_path: Path, device: str, T: int, num_epochs: int, lr: float):
    
    #history to store training and validation losses 
    history = {
        'train_total': [],
        'train_x': [],
        'train_alpha': [],
        'val_total': [],
        'val_x': [],
        'val_alpha': [],
    }

    if checkpoint_path.exists():
        print(f'Loading trained UNet from {checkpoint_path}')
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            with open(history_path, 'r', encoding='utf-8') as f:
                history = json.load(f)
            print(f'Loaded history from {history_path}')
        return history

    print('No trained UNet found - starting training')
    opt = torch.optim.Adam(unet.parameters(), lr=lr)

    #training loop 
    for epoch in range(1, num_epochs + 1):
        print(f'\nEpoch {epoch:03d}/{num_epochs}')
        start_time = time.time()
        unet.train() #

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for _, c_batch, sdf_batch in train_loader:
            c_batch = c_batch.to(device).float() #batch of conditions
            sdf_batch = sdf_batch.to(device).float() #batch of SDFs

            x_0 = sdf_batch #initial SDFs geometry
            alpha_0 = c_batch[:, 3:4] #initial AoA conditions 

            bs = c_batch.shape[0] #batch size
            t = torch.randint(0, T, (bs,), device=device).long() #take noise steps

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t) #perturb the SDFs with noise
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t) #perturb the AoA 
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x_0, t) #predict the noise for SDF and AoA with the UNet

            #calculate the loss term
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )

            #update the UNet weights
            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            #store the losses
            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history['train_total'].append(train_total / n_train)
        history['train_x'].append(train_x / n_train)
        history['train_alpha'].append(train_alpha / n_train)


        #validation loop with using the trained unet (no weight updates, just loss calculation)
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

        dt = time.time() - start_time
        print(
            f"train_total={history['train_total'][-1]:.6f} | "
            f"val_total={history['val_total'][-1]:.6f} | "
            f"train_x={history['train_x'][-1]:.6f} | "
            f"val_x={history['val_x'][-1]:.6f} | "
            f"time={dt:.1f}s"
        )

    torch.save(unet.state_dict(), checkpoint_path) #safe training in checkpoint
    save_json(history, history_path)
    print(f'Saved trained UNet to {checkpoint_path}')
    print(f'Saved history to {history_path}')
    return history


#test set evaluation of the noise loss on the test set.
def test_evaluation(unet, sampler, test_loader, device: str, T: int):
    unet.eval()
    test_total = 0.0
    test_x = 0.0
    test_alpha = 0.0
    n_test = 0

    with torch.no_grad():
        for _, c_batch, sdf_batch in test_loader:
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

            test_total += total_loss.item() * bs
            test_x += loss_x.item() * bs
            test_alpha += loss_alpha.item() * bs
            n_test += bs

    metrics = {
        'test_total_loss': test_total / n_test,
        'test_sdf_noise_loss': test_x / n_test,
        'test_aoa_noise_loss': test_alpha / n_test,
        'n_test': int(n_test),
    }
    return metrics


#plotting training and validation curve - used llm to plot-  
def plot_training_curves(history: Dict[str, List[float]], test_total: float, plot_dir: Path):
    if len(history.get('train_total', [])) == 0:
        print('No training history available - skipping training curve plots.')
        return

    epochs = range(1, len(history['train_total']) + 1)
    cmap = plt.get_cmap('plasma')
    colors = cmap(np.linspace(0.15, 0.75, 6))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_total'], label='Train total', color=colors[0], linewidth=2)
    plt.plot(epochs, history['val_total'], label='Val total', color=colors[1], linewidth=2)
    plt.plot(epochs, history['train_x'], '--', label='Train x', color=colors[2], linewidth=2)
    plt.plot(epochs, history['val_x'], '--', label='Val x', color=colors[3], linewidth=2)
    plt.plot(epochs, history['train_alpha'], ':', label='Train AoA', color=colors[4], linewidth=2)
    plt.plot(epochs, history['val_alpha'], ':', label='Val AoA', color=colors[5], linewidth=2)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('Diffusion Training Curves')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / 'training_curves_log.png', dpi=200)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_total'], label='Train total', color=colors[0], linewidth=2)
    plt.plot(epochs, history['val_total'], label='Val total', color=colors[1], linewidth=2)
    plt.axhline(test_total, linestyle='--', label='Test total', color=colors[2], linewidth=2)
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title('Train vs Val vs Test Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / 'train_val_test_log.png', dpi=200)
    plt.close()

    start_epoch = min(5, max(0, len(history['train_total']) - 1))
    plt.figure(figsize=(10, 6))
    plt.plot(list(epochs)[start_epoch:], history['train_total'][start_epoch:], label='Train total', color=colors[0], linewidth=2)
    plt.plot(list(epochs)[start_epoch:], history['val_total'][start_epoch:], label='Val total', color=colors[1], linewidth=2)
    plt.axhline(test_total, linestyle='--', label='Test total', color=colors[5], linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train vs Val vs Test Loss (after warmup)')
    plt.ylim(bottom=0)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / 'train_val_test_warmup_zoom.png', dpi=200)
    plt.close()



def evaluate_block_a(unet, sampler, test_loader, device: str, spec, sdf_to_airfoil_points_xy):
    unet.eval()

    sdf_mse_sum = 0.0
    sdf_mae_sum = 0.0
    aoa_mae_sum = 0.0
    aoa_rmse_sum = 0.0
    n_gen = 0

    geom_gen_list = []
    geom_true_list = []
    rows = []
    sdf_numel = None

    with torch.no_grad():
        for _, c_batch, sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            sdf_batch = sdf_batch.to(device).float()

            x0_cond = sdf_batch
            alpha_true = c_batch[:, 3:4]

            gen_sdf, alpha_final = sampler.sample(
                model=unet,
                x0_cond=x0_cond,
                c=c_batch,
            )

            bs = c_batch.shape[0]

            if sdf_numel is None:
                sdf_numel = int(sdf_batch[0].numel())

            sdf_mse_sum += F.mse_loss(gen_sdf, sdf_batch, reduction='sum').item()
            sdf_mae_sum += F.l1_loss(gen_sdf, sdf_batch, reduction='sum').item()
            aoa_mae_sum += F.l1_loss(alpha_final.view(bs, 1), alpha_true, reduction='sum').item()
            aoa_rmse_sum += F.mse_loss(alpha_final.view(bs, 1), alpha_true, reduction='sum').item()

            gen_sdf_np = gen_sdf.detach().cpu().numpy()
            true_sdf_np = sdf_batch.detach().cpu().numpy()
            alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
            alpha_true_np = alpha_true.detach().cpu().view(-1).numpy()

            for i in range(bs):
                pts_gen = sdf_to_airfoil_points_xy(
                    gen_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=20,
                    upsample_factor=8,
                    return_all_contours=False,
                )
                pts_true = sdf_to_airfoil_points_xy(
                    true_sdf_np[i],
                    spec=spec,
                    level=0.0,
                    min_points=20,
                    upsample_factor=8,
                    return_all_contours=False,
                )

                stats_gen = airfoil_statistics(pts_gen)
                stats_true = airfoil_statistics(pts_true)
                if stats_gen is not None:
                    geom_gen_list.append(stats_gen)
                if stats_true is not None:
                    geom_true_list.append(stats_true)

                row = {
                    'sample_index': n_gen + i,
                    'aoa_true': float(alpha_true_np[i]),
                    'aoa_pred': float(alpha_final_np[i]),
                    'geom_gen_ok': stats_gen is not None,
                    'geom_true_ok': stats_true is not None,
                }
                if stats_gen is not None:
                    row.update({f'gen_{k}': float(v) for k, v in stats_gen.items()})
                if stats_true is not None:
                    row.update({f'true_{k}': float(v) for k, v in stats_true.items()})
                rows.append(row)

            n_gen += bs

    if n_gen == 0 or sdf_numel is None:
        raise RuntimeError('No samples evaluated in Block A.')

    num_sdf_values = n_gen * sdf_numel
    block_a_metrics = {
        'generated_samples': int(n_gen),
        'sdf_mse': float(sdf_mse_sum / num_sdf_values),
        'sdf_mae': float(sdf_mae_sum / num_sdf_values),
        'aoa_mae': float(aoa_mae_sum / n_gen),
        'aoa_rmse': float((aoa_rmse_sum / n_gen) ** 0.5),
        'airfoil_statistics_generated_vs_true': {
            'max_thickness_generated': mean_stat(geom_gen_list, 'max_thickness'),
            'max_thickness_true': mean_stat(geom_true_list, 'max_thickness'),
            'mean_thickness_generated': mean_stat(geom_gen_list, 'mean_thickness'),
            'mean_thickness_true': mean_stat(geom_true_list, 'mean_thickness'),
            'x_max_thickness_generated': mean_stat(geom_gen_list, 'x_max_thickness'),
            'x_max_thickness_true': mean_stat(geom_true_list, 'x_max_thickness'),
            'max_camber_abs_generated': mean_stat(geom_gen_list, 'max_camber_abs'),
            'max_camber_abs_true': mean_stat(geom_true_list, 'max_camber_abs'),
            'mean_camber_generated': mean_stat(geom_gen_list, 'mean_camber'),
            'mean_camber_true': mean_stat(geom_true_list, 'mean_camber'),
            'x_max_camber_abs_generated': mean_stat(geom_gen_list, 'x_max_camber_abs'),
            'x_max_camber_abs_true': mean_stat(geom_true_list, 'x_max_camber_abs'),
            'le_thickness_mean_generated': mean_stat(geom_gen_list, 'le_thickness_mean'),
            'le_thickness_mean_true': mean_stat(geom_true_list, 'le_thickness_mean'),
            'le_thickness_max_generated': mean_stat(geom_gen_list, 'le_thickness_max'),
            'le_thickness_max_true': mean_stat(geom_true_list, 'le_thickness_max'),
            'le_camber_mean_generated': mean_stat(geom_gen_list, 'le_camber_mean'),
            'le_camber_mean_true': mean_stat(geom_true_list, 'le_camber_mean'),
        },
    }

    return block_a_metrics, pd.DataFrame(rows)


def plot_reconstruction_examples(unet, sampler, test_loader, device: str, spec, sdf_to_airfoil_points_xy,
                                 plot_dir: Path, num_examples: int = 5):
    unet.eval()
    examples = []

    with torch.no_grad():
        for c_batch, sdf_batch in test_loader:
            c_batch = c_batch.to(device).float()
            sdf_batch = sdf_batch.to(device).float()

            gen_sdf, _ = sampler.sample(
                model=unet,
                x0_cond=sdf_batch,
                c=c_batch,
            )

            for i in range(c_batch.shape[0]):
                if len(examples) >= num_examples:
                    break
                examples.append((
                    sdf_batch[i, 0].detach().cpu().numpy(),
                    gen_sdf[i, 0].detach().cpu().numpy(),
                ))
            if len(examples) >= num_examples:
                break

    if len(examples) == 0:
        print('No reconstruction examples available - skipping comparison plot.')
        return

    fig, ax = plt.subplots(len(examples), 2, figsize=(8, 2.8 * len(examples)))
    if len(examples) == 1:
        ax = np.asarray([ax])

    for i, (true_sdf, recon_sdf) in enumerate(examples):
        true_pts = sdf_to_airfoil_points_xy(
            true_sdf,
            spec=spec,
            level=0.0,
            min_points=20,
            upsample_factor=8,
            return_all_contours=False,
        )
        recon_pts = sdf_to_airfoil_points_xy(
            recon_sdf,
            spec=spec,
            level=0.0,
            min_points=20,
            upsample_factor=8,
            return_all_contours=False,
        )

        ax[i, 0].axis('equal')
        ax[i, 0].axis('off')
        ax[i, 0].set_xlim(-0.005, 1.005)
        ax[i, 0].set_ylim(-0.3, 0.3)
        ax[i, 0].set_title(f'True #{i + 1}')
        if true_pts is not None:
            ax[i, 0].scatter(true_pts[0], true_pts[1], s=2, color='#1f77b4')
        else:
            ax[i, 0].text(0.5, 0.5, 'no points', transform=ax[i, 0].transAxes, ha='center', va='center')

        ax[i, 1].axis('equal')
        ax[i, 1].axis('off')
        ax[i, 1].set_xlim(-0.005, 1.005)
        ax[i, 1].set_ylim(-0.3, 0.3)
        ax[i, 1].set_title(f'Reconstructed #{i + 1}')
        if recon_pts is not None:
            ax[i, 1].scatter(recon_pts[0], recon_pts[1], s=2, color='#d62728')
        else:
            ax[i, 1].text(0.5, 0.5, 'no points', transform=ax[i, 1].transAxes, ha='center', va='center')

    plt.tight_layout()
    plt.savefig(plot_dir / 'reconstruction_examples.png', dpi=200)
    plt.close(fig)


def plot_forward_diffusion(sdf_val, sampler, spec, sdf_to_airfoil_points_xy,
                           plot_dir: Path, device: str, idx: int = 222,
                           snapshot_steps=(0, 10, 30, 50, 799, 999), seed: int = 0):
    idx = max(0, min(idx, len(sdf_val) - 1))
    sdf_sample = np.asarray(sdf_val[idx:idx + 1], dtype=np.float32)
    sdf_vis = torch.from_numpy(sdf_sample).to(device).float()

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    eps = torch.randn(sdf_vis.shape, generator=g, device=device)

    fig, ax = plt.subplots(2, len(snapshot_steps), figsize=(20, 3.8))
    for i, step in enumerate(snapshot_steps):
        t = torch.tensor([step], device=device, dtype=torch.long)
        alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, sdf_vis.shape)
        x_noisy = torch.sqrt(alpha_bar_t) * sdf_vis + torch.sqrt(1.0 - alpha_bar_t) * eps

        sdf_img = x_noisy[0, 0].detach().cpu().numpy()
        im = ax[0, i].imshow(
            sdf_img,
            origin='lower',
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap='plasma',
            aspect='auto',
        )
        ax[0, i].set_title(f't={step}')
        ax[0, i].axis('off')
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location='left')

        pts = sdf_to_airfoil_points_xy(
            sdf_img,
            spec=spec,
            level=0.0,
            min_points=20,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1, i].axis('equal')
        ax[1, i].axis('off')
        ax[1, i].set_xlim(-0.005, 1.005)
        ax[1, i].set_ylim(-0.3, 0.3)
        if pts is not None:
            ax[1, i].scatter(pts[0], pts[1], s=2, color='#9467bd')
        else:
            ax[1, i].text(0.5, 0.5, 'no points', transform=ax[1, i].transAxes, ha='center', va='center')

    plt.tight_layout()
    plt.savefig(plot_dir / 'forward_diffusion_sdf.png', dpi=200)
    plt.close(fig)


def plot_reverse_diffusion(sdf_val, c_val, sampler, unet, spec, sdf_to_airfoil_points_xy,
                           plot_dir: Path, device: str, idx: int = 222,
                           snapshot_steps=(999, 799, 50, 30, 10, 0)):
    idx = max(0, min(idx, len(sdf_val) - 1))
    sdf_sample = np.asarray(sdf_val[idx:idx + 1], dtype=np.float32)
    c_sample = np.asarray(c_val[idx:idx + 1], dtype=np.float32)

    x0_cond = torch.from_numpy(sdf_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()

    _, _, snapshots = sampler.sample(
        model=unet,
        x0_cond=x0_cond,
        c=c_tensor,
        snapshot_steps=snapshot_steps,
        return_snapshots=True,
    )

    fig, ax = plt.subplots(2, len(snapshot_steps), figsize=(20, 3.8))
    for i, step in enumerate(snapshot_steps):
        sdf_img = snapshots[step]['x'][0, 0].detach().cpu().numpy()
        im = ax[0, i].imshow(
            sdf_img,
            origin='lower',
            extent=[spec.x_min, spec.x_max, spec.y_min, spec.y_max],
            cmap='plasma',
            aspect='auto',
        )
        ax[0, i].set_title(f't={step}')
        ax[0, i].axis('off')
        if i == 0:
            plt.colorbar(im, ax=ax[0, i], location='left')

        pts = sdf_to_airfoil_points_xy(
            sdf_img,
            spec=spec,
            level=0.0,
            min_points=20,
            upsample_factor=8,
            return_all_contours=False,
        )
        ax[1, i].axis('equal')
        ax[1, i].axis('off')
        ax[1, i].set_xlim(-0.005, 1.005)
        ax[1, i].set_ylim(-0.3, 0.3)
        if pts is not None:
            ax[1, i].scatter(pts[0], pts[1], s=2, color='#9467bd')
        else:
            ax[1, i].text(0.5, 0.5, 'no points', transform=ax[1, i].transAxes, ha='center', va='center')

    plt.tight_layout()
    plt.savefig(plot_dir / 'reverse_diffusion_sdf.png', dpi=200)
    plt.close(fig)


def subset_indices_for_fraction(n_samples: int, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(n_samples * fraction)))
    idx = rng.permutation(n_samples)[:n_keep]
    idx.sort()
    return idx


def plot_data_efficiency_summary(all_run_summaries: List[Dict], output_dir: Path):
    if len(all_run_summaries) == 0:
        return

    labels = [run['label'] for run in all_run_summaries]
    fractions = [run['fraction_percent'] for run in all_run_summaries]
    test_total = [run['test_metrics']['test_total_loss'] for run in all_run_summaries]
    sdf_mae = [run['block_a_metrics']['sdf_mae'] for run in all_run_summaries]
    aoa_mae = [run['block_a_metrics']['aoa_mae'] for run in all_run_summaries]

    plt.figure(figsize=(10, 6))
    plt.plot(fractions, test_total, marker='o', linewidth=2, label='Test total loss')
    plt.plot(fractions, sdf_mae, marker='s', linewidth=2, label='Block A SDF MAE')
    plt.plot(fractions, aoa_mae, marker='^', linewidth=2, label='Block A AoA MAE')
    plt.gca().invert_xaxis()
    plt.xticks(fractions, labels)
    plt.xlabel('Training data fraction')
    plt.ylabel('Metric value')
    plt.title('Data Efficiency Summary')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'data_efficiency_summary.png', dpi=200)
    plt.close()

    plt.figure(figsize=(11, 7))
    for run in all_run_summaries:
        epochs = range(1, len(run['history']['train_total']) + 1)
        plt.plot(epochs, run['history']['train_total'], linewidth=2, label=f"{run['label']} train")
        plt.plot(epochs, run['history']['val_total'], linestyle='--', linewidth=2, label=f"{run['label']} val")
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Total loss (log scale)')
    plt.title('Train/Val Curves Across Data Fractions')
    plt.grid(alpha=0.3)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / 'data_efficiency_train_val_comparison.png', dpi=200)
    plt.close()

    rows = []
    for run in all_run_summaries:
        row = {
            'label': run['label'],
            'fraction': run['fraction'],
            'fraction_percent': run['fraction_percent'],
            'n_train_samples': run['n_train_samples'],
        }
        row.update(run['test_metrics'])
        row.update({
            'block_a_generated_samples': run['block_a_metrics']['generated_samples'],
            'block_a_sdf_mse': run['block_a_metrics']['sdf_mse'],
            'block_a_sdf_mae': run['block_a_metrics']['sdf_mae'],
            'block_a_aoa_mae': run['block_a_metrics']['aoa_mae'],
            'block_a_aoa_rmse': run['block_a_metrics']['aoa_rmse'],
        })
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / 'data_efficiency_summary.csv', index=False)



# main ----------------------------------------------------------------



def parse_args():
    parser = argparse.ArgumentParser(description='Model A direct SDF training/evaluation script.')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Path to biased_data directory. Default: <repo>/data/biased_data')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory for logs, metrics, plots. Default: <repo>/outputs/model_a_direct_sdf')
    parser.add_argument('--checkpoint-dir', type=str, default=None,
                        help='Directory for model checkpoints. Default: <repo>/checkpoints')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help='Directory for cached SDF npy files. Default: <repo>/cache/sdf')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--H', type=int, default=32)
    parser.add_argument('--W', type=int, default=32)
    parser.add_argument('--T', type=int, default=1000)
    parser.add_argument('--clamp', type=float, default=0.10)
    parser.add_argument('--pad-x-frac', type=float, default=0.05)
    parser.add_argument('--pad-y-frac', type=float, default=0.10)
    parser.add_argument('--sdf-cache-chunk-size', type=int, default=512,
                        help='How many airfoils to convert to SDF at once when creating the cache.')
    parser.add_argument('--forward-plot-idx', type=int, default=222)
    parser.add_argument('--data-fractions', type=float, nargs='+', default=[1.0, 0.7, 0.5, 0.3, 0.1],
                        help='Training data fractions for the outer data efficiency loop.')
    parser.add_argument('--train', action='store_true',
                        help='Force training even if checkpoint exists.')
    return parser.parse_args()



def main():
    args = parse_args()

    script_path = Path(__file__).resolve()
    module_root = script_path.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = resolve_data_dir(repo_root, args.data_dir)
    output_dir = ensure_dir(resolve_path_arg(args.output_dir, repo_root) if args.output_dir else repo_root / 'outputs' / 'model_a_direct_sdf')
    checkpoint_dir = ensure_dir(resolve_path_arg(args.checkpoint_dir, repo_root) if args.checkpoint_dir else repo_root / 'checkpoints')
    cache_dir = ensure_dir(resolve_path_arg(args.cache_dir, repo_root) if args.cache_dir else repo_root / 'cache' / 'sdf')
    plot_dir = ensure_dir(output_dir / 'plots')
    metrics_dir = ensure_dir(output_dir / 'metrics')

    log_path = output_dir / 'run.log'
    log_file = open(log_path, 'w', encoding='utf-8')
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    print('==================================================')
    print('Model A - Direct SDF')
    print('==================================================')
    print(f'Repo root:      {repo_root}')
    print(f'Data dir:       {data_dir}')
    print(f'Output dir:     {output_dir}')
    print(f'Checkpoint dir: {checkpoint_dir}')
    print(f'Cache dir:      {cache_dir}')
    print(f'SDF chunk size: {args.sdf_cache_chunk_size}')

    if not data_dir.exists():
        raise FileNotFoundError(f'Data directory not found: {data_dir}')

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}')
    print(f'Torch version: {torch.__version__}')

    SDF, unet2D, sampler2D = load_local_modules(module_root)
    print(f'Loaded SDF from: {SDF.__file__}')
    print(f'Loaded UNet from: {unet2D.__file__}')
    print(f'Loaded sampler from: {sampler2D.__file__}')

    SDFGridSpec = SDF.SDFGridSpec
    batch_airfoils_to_sdf = SDF.batch_airfoils_to_sdf
    sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

    df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val = load_data(data_dir)
    condition_cols = ['mach', 'reynolds', 'cl_target', 'alpha']

    c_train_np = df_train[condition_cols].to_numpy(dtype=np.float32)
    c_val_np = df_val[condition_cols].to_numpy(dtype=np.float32)
    c_test_np = df_test[condition_cols].to_numpy(dtype=np.float32)
    del df_train, df_val, df_test
    gc.collect()

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    x_train_for_spec = torch.from_numpy(airfoils_train_np)

    spec, spec_dict, spec_key = build_sdf_spec(
        x_train=x_train_for_spec,
        SDFGridSpec=SDFGridSpec,
        H=args.H,
        W=args.W,
        clamp=args.clamp,
        pad_x_frac=args.pad_x_frac,
        pad_y_frac=args.pad_y_frac,
    )
    save_json(spec_dict, metrics_dir / 'sdf_spec.json')
    print(f'SDF spec: {spec_dict}')
    del x_train_for_spec
    gc.collect()

    _, cache_train = load_or_create_sdf_cache('train', airfoils_train_np, spec, spec_key,
                                              args.H, args.W, args.clamp, batch_airfoils_to_sdf, cache_dir,
                                              args.sdf_cache_chunk_size)
    del airfoils_train_np, airfoils_train
    gc.collect()

    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    _, cache_val = load_or_create_sdf_cache('val', airfoils_val_np, spec, spec_key,
                                            args.H, args.W, args.clamp, batch_airfoils_to_sdf, cache_dir,
                                            args.sdf_cache_chunk_size)
    del airfoils_val_np, airfoils_val
    gc.collect()

    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)
    _, cache_test = load_or_create_sdf_cache('test', airfoils_test_np, spec, spec_key,
                                             args.H, args.W, args.clamp, batch_airfoils_to_sdf, cache_dir,
                                             args.sdf_cache_chunk_size)
    del airfoils_test_np, airfoils_test
    gc.collect()

    train_dataset = ConditionSDFDataset(c_train_np, cache_train)
    val_dataset = ConditionSDFDataset(c_val_np, cache_val)
    test_dataset = ConditionSDFDataset(c_test_np, cache_test)

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    fractions = []
    for frac in args.data_fractions:
        frac = float(frac)
        if not (0.0 < frac <= 1.0):
            raise ValueError(f'Invalid data fraction {frac}. Expected values in (0, 1].')
        fractions.append(frac)

    all_run_summaries = []
    sdf_val_for_plot = np.load(cache_val, mmap_mode='r')

    for frac in fractions:
        frac_percent = int(round(frac * 100))
        frac_label = f'{frac_percent}pct'
        run_output_dir = ensure_dir(output_dir / frac_label)
        run_plot_dir = ensure_dir(run_output_dir / 'plots')
        run_metrics_dir = ensure_dir(run_output_dir / 'metrics')
        run_checkpoint_dir = ensure_dir(checkpoint_dir / frac_label)

        subset_idx = subset_indices_for_fraction(len(train_dataset), frac, args.seed)
        train_subset = torch.utils.data.Subset(train_dataset, subset_idx.tolist())
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True, drop_last=True)

        print('==================================================')
        print(f'Data efficiency run: {frac_percent}% ({len(subset_idx)} train samples)')
        print('==================================================')

        unet = unet2D.SimpleUNetAoAInit(
            H=args.H,
            W=args.W,
            x_channels=1,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)

        sampler = sampler2D.SimpleSampler_AoA(
            T=args.T,
            start_x=2e-5,
            end_x=6e-3,
            start_alpha=2e-5,
            end_alpha=6e-3,
            device=device,
        )
        print(unet)

        checkpoint_path = run_checkpoint_dir / 'modelA_unet_direct_sdf.pt'
        history_path = run_checkpoint_dir / 'modelA_unet_direct_sdf_history.json'

        if args.train and checkpoint_path.exists():
            checkpoint_path.unlink()
            print(f'Removed existing checkpoint because --train was set: {checkpoint_path}')
            if history_path.exists():
                history_path.unlink()

        history = train_or_load_model(
            unet=unet,
            sampler=sampler,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
            device=device,
            T=args.T,
            num_epochs=args.epochs,
            lr=args.lr,
        )

        pd.DataFrame(history).to_csv(run_metrics_dir / 'training_history.csv', index=False)
        save_json(history, run_metrics_dir / 'training_history.json')

        test_metrics = test_evaluation(unet, sampler, test_loader, device, args.T)
        save_json(test_metrics, run_metrics_dir / 'test_noise_metrics.json')
        print(f"Test total loss: {test_metrics['test_total_loss']:.6f}")
        print(f"Test SDF noise loss: {test_metrics['test_sdf_noise_loss']:.6f}")
        print(f"Test AoA noise loss: {test_metrics['test_aoa_noise_loss']:.6f}")

        plot_training_curves(history, test_metrics['test_total_loss'], run_plot_dir)

        block_a_metrics, airfoil_stats_df = evaluate_block_a(
            unet=unet,
            sampler=sampler,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        )
        save_json(block_a_metrics, run_metrics_dir / 'block_a_reconstruction_shape_metrics.json')
        airfoil_stats_df.to_csv(run_metrics_dir / 'block_a_airfoil_statistics_per_sample.csv', index=False)

        print('==================================================')
        print('Block A — Reconstruction / Shape Evaluation')
        print('==================================================')
        print(f"Generated samples: {block_a_metrics['generated_samples']}")
        print('--------------------------------------------------')
        print(f"SDF MSE:  {block_a_metrics['sdf_mse']:.6f}")
        print(f"SDF MAE:  {block_a_metrics['sdf_mae']:.6f}")
        print('--------------------------------------------------')
        stats = block_a_metrics['airfoil_statistics_generated_vs_true']
        print('airfoil statistics (generated vs true)')
        print(f"max thickness:      {stats['max_thickness_generated']:.6f}   vs   {stats['max_thickness_true']:.6f}")
        print(f"mean thickness:     {stats['mean_thickness_generated']:.6f}   vs   {stats['mean_thickness_true']:.6f}")
        print(f"x max thickness:    {stats['x_max_thickness_generated']:.6f}   vs   {stats['x_max_thickness_true']:.6f}")
        print(f"max camber abs:     {stats['max_camber_abs_generated']:.6f}   vs   {stats['max_camber_abs_true']:.6f}")
        print(f"mean camber:        {stats['mean_camber_generated']:.6f}   vs   {stats['mean_camber_true']:.6f}")
        print(f"x max camber abs:   {stats['x_max_camber_abs_generated']:.6f}   vs   {stats['x_max_camber_abs_true']:.6f}")
        print(f"LE thickness mean:  {stats['le_thickness_mean_generated']:.6f}   vs   {stats['le_thickness_mean_true']:.6f}")
        print(f"LE thickness max:   {stats['le_thickness_max_generated']:.6f}   vs   {stats['le_thickness_max_true']:.6f}")
        print(f"LE camber mean:     {stats['le_camber_mean_generated']:.6f}   vs   {stats['le_camber_mean_true']:.6f}")
        print('--------------------------------------------------')
        print('optional conditioning metrics')
        print(f"AoA MAE:  {block_a_metrics['aoa_mae']:.6f}")
        print(f"AoA RMSE: {block_a_metrics['aoa_rmse']:.6f}")

        plot_forward_diffusion(
            sdf_val=sdf_val_for_plot,
            sampler=sampler,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            plot_dir=run_plot_dir,
            device=device,
            idx=args.forward_plot_idx,
        )
        plot_reverse_diffusion(
            sdf_val=sdf_val_for_plot,
            c_val=c_val_np,
            sampler=sampler,
            unet=unet,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            plot_dir=run_plot_dir,
            device=device,
            idx=args.forward_plot_idx,
        )
        plot_reconstruction_examples(
            unet=unet,
            sampler=sampler,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            plot_dir=run_plot_dir,
            num_examples=5,
        )

        metadata = {
            'repo_root': str(repo_root),
            'data_dir': str(data_dir),
            'output_dir': str(run_output_dir),
            'checkpoint_path': str(checkpoint_path),
            'history_path': str(history_path),
            'cache_train': str(cache_train),
            'cache_val': str(cache_val),
            'cache_test': str(cache_test),
            'device': device,
            'seed': args.seed,
            'batch_size': args.batch_size,
            'epochs': args.epochs,
            'lr': args.lr,
            'H': args.H,
            'W': args.W,
            'T': args.T,
            'clamp': args.clamp,
            'pad_x_frac': args.pad_x_frac,
            'pad_y_frac': args.pad_y_frac,
            'data_fraction': frac,
            'data_fraction_percent': frac_percent,
            'n_train_samples': int(len(subset_idx)),
        }
        save_json(metadata, run_output_dir / 'run_metadata.json')

        all_run_summaries.append({
            'label': frac_label,
            'fraction': frac,
            'fraction_percent': frac_percent,
            'n_train_samples': int(len(subset_idx)),
            'history': history,
            'test_metrics': test_metrics,
            'block_a_metrics': block_a_metrics,
        })

    del sdf_val_for_plot
    plot_data_efficiency_summary(all_run_summaries, output_dir)

    print('==================================================')
    print('Saved outputs:')
    print(f'- log:        {log_path}')
    print(f'- runs:       {output_dir}')
    print(f'- checkpoints:{checkpoint_dir}')
    print('==================================================')


if __name__ == '__main__':
    main()
