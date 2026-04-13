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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

class scaler:
    def __init__(self, mean_std):
        self.mean = mean_std[0]
        self.std = mean_std[1]

    def transform(self, x):
        if isinstance(x, torch.Tensor):
            mean_temp = torch.tensor(self.mean, dtype=torch.float32, device=x.device)
            std_temp = torch.tensor(self.std, dtype=torch.float32, device=x.device)
            return (x - mean_temp) / std_temp
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.std

    def inverse_transform(self, x):
        if isinstance(x, torch.Tensor):
            mean_temp = torch.tensor(self.mean, dtype=torch.float32, device=x.device)
            std_temp = torch.tensor(self.std, dtype=torch.float32, device=x.device)
            return (x * std_temp) + mean_temp
        return (np.asarray(x, dtype=np.float32) * self.std) + self.mean

try:
    if __package__:
        from .components import SDF
        from .metrics import canonicalize_airfoil_loop, evaluate_block_a_latent_new, shape_distance, test_evaluation_latent_new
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
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF
    from metrics import canonicalize_airfoil_loop, evaluate_block_a_latent_new, shape_distance, test_evaluation_latent_new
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


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def build_repro_metadata(device: str) -> dict:
    meta = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": device,
        "seed": SEED,
        "python_version": sys.version,
        "python_executable": sys.executable,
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
FORWARD_PLOT_IDX = 222
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True

EXTERNAL_ROOT = Path("/cluster/home/pdeboer/thesis/external/AIAA_Diffusion-main")
EXTERNAL_ROOT_LOCAL = Path(__file__).resolve().parents[3] / "external" / "AIAA_Diffusion-main"
BEZIER_AE_CHECKPOINT = "bezier_autoencoder"
DDM_BASELINE_CHECKPOINT = "ddm_baseline.pth"
DDM_WEIGHTS = (1.0, 0.25)


class AirfoilBezierEvalDataset(Dataset):
    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        conditions_scaled_np: np.ndarray,
        alpha_scaled_np: np.ndarray,
        alpha_true_np: np.ndarray,
        init_sdf_cache_path: Path,
        target_sdf_cache_path: Path,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_scaled_np = np.asarray(conditions_scaled_np, dtype=np.float32)
        self.alpha_scaled_np = np.asarray(alpha_scaled_np, dtype=np.float32).reshape(-1, 1)
        self.alpha_true_np = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)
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
        return int(self.conditions_scaled_np.shape[0])

    def __getitem__(self, idx: int):
        self._ensure_sdf_open()
        x_init = torch.from_numpy(self.init_airfoils_np[idx].copy())
        x_target = torch.from_numpy(self.target_airfoils_np[idx].copy())
        c_scaled = torch.from_numpy(self.conditions_scaled_np[idx].copy())
        alpha_scaled = torch.from_numpy(self.alpha_scaled_np[idx].copy())
        alpha_true = torch.from_numpy(self.alpha_true_np[idx].copy())
        init_sdf = torch.from_numpy(np.asarray(self._init_sdf_np[idx], dtype=np.float32).copy())
        target_sdf = torch.from_numpy(np.asarray(self._target_sdf_np[idx], dtype=np.float32).copy())
        return x_init, x_target, c_scaled, alpha_scaled, alpha_true, init_sdf, target_sdf


def resolve_external_root() -> Path:
    if EXTERNAL_ROOT.exists():
        return EXTERNAL_ROOT
    return EXTERNAL_ROOT_LOCAL


def resolve_external_checkpoint(root: Path, name: str) -> Path:
    direct = root / "model_data" / "model_checkpoints" / name
    if direct.exists():
        return direct
    matches = sorted(root.rglob(name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing external checkpoint '{name}' under {root}")


def load_external_models(device: str):
    external_root = resolve_external_root()
    ae_path = resolve_external_checkpoint(external_root, BEZIER_AE_CHECKPOINT)
    ddm_path = resolve_external_checkpoint(external_root, DDM_BASELINE_CHECKPOINT)

    bae_model = torch.load(ae_path, map_location=device, weights_only=False).to(device)
    bae_model.eval()
    try:
        bae_model.change_auto_batch(True)
    except Exception:
        pass

    payload = torch.load(ddm_path, map_location=device, weights_only=False)
    unet = payload["unet"].to(device)
    unet.eval()
    sampler = payload["sampler"]
    params_mean_std = payload["params_mean_std"]
    aoas_mean_std = payload["aoas_mean_std"]
    return {
        "bae_model": bae_model,
        "unet": unet,
        "sampler": sampler,
        "param_scaler": scaler(params_mean_std),
        "alpha_scaler": scaler(aoas_mean_std),
        "ae_path": ae_path,
        "ddm_path": ddm_path,
    }


def evaluate_bezier_autoencoder(bae_model, x_np, sdf_np, spec, device: str, batch_size: int = 128):
    bae_model.eval()
    xy_mse_sum = 0.0
    xy_mae_sum = 0.0
    shape_mse_sum = 0.0
    shape_mae_sum = 0.0
    n_items = 0
    xy_pairs = 0
    shape_pairs = 0

    with torch.no_grad():
        for start in range(0, len(x_np), batch_size):
            end = min(start + batch_size, len(x_np))
            x_batch = torch.from_numpy(np.asarray(x_np[start:end], dtype=np.float32).copy()).to(device)
            z = bae_model.encode(x_batch, z_ae_mode=True, scale_input=True)
            recon_xy, _, _ = bae_model.decode_z(z, z_ae_mode=True, denormalize_output=True, normalized_data=False)

            recon_np_raw = recon_xy.detach().cpu().numpy().astype(np.float32)
            true_np_raw = x_batch.detach().cpu().numpy().astype(np.float32)
            recon_np = []
            true_np = []
            for i in range(recon_np_raw.shape[0]):
                recon_loop = canonicalize_airfoil_loop(recon_np_raw[i])
                true_loop = canonicalize_airfoil_loop(true_np_raw[i])
                if recon_loop is None or true_loop is None:
                    continue
                recon_np.append(recon_loop)
                true_np.append(true_loop)
            if recon_np:
                recon_np = np.stack(recon_np, axis=0).astype(np.float32)
                true_np = np.stack(true_np, axis=0).astype(np.float32)
                recon_t = torch.from_numpy(recon_np).to(device)
                true_t = torch.from_numpy(true_np).to(device)
                xy_mse_sum += F.mse_loss(recon_t, true_t, reduction="sum").item()
                xy_mae_sum += F.l1_loss(recon_t, true_t, reduction="sum").item()
                xy_pairs += int(recon_np.shape[0])
                for j in range(recon_np.shape[0]):
                    shape_dist = shape_distance(recon_np[j], true_np[j])
                    if shape_dist is not None:
                        shape_mse_sum += shape_dist["mse"] * shape_dist["numel"]
                        shape_mae_sum += shape_dist["mae"] * shape_dist["numel"]
                        shape_pairs += shape_dist["numel"]
            n_items += int(x_batch.shape[0])

    xy_numel = xy_pairs * 2 * 400 if xy_pairs > 0 else 0
    return {
        "xy_recon_mse": float(xy_mse_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "xy_recon_mae": float(xy_mae_sum / xy_numel) if xy_numel > 0 else float("nan"),
        "shape_recon_mse": float(shape_mse_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "shape_recon_mae": float(shape_mae_sum / shape_pairs) if shape_pairs > 0 else float("nan"),
        "n_test": int(n_items),
    }


def main(prepared):
    script_path = Path(__file__).resolve()
    local_root = script_path.parent
    output_dir = ensure_dir(Path(OUTPUT_DIR) if OUTPUT_DIR else local_root / "outputs" / "frac100")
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
                raise RuntimeError("Requested cuda for model_kandidat1_1_bezierbaseline, but CUDA is not available.")
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        init_airfoils_val_np = prepared["init_airfoils_val_np"]
        target_airfoils_val_np = prepared["target_airfoils_val_np"]
        init_airfoils_test_np = prepared["init_airfoils_test_np"]
        target_airfoils_test_np = prepared["target_airfoils_test_np"]
        c_val_np = prepared["c_val_np"]
        c_test_np = prepared["c_test_np"]
        alpha_test_np = prepared["alpha_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_init_test = prepared["cache_init_test"]
        cache_target_test = prepared["cache_target_test"]

        save_json(spec_dict, metrics_dir / "sdf_spec_a_new.json")

        external = load_external_models(device)
        bae_model = external["bae_model"]
        unet = external["unet"]
        sampler = external["sampler"]
        param_scaler = external["param_scaler"]
        alpha_scaler = external["alpha_scaler"]

        c_val_scaled_np = param_scaler.transform(np.asarray(c_val_np, dtype=np.float32)).astype(np.float32)
        c_test_scaled_np = param_scaler.transform(np.asarray(c_test_np, dtype=np.float32)).astype(np.float32)
        alpha_test_scaled_np = alpha_scaler.transform(np.asarray(alpha_test_np, dtype=np.float32)).astype(np.float32)
        alpha_test_true_np = np.asarray(alpha_test_np, dtype=np.float32)

        target_sdf_test_np = np.load(cache_target_test, mmap_mode="r")
        ae_test_metrics = evaluate_bezier_autoencoder(bae_model, target_airfoils_test_np, target_sdf_test_np, spec, device=device)
        save_json(ae_test_metrics, metrics_dir / "sdf_ae_test_metrics_a_new.json")
        save_json({"source": str(external["ae_path"])}, metrics_dir / "sdf_ae_history_a_new.json")

        test_dataset = AirfoilBezierEvalDataset(
            init_airfoils_np=init_airfoils_test_np,
            target_airfoils_np=target_airfoils_test_np,
            conditions_scaled_np=c_test_scaled_np,
            alpha_scaled_np=alpha_test_scaled_np,
            alpha_true_np=alpha_test_true_np,
            init_sdf_cache_path=cache_init_test,
            target_sdf_cache_path=cache_target_test,
        )
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        history = {"train_total": [], "val_total": []}
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)
        save_json(history, metrics_dir / "training_history_a_new.json")

        test_metrics = test_evaluation_latent_new(
            unet=unet,
            sampler=sampler,
            bae_model=bae_model,
            test_loader=test_loader,
            device=device,
            weights=DDM_WEIGHTS,
        )
        save_json(test_metrics, metrics_dir / "test_noise_metrics_a_new.json")

        block_a_metrics, airfoil_stats_df = evaluate_block_a_latent_new(
            unet=unet,
            sampler=sampler,
            bae_model=bae_model,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_utils=SDF,
            alpha_scaler=alpha_scaler,
        )
        save_json(block_a_metrics, metrics_dir / "block_a_reconstruction_shape_metrics_a_new.json")
        save_json(block_a_metrics, metrics_dir / "generation_metrics_a_new.json")
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)

        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        save_json(
            {
                "source_bezier_ae": str(external["ae_path"]),
                "source_ddm": str(external["ddm_path"]),
                "conditioning_columns": ["mach", "reynolds", "cl_target", "min_area"],
                "min_area_definition": "area_target * area_initial",
                "aoa_target_column": "alpha",
            },
            output_dir / "run_summary.json",
        )

        if SAVE_DIFFUSION_PLOTS:
            plot_sdf_autoencoder_reconstructions(
                x_batch=target_airfoils_test_np,
                bae_model=bae_model,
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
                bae_model=bae_model,
                sampler=sampler,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="forward_diffusion_sdf_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(target_airfoils_val_np) - 1),
            )
            plot_true_vs_generated_airfoils_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                target_airfoils_xy=target_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                alpha_true_test=alpha_test_true_np.reshape(-1),
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                alpha_scaler=alpha_scaler,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_a_new.png",
                seed=SEED,
                selected_indices=[108, 67, 139, 119, 42],
            )
            plot_latent_chain_a_new(
                init_airfoils_xy=init_airfoils_test_np,
                c_scaled_test=c_test_scaled_np,
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="latent_chain_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(init_airfoils_test_np) - 1),
            )
            plot_reverse_diffusion_a_new(
                init_airfoils_xy=init_airfoils_val_np,
                target_airfoils_xy=target_airfoils_val_np,
                c_scaled_val=c_val_scaled_np,
                bae_model=bae_model,
                sampler=sampler,
                unet=unet,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="reverse_diffusion_sdf_a_new.png",
                idx=min(FORWARD_PLOT_IDX, len(init_airfoils_val_np) - 1),
            )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
