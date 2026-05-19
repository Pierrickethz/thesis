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
    from .components import SDF, sampler2D_a, unet2D_a
    from .metrics import evaluate_block_a, test_evaluation
    from .plotting.plotting_a import (
        plot_forward_diffusion_a,
        plot_reverse_diffusion_a,
        plot_sdf_chain_direct_a,
        plot_training_chain_direct_a,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a,
    )
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF, sampler2D_a, unet2D_a
    from metrics import evaluate_block_a, test_evaluation
    from plotting.plotting_a import (
        plot_forward_diffusion_a,
        plot_reverse_diffusion_a,
        plot_sdf_chain_direct_a,
        plot_training_chain_direct_a,
        plot_training_curves,
        plot_true_vs_generated_airfoils_a,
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


def save_torch_payload(obj, path: Path) -> None:
    torch.save(obj, path)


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
EPOCHS = 300
LR = 5e-4
H = 64
W = 64
T = 100
CLAMP = 0.10
PAD_X_FRAC = 0.05
PAD_Y_FRAC = 0.10
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = True
SAVE_TRAINING_PLOTS = False
SAVE_DIFFUSION_PLOTS = True
SAVE_DIFFUSION_CHECKPOINT = True

CONDITIONING_MODE = "no_alpha_anywhere"
ALPHA_LOSS_WEIGHT = 0.5
ALPHA_LOSS_TYPE = "mse"
ALPHA_PENALTY_WEIGHT = 1e-5
RUN_TAG = "sdf_onestep_no_alpha_anywhere_step5_mse_aw0p5_ap1e-05_T100_endx0p01_lr0p0005_ep300_r0"
MODEL_B_SDF_CHECKPOINT_TAG = RUN_TAG
A_NEW_START_X = 1e-4
A_NEW_END_X = 1e-2
A_NEW_START_ALPHA = 1e-5
A_NEW_END_ALPHA = 1.5e-3
A_NEW_NOISE_STD_X = 0.1
A_NEW_NOISE_STD_ALPHA = 0.1
DELTA_CLAMP = 2.0 * CLAMP
STEP_COMPRESSION = 5
PLOT_SAMPLE_INDICES = [108, 67, 139, 42, 13]

SDF_CHANNELS = 1


def resolve_data_dir(repo_root: Path, data_dir_arg):
    if data_dir_arg is not None:
        return resolve_path_arg(data_dir_arg, repo_root)
    return (repo_root / "data" / "biased_data").resolve()


def resolve_path_arg(path_arg, base_dir: Path) -> Path:
    path = Path(path_arg).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


class AirfoilPairConditionSDFDataset(Dataset):
    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        conditions_np: np.ndarray,
        init_sdf_cache_path: Path | None = None,
        target_sdf_cache_path: Path | None = None,
        init_sdf_np: np.ndarray | None = None,
        target_sdf_np: np.ndarray | None = None,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.conditions_np = np.asarray(conditions_np, dtype=np.float32)
        self.init_sdf_cache_path = Path(init_sdf_cache_path) if init_sdf_cache_path is not None else None
        self.target_sdf_cache_path = Path(target_sdf_cache_path) if target_sdf_cache_path is not None else None
        self._init_sdf_np = np.asarray(init_sdf_np, dtype=np.float32) if init_sdf_np is not None else None
        self._target_sdf_np = np.asarray(target_sdf_np, dtype=np.float32) if target_sdf_np is not None else None

    def _ensure_sdf_open(self):
        if self._init_sdf_np is None and self.init_sdf_cache_path is not None:
            self._init_sdf_np = np.load(self.init_sdf_cache_path, mmap_mode="r")
        if self._target_sdf_np is None and self.target_sdf_cache_path is not None:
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


def compute_alpha_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=0.25)
    return F.mse_loss(pred, target)


def clamp_raw_sdf_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -CLAMP, CLAMP)


def clamp_delta_tensor(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, -DELTA_CLAMP, DELTA_CLAMP)


def normalize_delta01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp((x + DELTA_CLAMP) / (2.0 * DELTA_CLAMP), 0.0, 1.0)


def denormalize_delta01(x01: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x01, 0.0, 1.0) * (2.0 * DELTA_CLAMP) - DELTA_CLAMP


def train_ddm_config(wrapper_unet, sampler, train_loader, val_loader, device: str):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=LR)
    checkpoint_root = ensure_dir(Path(CHECKPOINT_DIR))
    latest_resume_path = checkpoint_root / "resume_checkpoint_latest.pt"
    best_resume_path = checkpoint_root / "resume_checkpoint_best_val.pt"
    best_val_total = float("inf")

    for epoch in range(1, EPOCHS + 1):
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
        sys.stdout.flush()
        wrapper_unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()
            x0_cond = init_sdf_batch
            x_0 = normalize_delta01(clamp_delta_tensor(target_sdf_batch - init_sdf_batch))
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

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
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()
                x0_cond = init_sdf_batch
                x_0 = normalize_delta01(clamp_delta_tensor(target_sdf_batch - init_sdf_batch))
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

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

        resume_payload = {
            "epoch": epoch,
            "model_state_dict": wrapper_unet.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "config": {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "T": T,
                "end_x": A_NEW_END_X,
                "lr": LR,
                "epochs": EPOCHS,
                "repeat_index": 1,
                "run_tag": RUN_TAG,
                "fraction": TRAIN_FRACTION,
                "device": device,
            },
            "history": history,
            "rng_state": collect_rng_state(device),
        }
        save_torch_payload(resume_payload, latest_resume_path)

        current_val_total = history["val_total"][-1]
        if current_val_total < best_val_total:
            best_val_total = current_val_total
            save_torch_payload(resume_payload, best_resume_path)

    print()
    return history, opt


def main(prepared):
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    data_dir = resolve_data_dir(repo_root, DATA_DIR)
    output_dir = ensure_dir(resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_b_sdf_onestep")
    checkpoint_dir = ensure_dir(resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "my_code" / "checkpoints" / "model_b_sdf_onestep")
    cache_dir = ensure_dir(resolve_path_arg(CACHE_DIR, repo_root) if CACHE_DIR else repo_root / "my_code" / "cache" / "Model_A_SDF")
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
                raise RuntimeError("Requested cuda for model_b_sdf_onestep, but CUDA is not available.")
            device = "cuda"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

        init_airfoils_train_np = prepared["pair_curr_airfoils_train_np"]
        target_airfoils_train_np = prepared["pair_next_airfoils_train_np"]
        init_airfoils_val_np = prepared["pair_curr_airfoils_val_np"]
        target_airfoils_val_np = prepared["pair_next_airfoils_val_np"]
        init_airfoils_test_np = prepared["pair_curr_airfoils_test_np"]
        target_airfoils_test_np = prepared["pair_next_airfoils_test_np"]
        c_train_np = prepared["train_pairs"]["pair_conditions_np"]
        c_val_np = prepared["val_pairs"]["pair_conditions_np"]
        c_test_np = prepared["test_pairs"]["pair_conditions_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        pair_counts = {
            "train": int(prepared["train_pairs"]["num_pairs"]),
            "val": int(prepared["val_pairs"]["num_pairs"]),
            "test": int(prepared["test_pairs"]["num_pairs"]),
        }
        delta_norm_stats = prepared["delta_norm_stats"]
        global DELTA_CLAMP
        DELTA_CLAMP = float(delta_norm_stats["clip_abs"])

        print(
            "model_b_sdf_onestep delta normalization: "
            f"clip_abs={DELTA_CLAMP:.6e}, "
            f"min={delta_norm_stats['min']:.6e}, "
            f"max={delta_norm_stats['max']:.6e}, "
            f"abs_p99.5={delta_norm_stats['abs_p995']:.6e}"
        )

        save_json(spec_dict, metrics_dir / "sdf_spec_model_b_sdf_onestep.json")
        save_json(delta_norm_stats, metrics_dir / "delta_norm_stats_model_b_sdf_onestep.json")

        train_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_train_np,
            target_airfoils_train_np,
            c_train_np,
            init_sdf_np=prepared["pair_curr_sdf_train_np"],
            target_sdf_np=prepared["pair_next_sdf_train_np"],
        )
        val_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_val_np,
            target_airfoils_val_np,
            c_val_np,
            init_sdf_np=prepared["pair_curr_sdf_val_np"],
            target_sdf_np=prepared["pair_next_sdf_val_np"],
        )
        test_dataset = AirfoilPairConditionSDFDataset(
            init_airfoils_test_np,
            target_airfoils_test_np,
            c_test_np,
            init_sdf_np=prepared["pair_curr_sdf_test_np"],
            target_sdf_np=prepared["pair_next_sdf_test_np"],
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

        base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=SDF_CHANNELS,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        unet = ConditioningModeWrapper(base_unet, CONDITIONING_MODE).to(device)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=T,
            start_x=A_NEW_START_X,
            end_x=A_NEW_END_X,
            start_alpha=A_NEW_START_ALPHA,
            end_alpha=A_NEW_END_ALPHA,
            noise_std_x=A_NEW_NOISE_STD_X,
            noise_std_alpha=A_NEW_NOISE_STD_ALPHA,
            device=device,
        )

        checkpoint_path = checkpoint_dir / f"model_b_sdf_onestep_unet_{MODEL_B_SDF_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_b_sdf_onestep_unet_history_{MODEL_B_SDF_CHECKPOINT_TAG}.json"

        if checkpoint_path.exists() and history_path.exists() and not FORCE_TRAIN:
            print(f"Loading local DDM checkpoint: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device)
            unet.load_state_dict(state_dict)
            history = load_json(history_path) if history_path.exists() else {
                "train_total": [],
                "train_latent": [],
                "train_alpha": [],
                "val_total": [],
                "val_latent": [],
                "val_alpha": [],
            }
            optimizer = None
            if SAVE_DIFFUSION_CHECKPOINT and not checkpoint_path.exists():
                torch.save(unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
        else:
            history, optimizer = train_ddm_config(unet, sampler, train_loader, val_loader, device)
            if SAVE_DIFFUSION_CHECKPOINT:
                torch.save(unet.state_dict(), checkpoint_path)
                save_json(history, history_path)
                save_torch_payload(
                    {
                        "epoch": EPOCHS,
                        "model_state_dict": unet.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": {
                            "conditioning_mode": CONDITIONING_MODE,
                            "alpha_loss_type": ALPHA_LOSS_TYPE,
                            "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                            "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                            "T": T,
                            "end_x": A_NEW_END_X,
                            "lr": LR,
                            "epochs": EPOCHS,
                            "repeat_index": 1,
                            "run_tag": RUN_TAG,
                            "fraction": TRAIN_FRACTION,
                            "device": device,
                        },
                        "history": history,
                        "rng_state": collect_rng_state(device),
                    },
                    checkpoint_dir / f"resume_checkpoint_final_{MODEL_B_SDF_CHECKPOINT_TAG}.pt",
                )
        metrics_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_model_b_sdf_onestep.csv", index=False)
        save_json(history, metrics_dir / "training_history_model_b_sdf_onestep.json")

        test_metrics = test_evaluation(
            unet,
            sampler,
            test_loader,
            device,
            T,
            delta_clamp=DELTA_CLAMP,
            sdf_clamp=CLAMP,
        )
        save_json(test_metrics, metrics_dir / "test_noise_metrics_model_b_sdf_onestep.json")

        if SAVE_TRAINING_PLOTS:
            history_for_plot = {"train_total": history["train_total"], "val_total": history["val_total"]}
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_model_b_sdf_onestep.png")

        val_one_step_metrics, val_one_step_df = evaluate_block_a(
            unet=unet,
            sampler=sampler,
            test_loader=val_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            delta_clamp=DELTA_CLAMP,
            metric_label="teacher-forced one-step current->next sdf (val)",
        )
        test_one_step_metrics, test_one_step_df = evaluate_block_a(
            unet=unet,
            sampler=sampler,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            delta_clamp=DELTA_CLAMP,
            metric_label="teacher-forced one-step current->next sdf (test)",
        )
        for df, pair_meta in (
            (val_one_step_df, prepared["val_pairs"]),
            (test_one_step_df, prepared["test_pairs"]),
        ):
            if len(df) == len(pair_meta["pair_case_nums_np"]):
                df.insert(1, "case_num", np.asarray(pair_meta["pair_case_nums_np"], dtype=np.int64))
                df.insert(2, "step_curr", np.asarray(pair_meta["pair_slice_curr_np"], dtype=np.int64))
                df.insert(3, "step_next", np.asarray(pair_meta["pair_slice_next_np"], dtype=np.int64))
        save_json(val_one_step_metrics, metrics_dir / "teacher_forced_one_step_val_summary.json")
        save_json(test_one_step_metrics, metrics_dir / "teacher_forced_one_step_test_summary.json")
        save_json(test_one_step_metrics, metrics_dir / "generation_metrics_model_b_sdf_onestep.json")
        metrics_dir.mkdir(parents=True, exist_ok=True)
        csv_dir = ensure_dir(metrics_dir / "csv")
        val_one_step_df.to_csv(csv_dir / "teacher_forced_one_step_val_metrics.csv", index=False)
        test_one_step_df.to_csv(csv_dir / "teacher_forced_one_step_test_metrics.csv", index=False)
        save_json(build_repro_metadata(device), output_dir / "reproducibility.json")
        save_torch_payload(collect_rng_state(device), output_dir / "rng_state_final.pt")

        if SAVE_DIFFUSION_PLOTS:
            init_sdf_val_for_plot = np.asarray(prepared["pair_curr_sdf_val_np"], dtype=np.float32)
            target_sdf_val_for_plot = np.asarray(prepared["pair_next_sdf_val_np"], dtype=np.float32)
            target_sdf_test_for_plot = np.asarray(prepared["pair_next_sdf_test_np"], dtype=np.float32)
            init_sdf_test_for_plot = np.asarray(prepared["pair_curr_sdf_test_np"], dtype=np.float32)
            init_sdf_train_for_plot = np.asarray(prepared["pair_curr_sdf_train_np"], dtype=np.float32)
            target_sdf_train_for_plot = np.asarray(prepared["pair_next_sdf_train_np"], dtype=np.float32)

            plot_forward_diffusion_a(
                init_sdf_val=init_sdf_val_for_plot,
                target_sdf_val=target_sdf_val_for_plot,
                sampler=sampler,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="forward_diffusion_sdf_onestep.png",
                delta_clamp=DELTA_CLAMP,
                idx=FORWARD_PLOT_IDX,
            )
            plot_true_vs_generated_airfoils_a(
                init_sdf_test=np.asarray(prepared["pair_curr_sdf_val_np"], dtype=np.float32),
                target_sdf_test=np.asarray(prepared["pair_next_sdf_val_np"], dtype=np.float32),
                c_test=c_val_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="teacher_forced_one_step_val.png",
                delta_clamp=DELTA_CLAMP,
                seed=SEED,
                n_samples=5,
                titles=("current", "target next", "generated next"),
                debug_label="model_b_sdf_onestep_val",
                selected_indices=PLOT_SAMPLE_INDICES,
            )
            plot_true_vs_generated_airfoils_a(
                init_sdf_test=init_sdf_test_for_plot,
                target_sdf_test=target_sdf_test_for_plot,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="teacher_forced_one_step_test.png",
                delta_clamp=DELTA_CLAMP,
                seed=SEED,
                n_samples=5,
                titles=("current", "target next", "generated next"),
                debug_label="model_b_sdf_onestep",
                selected_indices=PLOT_SAMPLE_INDICES,
            )
            plot_sdf_chain_direct_a(
                init_sdf=init_sdf_test_for_plot,
                target_sdf=target_sdf_test_for_plot,
                c_test=c_test_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="sdf_chain_model_b_sdf_onestep.png",
                delta_clamp=DELTA_CLAMP,
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_test_for_plot) - 1),
                seed=SEED,
                current_title="x_t current",
                target_title="target next",
                generated_title="generated next",
            )
            plot_training_chain_direct_a(
                init_sdf_train=init_sdf_train_for_plot,
                target_sdf_train=target_sdf_train_for_plot,
                c_train=c_train_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="training_chain_model_b_sdf_onestep.png",
                delta_clamp=DELTA_CLAMP,
                idx=min(FORWARD_PLOT_IDX, len(init_sdf_train_for_plot) - 1),
                seed=SEED,
                target_title="train target next",
                generated_title="train generated next",
            )
            plot_reverse_diffusion_a(
                init_sdf_val=init_sdf_val_for_plot,
                target_sdf_val=target_sdf_val_for_plot,
                c_val=c_val_np,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=sdf_test_plot_dir,
                device=device,
                filename="reverse_diffusion_sdf_onestep.png",
                delta_clamp=DELTA_CLAMP,
                idx=FORWARD_PLOT_IDX,
            )

        save_json(
            {
                "data_dir": str(data_dir),
                "train_fraction": TRAIN_FRACTION,
                "n_train_fraction": n_train_fraction,
                "checkpoint_path": str(checkpoint_path),
                "pair_counts": pair_counts,
                "seed": SEED,
                "checkpoint_tag": MODEL_B_SDF_CHECKPOINT_TAG,
                "representation": "direct_sdf_64x64",
                "training_target": "delta_sdf_next_minus_current",
                "input_shape": [SDF_CHANNELS, H, W],
                "start_x": A_NEW_START_X,
                "end_x": A_NEW_END_X,
                "start_alpha": A_NEW_START_ALPHA,
                "end_alpha": A_NEW_END_ALPHA,
                "noise_std_x": A_NEW_NOISE_STD_X,
                "noise_std_alpha": A_NEW_NOISE_STD_ALPHA,
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "delta_clamp": DELTA_CLAMP,
                "delta_normalization": "[0,1] with train-set global clip",
                "step_compression": STEP_COMPRESSION,
                "delta_norm_stats_path": str(metrics_dir / "delta_norm_stats_model_b_sdf_onestep.json"),
                "teacher_forced_val_summary": "metrics/teacher_forced_one_step_val_summary.json",
                "teacher_forced_test_summary": "metrics/teacher_forced_one_step_test_summary.json",
            },
            output_dir / "run_metadata.json",
        )
        save_json(
            {
                "conditioning_mode": CONDITIONING_MODE,
                "alpha_loss_type": ALPHA_LOSS_TYPE,
                "alpha_loss_weight": ALPHA_LOSS_WEIGHT,
                "alpha_penalty_weight": ALPHA_PENALTY_WEIGHT,
                "T": T,
                "end_x": A_NEW_END_X,
                "noise_std_x": A_NEW_NOISE_STD_X,
                "noise_std_alpha": A_NEW_NOISE_STD_ALPHA,
                "lr": LR,
                "epochs": EPOCHS,
                "run_tag": RUN_TAG,
                "delta_clamp": DELTA_CLAMP,
            },
            output_dir / "ddm_run_config.json",
        )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
