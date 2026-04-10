from __future__ import annotations

import argparse
import csv
import itertools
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
from torch.utils.data import DataLoader, Subset
import wandb


_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from model_kandidat1_1 import model as kandidat_model
from model_kandidat1_1 import pipeline as kandidat_pipeline
from model_kandidat1_1.components import SDF, sampler2D_a, unet2D_a
from model_kandidat1_1.metrics import evaluate_block_a_latent_new, test_evaluation_latent_new


repo_root = Path(__file__).resolve().parent.parent.parent

SWEEP_NAME = "ddm_model_kandidat1_1_heavy"
FRACTIONS = [100]

BEST_CONFIG = {
    "conditioning_mode": "no_alpha_anywhere",
    "alpha_loss_type": "mse",
    "alpha_loss_weight": 0.5,
    "alpha_penalty_weight": 1e-5,
    "T": 150,
    "end_x": 0.0075,
    "lr": 5.0e-4,
    "epochs": 200,
    "batch_size": 32,
    "grad_clip": 1.0,
    "weight_decay": 0.0,
    "repeat_index": 0,
}
BASELINE_RUN_TAG = kandidat_model.RUN_TAG
BASELINE_SOURCE_SWEEP_NAME = kandidat_model.SOURCE_SWEEP_NAME

CONDITIONING_MODES = [
    "no_alpha_anywhere",
    "no_alpha_input",
    "zero_alpha_in_c",
]
ALPHA_LOSS_TYPES = ["mse", "huber"]
ALPHA_LOSS_WEIGHT_OPTIONS = [0.35, 0.5, 0.65, 0.8]
ALPHA_PENALTY_WEIGHT_OPTIONS = [0.0, 1e-6, 1e-5, 5e-5, 1e-4]
T_OPTIONS = [130, 140, 150, 160, 180]
END_X_OPTIONS = [0.00675, 0.0070, 0.00725, 0.0075, 0.00775, 0.0080, 0.00825]
LR_OPTIONS = [3.5e-4, 4.0e-4, 4.5e-4, 5.0e-4, 5.5e-4, 6.0e-4]
EPOCH_OPTIONS = [180, 200, 220, 240]
BATCH_SIZE_OPTIONS = [24, 32, 40]
GRAD_CLIP_OPTIONS = [0.75, 1.0, 1.25, 1.5]
WEIGHT_DECAY_OPTIONS = [0.0, 1e-6, 1e-5]
REPEAT_OPTIONS = [0, 1, 2, 3]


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


def parse_args():
    parser = argparse.ArgumentParser(description="Heavy refinement sweep around the current best model_kandidat1_1 DDM setup.")
    parser.add_argument("--count", type=int, default=96, help="Number of configs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for subset selection.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder under outputs/model_kandidat1_1/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="model_kandidat1_1_ddm_heavy", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_kandidat1_1_ddm_heavy", help="W&B group name.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")
    parser.add_argument(
        "--warmstart-from-baseline",
        action="store_true",
        help="Initialize each run from the current best baseline checkpoint before training.",
    )
    return parser.parse_args()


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


def build_repro_metadata(device: str, seed: int) -> dict:
    meta = {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "device": device,
        "seed": seed,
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


def configure_reproducibility(device: str, seed: int) -> None:
    kandidat_model.set_seed(seed)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def choose_device(device_arg: str) -> str:
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is not available.")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_run_tag(config: dict) -> str:
    end_x_tag = str(config["end_x"]).replace(".", "p")
    alpha_w_tag = str(config["alpha_loss_weight"]).replace(".", "p")
    penalty_tag = str(config["alpha_penalty_weight"]).replace(".", "p")
    lr_tag = str(config["lr"]).replace(".", "p")
    wd_tag = str(config["weight_decay"]).replace(".", "p")
    gc_tag = str(config["grad_clip"]).replace(".", "p")
    return (
        f"{config['conditioning_mode']}_{config['alpha_loss_type']}_"
        f"aw{alpha_w_tag}_ap{penalty_tag}_T{config['T']}_endx{end_x_tag}_"
        f"lr{lr_tag}_ep{config['epochs']}_bs{config['batch_size']}_"
        f"gc{gc_tag}_wd{wd_tag}_r{config['repeat_index']}"
    )


def build_centered_configs() -> list[dict]:
    configs = []
    for conditioning_mode, alpha_loss_type, alpha_loss_weight, alpha_penalty_weight, T, end_x, lr, epochs, batch_size, grad_clip, weight_decay, repeat_index in itertools.product(
        CONDITIONING_MODES,
        ALPHA_LOSS_TYPES,
        ALPHA_LOSS_WEIGHT_OPTIONS,
        ALPHA_PENALTY_WEIGHT_OPTIONS,
        T_OPTIONS,
        END_X_OPTIONS,
        LR_OPTIONS,
        EPOCH_OPTIONS,
        BATCH_SIZE_OPTIONS,
        GRAD_CLIP_OPTIONS,
        WEIGHT_DECAY_OPTIONS,
        REPEAT_OPTIONS,
    ):
        config = {
            "conditioning_mode": conditioning_mode,
            "alpha_loss_type": alpha_loss_type,
            "alpha_loss_weight": float(alpha_loss_weight),
            "alpha_penalty_weight": float(alpha_penalty_weight),
            "T": int(T),
            "end_x": float(end_x),
            "lr": float(lr),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "grad_clip": float(grad_clip),
            "weight_decay": float(weight_decay),
            "repeat_index": int(repeat_index),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def score_config(config: dict) -> tuple[float, ...]:
    center = BEST_CONFIG
    return (
        0.0 if config["conditioning_mode"] == center["conditioning_mode"] else 1.0,
        0.0 if config["alpha_loss_type"] == center["alpha_loss_type"] else 1.0,
        abs(config["alpha_loss_weight"] - center["alpha_loss_weight"]),
        abs(config["alpha_penalty_weight"] - center["alpha_penalty_weight"]),
        abs(config["T"] - center["T"]),
        abs(config["end_x"] - center["end_x"]),
        abs(config["lr"] - center["lr"]),
        abs(config["epochs"] - center["epochs"]),
        abs(config["batch_size"] - center["batch_size"]),
        abs(config["grad_clip"] - center["grad_clip"]),
        abs(config["weight_decay"] - center["weight_decay"]),
        abs(config["repeat_index"] - center["repeat_index"]),
    )


def select_configs(count: int, seed: int) -> list[dict]:
    all_configs = build_centered_configs()
    all_configs.sort(key=lambda cfg: (score_config(cfg), cfg["run_tag"]))
    if count >= len(all_configs):
        return all_configs

    rng = torch.Generator()
    rng.manual_seed(seed)
    head_count = min(max(12, count // 3), len(all_configs), count)
    selected = list(all_configs[:head_count])
    remaining = all_configs[head_count:]

    if len(selected) < count and remaining:
        perm = torch.randperm(len(remaining), generator=rng).tolist()
        for idx in perm:
            selected.append(remaining[idx])
            if len(selected) >= count:
                break
    return selected


def prepare_datasets(prepared, fraction: int, batch_size: int, seed: int):
    train_dataset = kandidat_model.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_train_np"],
        prepared["target_airfoils_train_np"],
        prepared["c_train_np"],
        prepared["cache_init_train"],
        prepared["cache_target_train"],
    )
    val_dataset = kandidat_model.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_val_np"],
        prepared["target_airfoils_val_np"],
        prepared["c_val_np"],
        prepared["cache_init_val"],
        prepared["cache_target_val"],
    )
    test_dataset = kandidat_model.AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_test_np"],
        prepared["target_airfoils_test_np"],
        prepared["c_test_np"],
        prepared["cache_init_test"],
        prepared["cache_target_test"],
    )

    n_train_total = len(train_dataset)
    n_train_fraction = int(round(n_train_total * fraction / 100.0))
    n_train_fraction = max(1, min(n_train_total, n_train_fraction))
    train_idx = np.random.RandomState(seed).permutation(n_train_total)[:n_train_fraction].tolist()
    train_subset = Subset(train_dataset, train_idx)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_subset) >= batch_size,
        generator=loader_generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader, n_train_fraction


def train_shared_ae(prepared, sweep_root: Path, device: str):
    ae_root = ensure_dir(sweep_root / "shared_ae")
    checkpoint_path = ae_root / f"sdf_ae_{kandidat_model.SDF_AE_CHECKPOINT_TAG}.pt"
    history_path = ae_root / f"sdf_ae_history_{kandidat_model.SDF_AE_CHECKPOINT_TAG}.json"

    sdf_model = SDF.SpatialSDFAutoencoder(
        H=kandidat_model.H,
        W=kandidat_model.W,
        latent_channels=kandidat_model.SDF_AE_LATENT_CHANNELS,
        latent_h=kandidat_model.SDF_AE_LATENT_H,
        latent_w=kandidat_model.SDF_AE_LATENT_W,
        channels=kandidat_model.SDF_AE_CHANNELS,
    ).to(device)

    target_sdf_train_np = np.load(prepared["cache_target_train"], mmap_mode="r")
    target_sdf_val_np = np.load(prepared["cache_target_val"], mmap_mode="r")
    sdf_model, history = kandidat_model.train_or_load_sdf_autoencoder(
        sdf_model=sdf_model,
        train_sdf_np=target_sdf_train_np,
        val_sdf_np=target_sdf_val_np,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        device=device,
        save_checkpoint=True,
    )
    torch.save(sdf_model.state_dict(), checkpoint_path)
    save_json(history, history_path)
    return sdf_model, checkpoint_path, history


def compute_alpha_loss(pred: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(pred, target, delta=0.25)
    return F.mse_loss(pred, target)


def train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device: str, config: dict, checkpoint_dir: Path):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    latest_resume_path = checkpoint_dir / "resume_checkpoint_latest.pt"
    best_resume_path = checkpoint_dir / "resume_checkpoint_best_val.pt"
    best_val_total = float("inf")

    for epoch in range(1, config["epochs"] + 1):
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
            with torch.no_grad():
                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
            alpha_0 = c_batch[:, 3:4]

            bs = c_batch.shape[0]
            t = torch.randint(0, config["T"], (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            loss_x = F.mse_loss(x_noise_pred, x_noise)
            loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, config["alpha_loss_type"])
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = loss_x + config["alpha_loss_weight"] * loss_alpha + config["alpha_penalty_weight"] * alpha_penalty

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), config["grad_clip"])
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
                x0_cond = sdf_model.encode_sdf(init_sdf_batch)
                x_0 = sdf_model.encode_sdf(target_sdf_batch)
                alpha_0 = c_batch[:, 3:4]

                bs = c_batch.shape[0]
                t = torch.randint(0, config["T"], (bs,), device=device).long()
                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = wrapper_unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                loss_x = F.mse_loss(x_noise_pred, x_noise)
                loss_alpha = compute_alpha_loss(alpha_noise_pred, alpha_noise, config["alpha_loss_type"])
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = loss_x + config["alpha_loss_weight"] * loss_alpha + config["alpha_penalty_weight"] * alpha_penalty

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
            "config": dict(config),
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


def collect_metrics(wrapper_unet, sampler, sdf_model, test_loader, prepared, device: str, config: dict):
    test_metrics = test_evaluation_latent_new(wrapper_unet, sampler, sdf_model, test_loader, device, config["T"])
    block_metrics, airfoil_stats_df = evaluate_block_a_latent_new(
        unet=wrapper_unet,
        sampler=sampler,
        sdf_model=sdf_model,
        test_loader=test_loader,
        device=device,
        spec=prepared["spec"],
        sdf_to_airfoil_points_xy=SDF.sdf_to_airfoil_points_xy,
    )
    return test_metrics, block_metrics, airfoil_stats_df


def resolve_baseline_ddm_checkpoint() -> Path | None:
    candidate_roots = [Path("/cluster/home/pdeboer/thesis"), repo_root]
    for root in candidate_roots:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / BASELINE_SOURCE_SWEEP_NAME
            / BASELINE_RUN_TAG
            / "checkpoints"
            / f"model_a_unet_{BASELINE_RUN_TAG}.pt"
        )
        if candidate.exists():
            return candidate
    return None


def maybe_warmstart_unet(wrapper_unet, device: str) -> Path | None:
    checkpoint_path = resolve_baseline_ddm_checkpoint()
    if checkpoint_path is None:
        return None
    state_dict = torch.load(checkpoint_path, map_location=device)
    wrapper_unet.load_state_dict(state_dict)
    return checkpoint_path


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    configure_reproducibility(device, args.seed)

    print("[ddm_sweep_model_kandidat1_1_heavy] starting prepare_data_a()", flush=True)
    prepared_a = kandidat_pipeline.prepare_data_a()
    print("[ddm_sweep_model_kandidat1_1_heavy] finished prepare_data_a()", flush=True)

    sweep_root = ensure_dir(repo_root / "outputs" / "model_kandidat1_1" / "ddm_sweeps" / args.sweep_name)
    print("[ddm_sweep_model_kandidat1_1_heavy] preparing shared AE", flush=True)
    sdf_model, ae_checkpoint_path, _ = train_shared_ae(prepared_a, sweep_root, device)
    print(f"[ddm_sweep_model_kandidat1_1_heavy] shared AE ready: {ae_checkpoint_path}", flush=True)

    configs = select_configs(args.count, args.seed)
    save_json(
        {
            "selected_count": len(configs),
            "seed": args.seed,
            "device": device,
            "warmstart_from_baseline": bool(args.warmstart_from_baseline),
            "best_config_center": BEST_CONFIG,
            "space": {
                "conditioning_modes": CONDITIONING_MODES,
                "alpha_loss_types": ALPHA_LOSS_TYPES,
                "alpha_loss_weight_options": ALPHA_LOSS_WEIGHT_OPTIONS,
                "alpha_penalty_weight_options": ALPHA_PENALTY_WEIGHT_OPTIONS,
                "T_options": T_OPTIONS,
                "end_x_options": END_X_OPTIONS,
                "lr_options": LR_OPTIONS,
                "epoch_options": EPOCH_OPTIONS,
                "batch_size_options": BATCH_SIZE_OPTIONS,
                "grad_clip_options": GRAD_CLIP_OPTIONS,
                "weight_decay_options": WEIGHT_DECAY_OPTIONS,
                "repeat_options": REPEAT_OPTIONS,
            },
            "reproducibility": build_repro_metadata(device, args.seed),
        },
        sweep_root / "sweep_config.json",
    )

    results = []
    for idx, config in enumerate(configs, start=1):
        print(f"\n[{idx}/{len(configs)}] {config['run_tag']}", flush=True)
        run_root = ensure_dir(sweep_root / config["run_tag"])
        run_output_dir = ensure_dir(run_root / "frac100")
        metrics_dir = ensure_dir(run_output_dir / "metrics")
        checkpoint_dir = ensure_dir(run_root / "checkpoints")

        run_seed = int(args.seed + 1000 * config["repeat_index"])
        configure_reproducibility(device, run_seed)
        train_loader, val_loader, test_loader, n_train_fraction = prepare_datasets(
            prepared_a,
            fraction=100,
            batch_size=config["batch_size"],
            seed=run_seed,
        )

        base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=kandidat_model.SDF_AE_LATENT_CHANNELS,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        wrapper_unet = ConditioningModeWrapper(base_unet, config["conditioning_mode"]).to(device)

        warmstart_checkpoint = None
        if args.warmstart_from_baseline:
            warmstart_checkpoint = maybe_warmstart_unet(wrapper_unet, device)
            if warmstart_checkpoint is not None:
                print(f"[ddm_sweep_model_kandidat1_1_heavy] warmstart: {warmstart_checkpoint}", flush=True)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=config["T"],
            start_x=kandidat_model.A_NEW_START_X,
            end_x=config["end_x"],
            start_alpha=kandidat_model.A_NEW_START_ALPHA,
            end_alpha=kandidat_model.A_NEW_END_ALPHA,
            device=device,
        )

        status = "ok"
        error_message = None
        metrics_row = {}
        wandb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=f"{config['run_tag']}_frac100",
            config={
                **config,
                "fraction": 100,
                "seed": run_seed,
                "ae_checkpoint_tag": kandidat_model.SDF_AE_CHECKPOINT_TAG,
                "ae_source_sweep": kandidat_model.SOURCE_SWEEP_NAME,
                "baseline_run_tag": BASELINE_RUN_TAG,
                "warmstart_from_baseline": bool(args.warmstart_from_baseline),
                "sweep_name": args.sweep_name,
            },
            reinit=True,
        )
        try:
            history, optimizer = train_ddm_config(
                wrapper_unet,
                sampler,
                sdf_model,
                train_loader,
                val_loader,
                device,
                config,
                checkpoint_dir,
            )
            checkpoint_path = checkpoint_dir / f"model_a_unet_{config['run_tag']}.pt"
            history_path = checkpoint_dir / f"model_a_unet_history_{config['run_tag']}.json"
            torch.save(wrapper_unet.state_dict(), checkpoint_path)
            save_json(history, history_path)
            save_torch_payload(
                {
                    "epoch": config["epochs"],
                    "model_state_dict": wrapper_unet.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": {
                        **config,
                        "fraction": 100,
                        "device": device,
                        "seed": run_seed,
                        "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint),
                    },
                    "history": history,
                    "rng_state": collect_rng_state(device),
                },
                checkpoint_dir / f"resume_checkpoint_final_{config['run_tag']}.pt",
            )
            save_json(history, metrics_dir / "training_history_a_new.json")
            pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)

            noise_metrics, generation_metrics, airfoil_stats_df = collect_metrics(
                wrapper_unet,
                sampler,
                sdf_model,
                test_loader,
                prepared_a,
                device,
                config,
            )
            save_json(noise_metrics, metrics_dir / "test_noise_metrics_a_new.json")
            save_json(generation_metrics, metrics_dir / "generation_metrics_a_new.json")
            airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)
            save_json(build_repro_metadata(device, run_seed), run_root / "reproducibility.json")
            save_torch_payload(collect_rng_state(device), run_root / "rng_state_final.pt")
            save_json(
                {
                    **config,
                    "fraction": 100,
                    "device": device,
                    "seed": run_seed,
                    "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint),
                    "ae_checkpoint_path": str(ae_checkpoint_path),
                },
                run_root / "ddm_run_config.json",
            )

            metrics_row = {
                "generated_samples": generation_metrics.get("generated_samples"),
                "sdf_mse": generation_metrics.get("sdf_mse"),
                "sdf_mae": generation_metrics.get("sdf_mae"),
                "latent_mse": generation_metrics.get("latent_mse"),
                "aoa_mae": generation_metrics.get("aoa_mae"),
                "aoa_rmse": generation_metrics.get("aoa_rmse"),
                "aoa_bias": generation_metrics.get("aoa_bias"),
                "aoa_corr": generation_metrics.get("aoa_corr"),
                "contour_extraction_success_rate": generation_metrics.get("contour_extraction_success_rate"),
                "ddm_test_total_loss": noise_metrics.get("test_total_loss"),
                "ddm_test_latent_loss": noise_metrics.get("test_latent_loss"),
                "ddm_test_alpha_loss": noise_metrics.get("test_alpha_loss"),
                "ddm_checkpoint_path": str(checkpoint_path),
                "run_output_dir": str(run_output_dir),
            }
            print(
                "[ddm_sweep_model_kandidat1_1_heavy] "
                f"finished {config['run_tag']} sdf_mse={metrics_row.get('sdf_mse')} "
                f"latent_mse={metrics_row.get('latent_mse')}",
                flush=True,
            )
        except Exception as exc:
            status = "failed"
            error_message = str(exc)
            print(
                f"[ddm_sweep_model_kandidat1_1_heavy] run failed {config['run_tag']}: {error_message}",
                flush=True,
            )

        row = {
            "status": status,
            "error": error_message,
            "fraction": 100,
            "n_train_fraction": n_train_fraction,
            "device": device,
            "seed": run_seed,
            "ae_checkpoint_path": str(ae_checkpoint_path),
            "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint),
            **config,
            **metrics_row,
        }
        wandb.log(row)
        for key, value in row.items():
            if key != "error":
                wandb_run.summary[key] = value
        if error_message:
            wandb_run.summary["error"] = error_message
        wandb_run.finish()

        results.append(row)
        write_csv(results, sweep_root / "sweep_results.csv")
        save_json(results, sweep_root / "sweep_results.json")

    ok_rows = [r for r in results if r["status"] == "ok" and r.get("sdf_mse") is not None and r.get("latent_mse") is not None]
    if ok_rows:
        best_by_sdf = min(ok_rows, key=lambda r: r["sdf_mse"])
        best_by_latent = min(ok_rows, key=lambda r: r["latent_mse"])
        save_json(best_by_sdf, sweep_root / "best_by_sdf_mse.json")
        save_json(best_by_latent, sweep_root / "best_by_latent_mse.json")
        print("\nBest by sdf_mse:", json.dumps(best_by_sdf, indent=2), flush=True)
        print("\nBest by latent_mse:", json.dumps(best_by_latent, indent=2), flush=True)


if __name__ == "__main__":
    main()
