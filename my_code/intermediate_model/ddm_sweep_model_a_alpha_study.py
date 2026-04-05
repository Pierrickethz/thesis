from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import wandb

import pipeline as base
from components import SDF, sampler2D_a, unet2D_a
from metrics.model_a_metrics import evaluate_block_a_latent_new, test_evaluation_latent_new
from models import model_a


repo_root = Path(__file__).resolve().parent.parent.parent

SWEEP_NAME = "ddm_model_a_alpha_study"
FRACTIONS = [100]

CONDITIONING_MODES = [
    "full",
    "zero_alpha_in_c",
    "no_alpha_input",
    "no_alpha_anywhere",
]
ALPHA_LOSS_WEIGHT_OPTIONS = [0.0, 0.1, 0.25, 0.5, 1.0]
ALPHA_PENALTY_WEIGHT_OPTIONS = [0.0, 1e-4, 1e-3, 1e-2]
T_OPTIONS = [100, 150, 200]
END_X_OPTIONS = [0.0065, 0.0075, 0.0080, 0.0085, 0.0090]
LR_OPTIONS = [2e-4, 3e-4, 4e-4]
EPOCH_OPTIONS = [120, 160, 200]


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


def parse_args():
    parser = argparse.ArgumentParser(description="Model-A DDM sweep with alpha-conditioning ablations.")
    parser.add_argument("--count", type=int, default=24, help="Number of random configs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for the random subset.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/model_a/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="model_a_ddm_alpha_study", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_a_ddm_alpha_study", help="W&B group name.")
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


def build_run_tag(config: dict) -> str:
    end_x_tag = str(config["end_x"]).replace(".", "p")
    alpha_w_tag = str(config["alpha_loss_weight"]).replace(".", "p")
    penalty_tag = str(config["alpha_penalty_weight"]).replace(".", "p")
    lr_tag = f"{config['lr']:.0e}".replace("-0", "-").replace("+0", "")
    return (
        f"{config['conditioning_mode']}_aw{alpha_w_tag}_ap{penalty_tag}_"
        f"T{config['T']}_endx{end_x_tag}_lr{lr_tag}_ep{config['epochs']}"
    )


def sample_configs(count: int, seed: int) -> list[dict]:
    all_configs = list(
        itertools.product(
            CONDITIONING_MODES,
            ALPHA_LOSS_WEIGHT_OPTIONS,
            ALPHA_PENALTY_WEIGHT_OPTIONS,
            T_OPTIONS,
            END_X_OPTIONS,
            LR_OPTIONS,
            EPOCH_OPTIONS,
        )
    )
    rng = random.Random(seed)
    rng.shuffle(all_configs)

    configs = []
    for conditioning_mode, alpha_loss_weight, alpha_penalty_weight, T, end_x, lr, epochs in all_configs[:count]:
        config = {
            "conditioning_mode": conditioning_mode,
            "alpha_loss_weight": float(alpha_loss_weight),
            "alpha_penalty_weight": float(alpha_penalty_weight),
            "T": int(T),
            "end_x": float(end_x),
            "lr": float(lr),
            "epochs": int(epochs),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def prepare_datasets(prepared, fraction: int):
    train_dataset = AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_train_np"],
        prepared["target_airfoils_train_np"],
        prepared["c_train_np"],
        prepared["cache_init_train"],
        prepared["cache_target_train"],
    )
    val_dataset = AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_val_np"],
        prepared["target_airfoils_val_np"],
        prepared["c_val_np"],
        prepared["cache_init_val"],
        prepared["cache_target_val"],
    )
    test_dataset = AirfoilPairConditionSDFDataset(
        prepared["init_airfoils_test_np"],
        prepared["target_airfoils_test_np"],
        prepared["c_test_np"],
        prepared["cache_init_test"],
        prepared["cache_target_test"],
    )

    n_train_total = len(train_dataset)
    n_train_fraction = int(round(n_train_total * fraction / 100.0))
    n_train_fraction = max(1, min(n_train_total, n_train_fraction))
    train_idx = np.random.RandomState(model_a.SEED).permutation(n_train_total)[:n_train_fraction].tolist()
    train_subset = Subset(train_dataset, train_idx)

    train_loader = DataLoader(train_subset, batch_size=model_a.BATCH_SIZE, shuffle=True, drop_last=len(train_subset) >= model_a.BATCH_SIZE)
    val_loader = DataLoader(val_dataset, batch_size=model_a.BATCH_SIZE, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=model_a.BATCH_SIZE, shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader, n_train_fraction


def train_shared_ae(prepared, sweep_root: Path, device: str):
    ae_root = ensure_dir(sweep_root / "shared_ae")
    checkpoint_path = ae_root / f"sdf_ae_{model_a.SDF_AE_CHECKPOINT_TAG}.pt"
    history_path = ae_root / f"sdf_ae_history_{model_a.SDF_AE_CHECKPOINT_TAG}.json"

    sdf_model = SDF.SpatialSDFAutoencoder(
        H=model_a.H,
        W=model_a.W,
        latent_channels=model_a.SDF_AE_LATENT_CHANNELS,
        latent_h=model_a.SDF_AE_LATENT_H,
        latent_w=model_a.SDF_AE_LATENT_W,
        channels=model_a.SDF_AE_CHANNELS,
    ).to(device)

    if checkpoint_path.exists():
        state_dict = torch.load(checkpoint_path, map_location=device)
        sdf_model.load_state_dict(state_dict)
        history = load_json(history_path) if history_path.exists() else {"train": [], "val": []}
        return sdf_model, checkpoint_path, history

    target_sdf_train_np = np.load(prepared["cache_target_train"], mmap_mode="r")
    target_sdf_val_np = np.load(prepared["cache_target_val"], mmap_mode="r")
    sdf_model, history = model_a.train_or_load_sdf_autoencoder(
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


def train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device: str, config: dict):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=config["lr"])

    for epoch in range(1, config["epochs"] + 1):
        if epoch == 1:
            print(epoch, end="")
        else:
            print(f",{epoch}", end="")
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
            loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            total_loss = loss_x + config["alpha_loss_weight"] * loss_alpha + config["alpha_penalty_weight"] * alpha_penalty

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
                loss_alpha = F.mse_loss(alpha_noise_pred, alpha_noise)
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                total_loss = loss_x + config["alpha_loss_weight"] * loss_alpha + config["alpha_penalty_weight"] * alpha_penalty

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)

    print()
    return history


def collect_metrics(wrapper_unet, sampler, sdf_model, test_loader, prepared, device: str):
    test_metrics = test_evaluation_latent_new(wrapper_unet, sampler, sdf_model, test_loader, device, sampler.T)
    block_metrics, _ = evaluate_block_a_latent_new(
        unet=wrapper_unet,
        sampler=sampler,
        sdf_model=sdf_model,
        test_loader=test_loader,
        device=device,
        spec=prepared["spec"],
        sdf_to_airfoil_points_xy=SDF.sdf_to_airfoil_points_xy,
    )
    return test_metrics, block_metrics


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = []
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
    model_a.set_seed(model_a.SEED)
    print("[ddm_sweep_model_a_alpha_study] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[ddm_sweep_model_a_alpha_study] finished prepare_data_a()", flush=True)

    sweep_root = ensure_dir(repo_root / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("[ddm_sweep_model_a_alpha_study] preparing shared AE", flush=True)
    sdf_model, ae_checkpoint_path, ae_history = train_shared_ae(prepared_a, sweep_root, device)
    print(f"[ddm_sweep_model_a_alpha_study] shared AE ready: {ae_checkpoint_path}", flush=True)

    configs = sample_configs(args.count, args.seed)
    save_json({"selected_count": len(configs), "seed": args.seed}, sweep_root / "sweep_config.json")

    results = []
    for idx, config in enumerate(configs, start=1):
        print(f"\n[{idx}/{len(configs)}] {config['run_tag']}", flush=True)
        run_root = ensure_dir(sweep_root / config["run_tag"])
        run_output_dir = ensure_dir(run_root / "frac100")
        metrics_dir = ensure_dir(run_output_dir / "metrics")

        train_loader, val_loader, test_loader, n_train_fraction = prepare_datasets(prepared_a, 100)

        base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=model_a.SDF_AE_LATENT_CHANNELS,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        wrapper_unet = ConditioningModeWrapper(base_unet, conditioning_mode=config["conditioning_mode"]).to(device)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=config["T"],
            start_x=model_a.A_NEW_START_X,
            end_x=config["end_x"],
            start_alpha=model_a.A_NEW_START_ALPHA,
            end_alpha=model_a.A_NEW_END_ALPHA,
            device=device,
        )

        history = train_ddm_config(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device, config)
        save_json(history, metrics_dir / "training_history_a_new.json")
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)

        noise_metrics, generation_metrics = collect_metrics(wrapper_unet, sampler, sdf_model, test_loader, prepared_a, device)
        save_json(noise_metrics, metrics_dir / "test_noise_metrics_a_new.json")
        save_json(generation_metrics, metrics_dir / "generation_metrics_a_new.json")

        row = {
            "status": "ok",
            "fraction": 100,
            "n_train_fraction": n_train_fraction,
            "ae_checkpoint_path": str(ae_checkpoint_path),
            **config,
            "latent_mse": generation_metrics.get("latent_mse"),
            "sdf_mse": generation_metrics.get("sdf_mse"),
            "sdf_mae": generation_metrics.get("sdf_mae"),
            "aoa_mae": generation_metrics.get("aoa_mae"),
            "aoa_rmse": generation_metrics.get("aoa_rmse"),
            "aoa_bias": generation_metrics.get("aoa_bias"),
            "aoa_corr": generation_metrics.get("aoa_corr"),
            "contour_extraction_success_rate": generation_metrics.get("contour_extraction_success_rate"),
            "ddm_test_total_loss": noise_metrics.get("test_total_loss"),
            "ddm_test_latent_loss": noise_metrics.get("test_latent_noise_loss"),
            "ddm_test_alpha_loss": noise_metrics.get("test_aoa_noise_loss"),
            "run_output_dir": str(run_output_dir),
        }

        wandb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=config["run_tag"],
            config=row,
            reinit=True,
        )
        wandb.log(row)
        for key, value in row.items():
            wandb_run.summary[key] = value
        wandb_run.finish()

        results.append(row)
        write_csv(results, sweep_root / "sweep_results.csv")
        save_json(results, sweep_root / "sweep_results.json")
        save_json({**config, "fraction": 100}, run_root / "ddm_run_config.json")

    ok_rows = [r for r in results if r["status"] == "ok" and r.get("sdf_mse") is not None and r.get("latent_mse") is not None]
    if ok_rows:
        best_by_sdf = min(ok_rows, key=lambda r: r["sdf_mse"])
        best_by_latent = min(ok_rows, key=lambda r: r["latent_mse"])
        ranked = sorted(
            ok_rows,
            key=lambda r: (
                r["sdf_mse"],
                r["latent_mse"],
            ),
        )
        save_json(best_by_sdf, sweep_root / "best_by_sdf_mse.json")
        save_json(best_by_latent, sweep_root / "best_by_latent_mse.json")
        save_json(ranked[:5], sweep_root / "top5_by_sdf_then_latent.json")
        print("\nBest by sdf_mse:", json.dumps(best_by_sdf, indent=2), flush=True)
        print("\nBest by latent_mse:", json.dumps(best_by_latent, indent=2), flush=True)


if __name__ == "__main__":
    main()
