from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

try:
    import wandb
except Exception:
    wandb = None

try:
    if __package__:
        from . import model, pipeline
        from .bezier_ae import BezierAutoencoder, loss_reg_fn
        from .components.unet1D_a import SimpleUNetAoAInit
        from .components.sampler1D_a import SimpleSampler_AoA
        from .metrics import (
            evaluate_block_a_latent_new,
            test_evaluation_latent_new,
        )
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model
    import pipeline
    from bezier_ae import BezierAutoencoder, loss_reg_fn
    from components.unet1D_a import SimpleUNetAoAInit
    from components.sampler1D_a import SimpleSampler_AoA
    from metrics import evaluate_block_a_latent_new, test_evaluation_latent_new


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs" / "overnight_sweeps"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_BATCH_SIZE = 32
GLOBAL_SWEEP_SEED = int(os.environ.get("BEZIER_SWEEP_SEED", "42"))
AE_SWEEP_COUNT = int(os.environ.get("BEZIER_AE_SWEEP_COUNT", "5"))
DDM_SWEEP_COUNT = int(os.environ.get("BEZIER_DDM_SWEEP_COUNT", "5"))
SEED_SWEEP_COUNT = int(os.environ.get("BEZIER_SEED_SWEEP_COUNT", "5"))
START_STAGE = int(os.environ.get("BEZIER_START_STAGE", "1"))

WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
WANDB_MODE = os.environ.get("WANDB_MODE", "online")
WANDB_PROJECT_PREFIX = os.environ.get("BEZIER_WANDB_PREFIX", "bezier-overnight")
WANDB_GROUP = os.environ.get("BEZIER_WANDB_GROUP", "bezier-overnight")
AE_WANDB_PROJECT = f"{WANDB_PROJECT_PREFIX}-ae"
DDM_WANDB_PROJECT = f"{WANDB_PROJECT_PREFIX}-ddm"
SEED_WANDB_PROJECT = f"{WANDB_PROJECT_PREFIX}-seed"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def try_git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            out = subprocess.check_output(args, cwd=ROOT, stderr=subprocess.DEVNULL, text=True)
            return out.strip()
        except Exception:
            return None

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
    }


def capture_repro_bundle(run_root: Path) -> None:
    repro_dir = ensure_dir(run_root / "repro")
    shutil.copy2(Path(__file__), repro_dir / "overnight_bezier_sweep.py")
    save_json(
        {
            "root": str(ROOT),
            "device": DEVICE,
            "default_batch_size": DEFAULT_BATCH_SIZE,
            "global_seed": GLOBAL_SWEEP_SEED,
            "counts": {
                "ae": AE_SWEEP_COUNT,
                "ddm": DDM_SWEEP_COUNT,
                "seed": SEED_SWEEP_COUNT,
            },
            "wandb": {
                "entity": WANDB_ENTITY,
                "mode": WANDB_MODE,
                "project_prefix": WANDB_PROJECT_PREFIX,
                "group": WANDB_GROUP,
                "projects": {
                    "ae": AE_WANDB_PROJECT,
                    "ddm": DDM_WANDB_PROJECT,
                    "seed": SEED_WANDB_PROJECT,
                },
            },
            "python": {
                "version": os.sys.version,
            },
            "libraries": {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "wandb": getattr(wandb, "__version__", None) if wandb is not None else None,
            },
            "env": {
                "WANDB_ENTITY": os.environ.get("WANDB_ENTITY"),
                "WANDB_MODE": os.environ.get("WANDB_MODE"),
                "BEZIER_WANDB_PREFIX": os.environ.get("BEZIER_WANDB_PREFIX"),
                "BEZIER_WANDB_GROUP": os.environ.get("BEZIER_WANDB_GROUP"),
                "BEZIER_SWEEP_SEED": os.environ.get("BEZIER_SWEEP_SEED"),
                "BEZIER_AE_SWEEP_COUNT": os.environ.get("BEZIER_AE_SWEEP_COUNT"),
                "BEZIER_DDM_SWEEP_COUNT": os.environ.get("BEZIER_DDM_SWEEP_COUNT"),
                "BEZIER_SEED_SWEEP_COUNT": os.environ.get("BEZIER_SEED_SWEEP_COUNT"),
            },
            "git": try_git_info(),
        },
        repro_dir / "repro_metadata.json",
    )


class StandardScaler:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, x: np.ndarray):
        mean = np.asarray(x, dtype=np.float32).mean(axis=0)
        std = np.asarray(x, dtype=np.float32).std(axis=0)
        std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return cls(mean, std)

    def transform(self, x):
        if isinstance(x, torch.Tensor):
            mean = torch.tensor(self.mean, dtype=torch.float32, device=x.device)
            std = torch.tensor(self.std, dtype=torch.float32, device=x.device)
            return (x - mean) / std
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.std

    def inverse_transform(self, x):
        if isinstance(x, torch.Tensor):
            mean = torch.tensor(self.mean, dtype=torch.float32, device=x.device)
            std = torch.tensor(self.std, dtype=torch.float32, device=x.device)
            return x * std + mean
        return np.asarray(x, dtype=np.float32) * self.std + self.mean

    def to_list(self):
        return [self.mean.tolist(), self.std.tolist()]


class BezierDDMDataset(Dataset):
    def __init__(
        self,
        init_airfoils_np: np.ndarray,
        target_airfoils_np: np.ndarray,
        c_scaled_np: np.ndarray,
        alpha_scaled_np: np.ndarray,
        alpha_true_np: np.ndarray,
    ):
        self.init_airfoils_np = np.asarray(init_airfoils_np, dtype=np.float32)
        self.target_airfoils_np = np.asarray(target_airfoils_np, dtype=np.float32)
        self.c_scaled_np = np.asarray(c_scaled_np, dtype=np.float32)
        self.alpha_scaled_np = np.asarray(alpha_scaled_np, dtype=np.float32).reshape(-1, 1)
        self.alpha_true_np = np.asarray(alpha_true_np, dtype=np.float32).reshape(-1, 1)

    def __len__(self):
        return int(self.c_scaled_np.shape[0])

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.init_airfoils_np[idx].copy()),
            torch.from_numpy(self.target_airfoils_np[idx].copy()),
            torch.from_numpy(self.c_scaled_np[idx].copy()),
            torch.from_numpy(self.alpha_scaled_np[idx].copy()),
            torch.from_numpy(self.alpha_true_np[idx].copy()),
        )


@dataclass
class SweepResult:
    name: str
    stage: str
    score: float
    metrics: dict[str, Any]
    checkpoint_path: str
    config: dict[str, Any]


def _sample_ae_configs(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cp_choices = [16, 18, 20, 22, 24, 26]
    layer_choices = [[64, 32], [96, 48], [128, 64], [192, 96], [256, 128]]
    lr_choices = [1e-3, 8e-4, 5e-4, 3e-4]
    reg_choices = [1e-4, 3e-4, 5e-4, 1e-3]
    epoch_choices = [180, 220, 260]
    configs = []
    for i in range(count):
        cp_layers = copy.deepcopy(rng.choice(layer_choices))
        w_layers = copy.deepcopy(rng.choice(layer_choices))
        n_cp = rng.choice(cp_choices)
        lr = rng.choice(lr_choices)
        reg = rng.choice(reg_choices)
        epochs = rng.choice(epoch_choices)
        configs.append(
            {
                "name": f"ae_{i:03d}_cp{n_cp}_c{cp_layers[0]}_{cp_layers[1]}_w{w_layers[0]}_{w_layers[1]}_lr{str(lr).replace('.', 'p')}_reg{str(reg).replace('.', 'p')}",
                "n_control_points": n_cp,
                "cp_layers": cp_layers,
                "w_layers": w_layers,
                "lr": lr,
                "reg_fac": reg,
                "epochs": epochs,
            }
        )
    return configs


def _sample_ddm_configs(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    hidden_choices = [48, 64, 80, 96, 128]
    time_choices = [32, 64, 96]
    lr_choices = [1e-3, 8e-4, 5e-4, 3e-4]
    T_choices = [200, 300, 450, 600]
    end_x_choices = [5e-3, 1e-2, 2e-2, 3e-2]
    end_alpha_choices = [1e-3, 1.5e-3, 2e-3]
    alpha_weight_choices = [0.15, 0.20, 0.25, 0.30]
    epoch_choices = [180, 220, 260]
    configs = []
    for i in range(count):
        hidden_dim = rng.choice(hidden_choices)
        time_dim = rng.choice(time_choices)
        lr = rng.choice(lr_choices)
        T = rng.choice(T_choices)
        end_x = rng.choice(end_x_choices)
        end_alpha = rng.choice(end_alpha_choices)
        weight_alpha = rng.choice(alpha_weight_choices)
        epochs = rng.choice(epoch_choices)
        configs.append(
            {
                "name": f"ddm_{i:03d}_h{hidden_dim}_t{T}_x{str(end_x).replace('.', 'p')}_a{str(end_alpha).replace('.', 'p')}_wa{str(weight_alpha).replace('.', 'p')}",
                "hidden_dim": hidden_dim,
                "time_dim": time_dim,
                "lr": lr,
                "epochs": epochs,
                "T": T,
                "end_x": end_x,
                "end_alpha": end_alpha,
                "weight_alpha": weight_alpha,
            }
        )
    return configs


def _sample_seed_list(count: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    seeds = set()
    while len(seeds) < count:
        seeds.add(rng.randint(1, 1_000_000))
    return sorted(seeds)


def _wandb_init(project: str, name: str, config: dict[str, Any], group: str | None = None):
    if wandb is None:
        return None
    return wandb.init(
        project=project,
        entity=WANDB_ENTITY,
        config=config,
        name=name,
        group=group,
        mode=WANDB_MODE,
        reinit=True,
    )


def _wandb_log(run, data: dict[str, Any]):
    if run is not None:
        wandb.log(data)


def _wandb_finish(run):
    if run is not None:
        run.finish()


def ae_score(metrics: dict[str, float]) -> float:
    return float(metrics["shape_recon_mse"])


def ddm_score(metrics: dict[str, float]) -> float:
    return float(metrics["latent_mse"] + metrics["shape_mse"])


def prepare_bezier_data():
    prepared = pipeline.prepare_data_a()
    c_scaler = StandardScaler.fit(prepared["c_train_np"])
    alpha_scaler = StandardScaler.fit(prepared["alpha_train_np"])
    prepared["c_train_scaled_np"] = c_scaler.transform(prepared["c_train_np"]).astype(np.float32)
    prepared["c_val_scaled_np"] = c_scaler.transform(prepared["c_val_np"]).astype(np.float32)
    prepared["c_test_scaled_np"] = c_scaler.transform(prepared["c_test_np"]).astype(np.float32)
    prepared["alpha_train_scaled_np"] = alpha_scaler.transform(prepared["alpha_train_np"]).astype(np.float32)
    prepared["alpha_val_scaled_np"] = alpha_scaler.transform(prepared["alpha_val_np"]).astype(np.float32)
    prepared["alpha_test_scaled_np"] = alpha_scaler.transform(prepared["alpha_test_np"]).astype(np.float32)
    prepared["c_scaler"] = c_scaler
    prepared["alpha_scaler"] = alpha_scaler
    return prepared


def _make_ae_model(config: dict[str, Any], n_data_points: int) -> BezierAutoencoder:
    model_ae = BezierAutoencoder(
        n_control_points=int(config["n_control_points"]),
        n_data_points=int(n_data_points),
        cp_layers=list(config["cp_layers"]),
        w_layers=list(config["w_layers"]),
        batch_size=DEFAULT_BATCH_SIZE,
        auto_batch=True,
        unrestricted=False,
        learn_weights=True,
    )
    return model_ae


def train_ae_candidate(config: dict[str, Any], prepared: dict[str, Any], stage_dir: Path) -> SweepResult:
    set_seed(42)
    run = _wandb_init(AE_WANDB_PROJECT, config["name"], config, group=f"{WANDB_GROUP}-stage1-ae")
    device = DEVICE

    train_np = np.asarray(prepared["target_airfoils_train_np"], dtype=np.float32)
    val_np = np.asarray(prepared["target_airfoils_val_np"], dtype=np.float32)
    test_np = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)

    train_ds = TensorDataset(torch.from_numpy(train_np.copy()))
    train_loader = DataLoader(train_ds, batch_size=DEFAULT_BATCH_SIZE, shuffle=True, drop_last=False)

    ae = _make_ae_model(config, n_data_points=train_np.shape[-1]).to(device)
    optimizer = torch.optim.Adam(ae.parameters(), lr=float(config["lr"]), amsgrad=True)

    best_state = None
    best_metrics = None
    best_score = math.inf

    for epoch in range(1, int(config["epochs"]) + 1):
        ae.train()
        train_loss_sum = 0.0
        n_train = 0
        for (xb,) in train_loader:
            xb = xb.to(device).float()
            optimizer.zero_grad()
            yb, _, _, cp, w = ae(xb)
            loss = loss_reg_fn(yb, xb, cp, w, reg_fac=float(config["reg_fac"]))
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * xb.shape[0]
            n_train += int(xb.shape[0])

        with torch.no_grad():
            ae.eval()
            val_metrics = model.evaluate_bezier_autoencoder(ae, val_np, device=device, batch_size=DEFAULT_BATCH_SIZE)
        score = ae_score(val_metrics)
        log_data = {
            "epoch": epoch,
            "train_loss": train_loss_sum / max(1, n_train),
            "val_xy_recon_mse": val_metrics["xy_recon_mse"],
            "val_xy_recon_mae": val_metrics["xy_recon_mae"],
            "val_shape_recon_mse": val_metrics["shape_recon_mse"],
            "val_shape_recon_mae": val_metrics["shape_recon_mae"],
            "val_score": score,
        }
        _wandb_log(run, log_data)

        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(ae.cpu())
            ae.to(device)
            best_metrics = dict(val_metrics)
            best_metrics["val_score"] = score

    assert best_state is not None and best_metrics is not None
    with torch.no_grad():
        test_metrics = model.evaluate_bezier_autoencoder(best_state.to(device), test_np, device=device, batch_size=DEFAULT_BATCH_SIZE)
    best_metrics.update({f"test_{k}": v for k, v in test_metrics.items() if k != "n_test"})

    ckpt_path = stage_dir / f"{config['name']}.pt"
    torch.save(best_state.cpu(), ckpt_path)
    save_json({"config": config, "metrics": best_metrics}, stage_dir / f"{config['name']}.json")
    _wandb_log(run, {f"best_{k}": v for k, v in best_metrics.items() if isinstance(v, (int, float))})
    _wandb_finish(run)

    return SweepResult(
        name=config["name"],
        stage="ae",
        score=best_score,
        metrics=best_metrics,
        checkpoint_path=str(ckpt_path),
        config=config,
    )


def _encode_np(ae_model, x_np: np.ndarray, device: str) -> np.ndarray:
    ae_model = ae_model.to(device)
    ae_model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(x_np, dtype=np.float32).copy()).to(device)
        z = ae_model.encode(x, z_ae_mode=True, scale_input=True)
    return z.detach().cpu().numpy().astype(np.float32)


def _make_ddm_loader(prepared: dict[str, Any], split: str) -> DataLoader:
    ds = BezierDDMDataset(
        init_airfoils_np=prepared[f"init_airfoils_{split}_np"],
        target_airfoils_np=prepared[f"target_airfoils_{split}_np"],
        c_scaled_np=prepared[f"c_{split}_scaled_np"],
        alpha_scaled_np=prepared[f"alpha_{split}_scaled_np"],
        alpha_true_np=prepared[f"alpha_{split}_np"],
    )
    return DataLoader(ds, batch_size=DEFAULT_BATCH_SIZE, shuffle=(split == "train"), drop_last=False)


def train_ddm_candidate(
    config: dict[str, Any],
    prepared: dict[str, Any],
    ae_checkpoint_path: str,
    stage_dir: Path,
    seed: int = 42,
    wandb_project: str = DDM_WANDB_PROJECT,
    wandb_group: str = "",
) -> SweepResult:
    set_seed(seed)
    run_name = f"{config['name']}_seed{seed}"
    group_name = wandb_group if wandb_group else f"{WANDB_GROUP}-stage2-ddm"
    run = _wandb_init(wandb_project, run_name, {**config, "seed": seed, "ae_checkpoint_path": ae_checkpoint_path}, group=group_name)
    device = DEVICE

    bae_model = torch.load(ae_checkpoint_path, map_location=device, weights_only=False).to(device)
    bae_model.eval()
    try:
        bae_model.change_auto_batch(True)
    except Exception:
        pass

    train_loader = _make_ddm_loader(prepared, "train")
    val_loader = _make_ddm_loader(prepared, "val")
    test_loader = _make_ddm_loader(prepared, "test")

    latent_dim = int(_encode_np(bae_model, prepared["target_airfoils_train_np"][:1], device).shape[-1])
    unet = SimpleUNetAoAInit(
        N_dim=latent_dim,
        x_channels=3,
        c_dim=4,
        hidden_dim=int(config["hidden_dim"]),
        time_dim=int(config["time_dim"]),
    ).to(device)
    sampler = SimpleSampler_AoA(
        T=int(config["T"]),
        start_x=1e-5,
        end_x=float(config["end_x"]),
        start_alpha=1e-5,
        end_alpha=float(config["end_alpha"]),
        device=device,
    )
    optimizer = torch.optim.Adam(unet.parameters(), lr=float(config["lr"]))

    best_state = None
    best_score = math.inf
    best_metrics = None

    weights = (1.0, float(config["weight_alpha"]))

    for epoch in range(1, int(config["epochs"]) + 1):
        unet.train()
        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for x_init, x_target, c_scaled, alpha_scaled, _ in train_loader:
            x_init = x_init.to(device).float()
            x_target = x_target.to(device).float()
            c_scaled = c_scaled.to(device).float()
            alpha_scaled = alpha_scaled.to(device).float()

            with torch.no_grad():
                init_latent = bae_model.encode(x_init, z_ae_mode=True, scale_input=True)
                target_latent = bae_model.encode(x_target, z_ae_mode=True, scale_input=True)

            bs = x_init.shape[0]
            t = torch.randint(0, sampler.T, (bs,), device=device).long()
            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(target_latent, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_scaled, t)

            optimizer.zero_grad()
            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_scaled, init_latent, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                weight_x=weights[0],
                weight_alpha=weights[1],
                return_components=True,
            )
            total_loss.backward()
            optimizer.step()

            train_total += float(total_loss.item()) * bs
            train_x += float(loss_x.item()) * bs
            train_alpha += float(loss_alpha.item()) * bs
            n_train += bs

        unet.eval()
        with torch.no_grad():
            val_metrics = test_evaluation_latent_new(
                unet=unet,
                sampler=sampler,
                bae_model=bae_model,
                test_loader=val_loader,
                device=device,
                weights=weights,
            )
            gen_metrics, _ = evaluate_block_a_latent_new(
                unet=unet,
                sampler=sampler,
                bae_model=bae_model,
                test_loader=val_loader,
                device=device,
                alpha_scaler=prepared["alpha_scaler"],
            )
        score = ddm_score(gen_metrics)
        _wandb_log(
            run,
            {
                "epoch": epoch,
                "train_total_loss": train_total / max(1, n_train),
                "train_x_loss": train_x / max(1, n_train),
                "train_alpha_loss": train_alpha / max(1, n_train),
                "val_test_total_loss": val_metrics["test_total_loss"],
                "val_test_latent_noise_loss": val_metrics["test_latent_noise_loss"],
                "val_shape_mae": gen_metrics["shape_mae"],
                "val_shape_mse": gen_metrics["shape_mse"],
                "val_xy_mae": gen_metrics["xy_mae"],
                "val_latent_mse": gen_metrics["latent_mse"],
                "val_aoa_mae": gen_metrics["aoa_mae"],
                "val_aoa_bias": gen_metrics["aoa_bias"],
                "val_aoa_corr": gen_metrics["aoa_corr"],
                "val_score": score,
            },
        )
        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(unet.cpu())
            unet.to(device)
            best_metrics = dict(gen_metrics)
            best_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            best_metrics["val_score"] = score

    assert best_state is not None and best_metrics is not None

    test_unet = best_state.to(device)
    test_unet.eval()
    with torch.no_grad():
        test_noise_metrics = test_evaluation_latent_new(
            unet=test_unet,
            sampler=sampler,
            bae_model=bae_model,
            test_loader=test_loader,
            device=device,
            weights=weights,
        )
        test_gen_metrics, test_stats_df = evaluate_block_a_latent_new(
            unet=test_unet,
            sampler=sampler,
            bae_model=bae_model,
            test_loader=test_loader,
            device=device,
            alpha_scaler=prepared["alpha_scaler"],
        )

    final_metrics = dict(best_metrics)
    final_metrics.update({f"test_{k}": v for k, v in test_noise_metrics.items()})
    final_metrics.update({f"test_{k}": v for k, v in test_gen_metrics.items()})

    ckpt_path = stage_dir / f"{run_name}.pth"
    torch.save(
        {
            "unet": best_state.cpu(),
            "sampler": sampler,
            "params_mean_std": prepared["c_scaler"].to_list(),
            "aoas_mean_std": prepared["alpha_scaler"].to_list(),
            "config": config,
            "seed": seed,
            "ae_checkpoint_path": ae_checkpoint_path,
        },
        ckpt_path,
    )
    test_stats_df.to_csv(stage_dir / f"{run_name}_airfoil_stats.csv", index=False)
    save_json({"config": config, "metrics": final_metrics, "seed": seed, "ae_checkpoint_path": ae_checkpoint_path}, stage_dir / f"{run_name}.json")
    _wandb_log(run, {f"best_{k}": v for k, v in final_metrics.items() if isinstance(v, (int, float))})
    _wandb_finish(run)

    return SweepResult(
        name=run_name,
        stage="ddm",
        score=float(best_metrics["val_score"]),
        metrics=final_metrics,
        checkpoint_path=str(ckpt_path),
        config={**config, "seed": seed},
    )


def run_stage(stage_name: str, results: list[SweepResult], stage_dir: Path):
    ensure_dir(stage_dir)
    rows = []
    for result in results:
        row = {
            "name": result.name,
            "stage": result.stage,
            "score": result.score,
            "checkpoint_path": result.checkpoint_path,
        }
        for k, v in result.metrics.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                row[k] = v
        row["config_json"] = json.dumps(result.config, sort_keys=True)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("score", ascending=True)
    df.to_csv(stage_dir / f"{stage_name}_leaderboard.csv", index=False)
    best = df.iloc[0].to_dict()
    save_json(best, stage_dir / f"{stage_name}_best_summary.json")


def main():
    set_seed(GLOBAL_SWEEP_SEED)
    prepared = prepare_bezier_data()
    run_root = ensure_dir(OUTPUT_ROOT / "latest")
    capture_repro_bundle(run_root)
    stage1_dir = ensure_dir(run_root / "stage1_ae")
    stage2_dir = ensure_dir(run_root / "stage2_ddm")
    stage3_dir = ensure_dir(run_root / "stage3_seed_refine")

    ae_configs = _sample_ae_configs(AE_SWEEP_COUNT, GLOBAL_SWEEP_SEED + 11)
    ddm_configs = _sample_ddm_configs(DDM_SWEEP_COUNT, GLOBAL_SWEEP_SEED + 29)
    seed_list = _sample_seed_list(SEED_SWEEP_COUNT, GLOBAL_SWEEP_SEED + 53)
    save_json(
        {
            "global_seed": GLOBAL_SWEEP_SEED,
            "start_stage": START_STAGE,
            "ae_sweep_count": AE_SWEEP_COUNT,
            "ddm_sweep_count": DDM_SWEEP_COUNT,
            "seed_sweep_count": SEED_SWEEP_COUNT,
            "ae_configs": ae_configs,
            "ddm_configs": ddm_configs,
            "seed_list": seed_list,
        },
        run_root / "sweep_plan.json",
    )

    if START_STAGE <= 1:
        ae_results = [train_ae_candidate(cfg, prepared, stage1_dir) for cfg in ae_configs]
        run_stage("stage1_ae", ae_results, stage1_dir)
        best_ae = min(ae_results, key=lambda r: r.score)
    else:
        best_ae_summary_path = stage1_dir / "stage1_ae_best_summary.json"
        best_ae_summary = json.loads(best_ae_summary_path.read_text(encoding="utf-8"))
        best_ae = SweepResult(
            name=str(best_ae_summary["name"]),
            stage="ae",
            score=float(best_ae_summary["score"]),
            metrics={},
            checkpoint_path=str(best_ae_summary["checkpoint_path"]),
            config=json.loads(best_ae_summary["config_json"]) if "config_json" in best_ae_summary else {},
        )

    if START_STAGE <= 2:
        ddm_results = [train_ddm_candidate(cfg, prepared, best_ae.checkpoint_path, stage2_dir) for cfg in ddm_configs]
        run_stage("stage2_ddm", ddm_results, stage2_dir)
        best_ddm = min(ddm_results, key=lambda r: r.score)
    else:
        best_ddm_summary_path = stage2_dir / "stage2_ddm_best_summary.json"
        best_ddm_summary = json.loads(best_ddm_summary_path.read_text(encoding="utf-8"))
        best_ddm = SweepResult(
            name=str(best_ddm_summary["name"]),
            stage="ddm",
            score=float(best_ddm_summary["score"]),
            metrics={},
            checkpoint_path=str(best_ddm_summary["checkpoint_path"]),
            config=json.loads(best_ddm_summary["config_json"]) if "config_json" in best_ddm_summary else {},
        )

    payload = torch.load(best_ddm.checkpoint_path, map_location="cpu", weights_only=False)
    best_ddm_config = dict(payload["config"])
    if START_STAGE <= 3:
        seed_results = []
        for seed in seed_list:
            seed_results.append(
                train_ddm_candidate(
                    config=best_ddm_config,
                    prepared=prepared,
                    ae_checkpoint_path=best_ae.checkpoint_path,
                    stage_dir=stage3_dir,
                    seed=int(seed),
                    wandb_project=SEED_WANDB_PROJECT,
                    wandb_group=f"{WANDB_GROUP}-stage3-seed",
                )
            )
        run_stage("stage3_seed_refine", seed_results, stage3_dir)
        best_seed = min(seed_results, key=lambda r: r.score)
    else:
        best_seed_summary_path = stage3_dir / "stage3_seed_refine_best_summary.json"
        best_seed_summary = json.loads(best_seed_summary_path.read_text(encoding="utf-8"))
        best_seed = SweepResult(
            name=str(best_seed_summary["name"]),
            stage="seed",
            score=float(best_seed_summary["score"]),
            metrics={},
            checkpoint_path=str(best_seed_summary["checkpoint_path"]),
            config=json.loads(best_seed_summary["config_json"]) if "config_json" in best_seed_summary else {},
        )

    summary = {
        "best_ae": {
            "name": best_ae.name,
            "score": best_ae.score,
            "checkpoint_path": best_ae.checkpoint_path,
            "config": best_ae.config,
            "metrics": best_ae.metrics,
        },
        "best_ddm": {
            "name": best_ddm.name,
            "score": best_ddm.score,
            "checkpoint_path": best_ddm.checkpoint_path,
            "config": best_ddm.config,
            "metrics": best_ddm.metrics,
        },
        "best_seed_refine": {
            "name": best_seed.name,
            "score": best_seed.score,
            "checkpoint_path": best_seed.checkpoint_path,
            "config": best_seed.config,
            "metrics": best_seed.metrics,
        },
    }
    save_json(summary, run_root / "overnight_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
