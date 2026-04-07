from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

import ddm_sweep_model_a_alpha_focus as base_sweep
import pipeline as base
from components import sampler2D_a, unet2D_a
from models import model_a


repo_root = Path(__file__).resolve().parent.parent.parent

SWEEP_NAME = "ddm_model_a_x0_latent_loss"
SOURCE_SWEEP_NAME = "ddm_model_a_refine_best_night"
SOURCE_RUN_TAG = "no_alpha_anywhere_mse_aw0p5_ap1e-05_T150_endx0p0075_lr0p0005_ep200_r0"
BASE_CONFIG = {
    "conditioning_mode": "no_alpha_anywhere",
    "alpha_loss_type": "mse",
    "alpha_loss_weight": 0.5,
    "alpha_penalty_weight": 1e-5,
    "T": 150,
    "end_x": 0.0075,
}
X0_LATENT_LOSS_WEIGHT_OPTIONS = [0.0, 0.01, 0.05, 0.1, 0.2]
LR_OPTIONS = [5e-5, 1e-4, 2e-4]
FINETUNE_EPOCH_OPTIONS = [20, 40]


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune the current best Model-A DDM with an auxiliary x0 latent loss.")
    parser.add_argument("--count", type=int, default=30, help="Number of configs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducibility and selection seed.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/model_a/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="model_a_ddm_x0_latent_loss", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_a_ddm_x0_latent_loss", help="W&B group name.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu", help="Execution device.")
    return parser.parse_args()


def resolve_source_ddm_checkpoint() -> Path | None:
    for root in [Path("/cluster/home/pdeboer/thesis"), repo_root]:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / SOURCE_RUN_TAG
            / "checkpoints"
            / f"model_a_unet_{SOURCE_RUN_TAG}.pt"
        )
        if candidate.exists():
            return candidate
    return None


def build_run_tag(config: dict) -> str:
    lr_tag = str(config["lr"]).replace(".", "p")
    x0_tag = str(config["x0_latent_loss_weight"]).replace(".", "p")
    return f"{SOURCE_RUN_TAG}_x0w{x0_tag}_ftlr{lr_tag}_ftep{config['epochs']}_r{config['repeat_index']}"


def build_configs() -> list[dict]:
    configs = []
    for x0_weight, lr, epochs, repeat_index in itertools.product(
        X0_LATENT_LOSS_WEIGHT_OPTIONS,
        LR_OPTIONS,
        FINETUNE_EPOCH_OPTIONS,
        [0],
    ):
        config = {
            **BASE_CONFIG,
            "lr": float(lr),
            "epochs": int(epochs),
            "repeat_index": int(repeat_index),
            "x0_latent_loss_weight": float(x0_weight),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def score_config(config: dict) -> tuple[float, float, int, str]:
    return (
        abs(config["x0_latent_loss_weight"] - 0.05),
        abs(config["lr"] - 1e-4),
        config["epochs"],
        config["run_tag"],
    )


def select_configs(count: int) -> list[dict]:
    configs = sorted(build_configs(), key=score_config)
    return configs[:count] if count < len(configs) else configs


def snapshot_sources(sweep_root: Path) -> dict:
    snapshot_root = base_sweep.ensure_dir(sweep_root / "source_snapshot")
    sources = [
        Path(__file__),
        Path(__file__).with_name("ddm_sweep_model_a_alpha_focus.py"),
        Path(__file__).with_name("components") / "unet2D_a.py",
        Path(__file__).with_name("components") / "sampler2D_a.py",
        Path(__file__).with_name("models") / "model_a.py",
    ]
    copied = {}
    for source in sources:
        if not source.exists():
            continue
        dest = snapshot_root / source.name
        shutil.copy2(source, dest)
        copied[source.name] = str(dest)
    return copied


def predict_x0_from_noise(sampler, x_t: torch.Tensor, noise_pred: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    alpha_bar_t = sampler.schedule_x.get(sampler.schedule_x.alpha_bars, t, x_t.shape)
    return (x_t - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)


def train_ddm_config_x0_loss(wrapper_unet, sampler, sdf_model, train_loader, val_loader, device: str, config: dict, checkpoint_dir: Path):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "train_x0_latent": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
        "val_x0_latent": [],
    }
    opt = torch.optim.Adam(wrapper_unet.parameters(), lr=config["lr"])
    latest_resume_path = checkpoint_dir / "resume_checkpoint_latest.pt"
    best_resume_path = checkpoint_dir / "resume_checkpoint_best_val.pt"
    best_val_total = float("inf")

    for epoch in range(1, config["epochs"] + 1):
        print(epoch if epoch == 1 else f",{epoch}", end="")
        wrapper_unet.train()
        train_total = train_x = train_alpha = train_x0 = 0.0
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
            loss_alpha = base_sweep.compute_alpha_loss(alpha_noise_pred, alpha_noise, config["alpha_loss_type"])
            alpha_penalty = torch.mean(alpha_noise_pred ** 2)
            x0_pred = predict_x0_from_noise(sampler, x_noisy, x_noise_pred, t)
            loss_x0_latent = F.mse_loss(x0_pred, x_0)
            total_loss = (
                loss_x
                + config["alpha_loss_weight"] * loss_alpha
                + config["alpha_penalty_weight"] * alpha_penalty
                + config["x0_latent_loss_weight"] * loss_x0_latent
            )

            opt.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(wrapper_unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            train_x0 += loss_x0_latent.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)
        history["train_x0_latent"].append(train_x0 / n_train)

        wrapper_unet.eval()
        val_total = val_x = val_alpha = val_x0 = 0.0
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
                loss_alpha = base_sweep.compute_alpha_loss(alpha_noise_pred, alpha_noise, config["alpha_loss_type"])
                alpha_penalty = torch.mean(alpha_noise_pred ** 2)
                x0_pred = predict_x0_from_noise(sampler, x_noisy, x_noise_pred, t)
                loss_x0_latent = F.mse_loss(x0_pred, x_0)
                total_loss = (
                    loss_x
                    + config["alpha_loss_weight"] * loss_alpha
                    + config["alpha_penalty_weight"] * alpha_penalty
                    + config["x0_latent_loss_weight"] * loss_x0_latent
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                val_x0 += loss_x0_latent.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)
        history["val_x0_latent"].append(val_x0 / n_val)

        resume_payload = {
            "epoch": epoch,
            "model_state_dict": wrapper_unet.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "config": dict(config),
            "history": history,
            "rng_state": base_sweep.collect_rng_state(device),
        }
        base_sweep.save_torch_payload(resume_payload, latest_resume_path)
        if history["val_total"][-1] < best_val_total:
            best_val_total = history["val_total"][-1]
            base_sweep.save_torch_payload(resume_payload, best_resume_path)

    print()
    return history, opt


def main() -> None:
    args = parse_args()
    device = base_sweep.choose_device(args.device)
    base_sweep.configure_reproducibility(device, args.seed)

    checkpoint_source = resolve_source_ddm_checkpoint()
    if checkpoint_source is None:
        raise FileNotFoundError(f"Could not find source checkpoint for {SOURCE_RUN_TAG} in {SOURCE_SWEEP_NAME}.")

    print("[ddm_sweep_model_a_x0_latent_loss] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[ddm_sweep_model_a_x0_latent_loss] finished prepare_data_a()", flush=True)

    sweep_root = base_sweep.ensure_dir(repo_root / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name)
    source_snapshot = snapshot_sources(sweep_root)

    print("[ddm_sweep_model_a_x0_latent_loss] preparing shared AE", flush=True)
    sdf_model, ae_checkpoint_path, _ = base_sweep.train_shared_ae(prepared_a, sweep_root, device)
    print(f"[ddm_sweep_model_a_x0_latent_loss] shared AE ready: {ae_checkpoint_path}", flush=True)

    configs = select_configs(args.count)
    base_sweep.save_json(
        {
            "selected_count": len(configs),
            "seed": args.seed,
            "device": device,
            "source_sweep_name": SOURCE_SWEEP_NAME,
            "source_run_tag": SOURCE_RUN_TAG,
            "source_checkpoint": str(checkpoint_source),
            "base_config": BASE_CONFIG,
            "x0_latent_loss_weight_options": X0_LATENT_LOSS_WEIGHT_OPTIONS,
            "lr_options": LR_OPTIONS,
            "finetune_epoch_options": FINETUNE_EPOCH_OPTIONS,
            "source_snapshot": source_snapshot,
            "reproducibility": base_sweep.build_repro_metadata(device),
        },
        sweep_root / "sweep_config.json",
    )

    results = []
    for idx, config in enumerate(configs, start=1):
        print(f"\n[{idx}/{len(configs)}] {config['run_tag']}", flush=True)
        run_root = base_sweep.ensure_dir(sweep_root / config["run_tag"])
        run_output_dir = base_sweep.ensure_dir(run_root / "frac100")
        metrics_dir = base_sweep.ensure_dir(run_output_dir / "metrics")
        checkpoint_dir = base_sweep.ensure_dir(run_root / "checkpoints")

        train_loader, val_loader, test_loader, n_train_fraction = base_sweep.prepare_datasets(prepared_a, 100)
        base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=model_a.SDF_AE_LATENT_CHANNELS,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        wrapper_unet = base_sweep.ConditioningModeWrapper(base_unet, conditioning_mode=config["conditioning_mode"]).to(device)
        wrapper_unet.load_state_dict(torch.load(checkpoint_source, map_location=device))
        print(f"Warmstarting from: {checkpoint_source}", flush=True)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=config["T"],
            start_x=model_a.A_NEW_START_X,
            end_x=config["end_x"],
            start_alpha=model_a.A_NEW_START_ALPHA,
            end_alpha=model_a.A_NEW_END_ALPHA,
            device=device,
        )

        history, optimizer = train_ddm_config_x0_loss(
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
        base_sweep.save_json(history, history_path)

        run_config = {
            **config,
            "fraction": 100,
            "device": device,
            "warmstart_checkpoint": str(checkpoint_source),
        }
        base_sweep.save_torch_payload(
            {
                "epoch": config["epochs"],
                "model_state_dict": wrapper_unet.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": run_config,
                "history": history,
                "rng_state": base_sweep.collect_rng_state(device),
            },
            checkpoint_dir / f"resume_checkpoint_final_{config['run_tag']}.pt",
        )
        base_sweep.save_json(history, metrics_dir / "training_history_a_new.json")
        base_sweep.pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)

        noise_metrics, generation_metrics = base_sweep.collect_metrics(wrapper_unet, sampler, sdf_model, test_loader, prepared_a, device)
        base_sweep.save_json(noise_metrics, metrics_dir / "test_noise_metrics_a_new.json")
        base_sweep.save_json(generation_metrics, metrics_dir / "generation_metrics_a_new.json")
        base_sweep.save_json(base_sweep.build_repro_metadata(device), run_root / "reproducibility.json")
        base_sweep.save_torch_payload(base_sweep.collect_rng_state(device), run_root / "rng_state_final.pt")
        base_sweep.save_json(run_config, run_root / "ddm_run_config.json")

        row = {
            "status": "ok",
            "fraction": 100,
            "n_train_fraction": n_train_fraction,
            "device": device,
            "ae_checkpoint_path": str(ae_checkpoint_path),
            "ddm_checkpoint_path": str(checkpoint_path),
            "warmstart_checkpoint": str(checkpoint_source),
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

        wandb_run = base_sweep.wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=config["run_tag"],
            config=row,
            reinit=True,
        )
        base_sweep.wandb.log(row)
        for key, value in row.items():
            wandb_run.summary[key] = value
        wandb_run.finish()

        results.append(row)
        base_sweep.write_csv(results, sweep_root / "sweep_results.csv")
        base_sweep.save_json(results, sweep_root / "sweep_results.json")

    ok_rows = [r for r in results if r["status"] == "ok" and r.get("sdf_mse") is not None and r.get("latent_mse") is not None]
    if ok_rows:
        best_by_sdf = min(ok_rows, key=lambda r: r["sdf_mse"])
        best_by_latent = min(ok_rows, key=lambda r: r["latent_mse"])
        ranked = sorted(ok_rows, key=lambda r: (r["sdf_mse"], r["latent_mse"]))
        base_sweep.save_json(best_by_sdf, sweep_root / "best_by_sdf_mse.json")
        base_sweep.save_json(best_by_latent, sweep_root / "best_by_latent_mse.json")
        base_sweep.save_json(ranked[:10], sweep_root / "top10_by_sdf_then_latent.json")
        print("\nBest by sdf_mse:", json.dumps(best_by_sdf, indent=2), flush=True)
        print("\nBest by latent_mse:", json.dumps(best_by_latent, indent=2), flush=True)


if __name__ == "__main__":
    main()
