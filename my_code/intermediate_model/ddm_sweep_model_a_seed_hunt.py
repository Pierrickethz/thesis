from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch

import ddm_sweep_model_a_alpha_focus as base_sweep
import pipeline as base
from components import SDF, sampler2D_a, unet2D_a
from models import model_a


repo_root = Path(__file__).resolve().parent.parent.parent

SWEEP_NAME = "ddm_model_a_seed_hunt"
SOURCE_SWEEP_NAME = "ddm_model_a_refine_best_night"
SOURCE_RUN_TAG = "no_alpha_anywhere_mse_aw0p5_ap1e-05_T150_endx0p0075_lr0p0005_ep200_r0"

CHAMPION_CONFIG = {
    "conditioning_mode": "no_alpha_anywhere",
    "alpha_loss_type": "mse",
    "alpha_loss_weight": 0.5,
    "alpha_penalty_weight": 1e-5,
    "T": 150,
    "end_x": 0.0075,
    "lr": 5.0e-4,
    "epochs": 200,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run many exact Champion-config DDM seeds for Model A.")
    parser.add_argument("--count", type=int, default=100, help="Number of DDM seeds to train.")
    parser.add_argument("--seed", type=int, default=42, help="Master seed used to generate per-run seeds.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/model_a/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="model_a_ddm_seed_hunt", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_a_ddm_seed_hunt", help="W&B group name.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu", help="Execution device.")
    return parser.parse_args()


def build_run_tag(config: dict) -> str:
    return f"{SOURCE_RUN_TAG}_seed{config['train_seed']}"


def build_configs(count: int, master_seed: int) -> list[dict]:
    rng = random.Random(master_seed)
    seeds = [master_seed]
    while len(seeds) < count:
        seed = rng.randrange(1, 2_000_000_000)
        if seed not in seeds:
            seeds.append(seed)

    configs = []
    for repeat_index, train_seed in enumerate(seeds[:count]):
        config = {
            **CHAMPION_CONFIG,
            "repeat_index": int(repeat_index),
            "master_seed": int(master_seed),
            "train_seed": int(train_seed),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def resolve_source_shared_ae() -> Path | None:
    for root in [Path("/cluster/home/pdeboer/thesis"), repo_root]:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / "shared_ae"
            / f"sdf_ae_{model_a.SDF_AE_CHECKPOINT_TAG}.pt"
        )
        if candidate.exists():
            return candidate
    return None


def load_source_shared_ae(sweep_root: Path, device: str):
    source_checkpoint = resolve_source_shared_ae()
    if source_checkpoint is None:
        raise FileNotFoundError(
            f"Could not find source shared AE {model_a.SDF_AE_CHECKPOINT_TAG!r} in {SOURCE_SWEEP_NAME}."
        )

    sdf_model = SDF.SpatialSDFAutoencoder(
        H=model_a.H,
        W=model_a.W,
        latent_channels=model_a.SDF_AE_LATENT_CHANNELS,
        latent_h=model_a.SDF_AE_LATENT_H,
        latent_w=model_a.SDF_AE_LATENT_W,
        channels=model_a.SDF_AE_CHANNELS,
    ).to(device)
    state_dict = torch.load(source_checkpoint, map_location=device)
    sdf_model.load_state_dict(state_dict)

    ae_root = base_sweep.ensure_dir(sweep_root / "shared_ae")
    copied_checkpoint = ae_root / f"sdf_ae_{model_a.SDF_AE_CHECKPOINT_TAG}.pt"
    if not copied_checkpoint.exists():
        shutil.copy2(source_checkpoint, copied_checkpoint)
    return sdf_model, copied_checkpoint, source_checkpoint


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


def main() -> None:
    args = parse_args()
    device = base_sweep.choose_device(args.device)
    base_sweep.configure_reproducibility(device, args.seed)

    print("[ddm_sweep_model_a_seed_hunt] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[ddm_sweep_model_a_seed_hunt] finished prepare_data_a()", flush=True)

    sweep_root = base_sweep.ensure_dir(repo_root / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name)
    source_snapshot = snapshot_sources(sweep_root)

    print("[ddm_sweep_model_a_seed_hunt] loading fixed Champion shared AE", flush=True)
    sdf_model, ae_checkpoint_path, source_ae_checkpoint = load_source_shared_ae(sweep_root, device)
    print(f"[ddm_sweep_model_a_seed_hunt] shared AE source: {source_ae_checkpoint}", flush=True)
    print(f"[ddm_sweep_model_a_seed_hunt] shared AE copy: {ae_checkpoint_path}", flush=True)

    configs = build_configs(args.count, args.seed)
    base_sweep.save_json(
        {
            "selected_count": len(configs),
            "master_seed": args.seed,
            "device": device,
            "source_sweep_name": SOURCE_SWEEP_NAME,
            "source_run_tag": SOURCE_RUN_TAG,
            "source_ae_checkpoint": str(source_ae_checkpoint),
            "champion_config": CHAMPION_CONFIG,
            "source_snapshot": source_snapshot,
            "reproducibility": base_sweep.build_repro_metadata(device),
        },
        sweep_root / "sweep_config.json",
    )

    results = []
    for idx, config in enumerate(configs, start=1):
        print(f"\n[{idx}/{len(configs)}] {config['run_tag']}", flush=True)
        base_sweep.configure_reproducibility(device, config["train_seed"])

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

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=config["T"],
            start_x=model_a.A_NEW_START_X,
            end_x=config["end_x"],
            start_alpha=model_a.A_NEW_START_ALPHA,
            end_alpha=model_a.A_NEW_END_ALPHA,
            device=device,
        )

        print(
            "[ddm_sweep_model_a_seed_hunt] training exact Champion config "
            f"seed={config['train_seed']} lr={config['lr']} epochs={config['epochs']} "
            f"T={config['T']} end_x={config['end_x']}",
            flush=True,
        )
        history, optimizer = base_sweep.train_ddm_config(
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
            "source_ae_checkpoint": str(source_ae_checkpoint),
            "warmstart_checkpoint": None,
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
            "source_ae_checkpoint": str(source_ae_checkpoint),
            "ddm_checkpoint_path": str(checkpoint_path),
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
        ranked_sdf = sorted(ok_rows, key=lambda r: (r["sdf_mse"], r["latent_mse"]))
        ranked_latent = sorted(ok_rows, key=lambda r: (r["latent_mse"], r["sdf_mse"]))
        base_sweep.save_json(best_by_sdf, sweep_root / "best_by_sdf_mse.json")
        base_sweep.save_json(best_by_latent, sweep_root / "best_by_latent_mse.json")
        base_sweep.save_json(ranked_sdf[:10], sweep_root / "top10_by_sdf_then_latent.json")
        base_sweep.save_json(ranked_latent[:10], sweep_root / "top10_by_latent_then_sdf.json")
        print("\nBest by sdf_mse:", json.dumps(best_by_sdf, indent=2), flush=True)
        print("\nBest by latent_mse:", json.dumps(best_by_latent, indent=2), flush=True)


if __name__ == "__main__":
    main()
