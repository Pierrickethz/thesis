from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

import ddm_sweep_model_a_alpha_focus as base_sweep
import pipeline as base
from components import sampler2D_a, unet2D_a
from models import model_a


repo_root = Path(__file__).resolve().parent.parent.parent

SWEEP_NAME = "ddm_model_a_refine_unet"
BEST_CONFIG = {
    "conditioning_mode": "no_alpha_anywhere",
    "alpha_loss_type": "mse",
    "alpha_loss_weight": 0.5,
    "alpha_penalty_weight": 1e-5,
    "T": 150,
    "end_x": 0.0075,
    "lr": 5e-4,
    "epochs": 200,
    "repeat_index": 0,
}
SOURCE_SWEEP_NAME = "ddm_model_a_refine_best_night"

# Center around the current model_a setup, but extend toward the
# supervisor baseline regime (larger hid_dim, smaller cond_dim).
HID_DIM_OPTIONS = [48, 64, 80, 96, 128]
TIME_DIM_OPTIONS = [48, 64, 80]
COND_DIM_OPTIONS = [16, 24, 32, 40]
REPEAT_OPTIONS = [0, 1]


def parse_args():
    parser = argparse.ArgumentParser(description="UNet refinement sweep around the current best Model-A DDM configuration.")
    parser.add_argument("--count", type=int, default=24, help="Number of configs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for subset selection.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/model_a/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="model_a_ddm_refine_unet", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_a_ddm_refine_unet", help="W&B group name.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu", help="Execution device.")
    parser.add_argument("--warmstart-from-best", action="store_true", help="Initialize matching-width models from the current best checkpoint when possible.")
    return parser.parse_args()


def resolve_source_ddm_checkpoint(run_tag: str) -> Path | None:
    candidate_roots = [Path("/cluster/home/pdeboer/thesis"), repo_root]
    for root in candidate_roots:
        candidate = (
            root
            / "outputs"
            / "model_a"
            / "ddm_sweeps"
            / SOURCE_SWEEP_NAME
            / run_tag
            / "checkpoints"
            / f"model_a_unet_{run_tag}.pt"
        )
        if candidate.exists():
            return candidate
    return None


def build_configs() -> list[dict]:
    configs = []
    for hid_dim, time_dim, cond_dim, repeat_index in itertools.product(
        HID_DIM_OPTIONS,
        TIME_DIM_OPTIONS,
        COND_DIM_OPTIONS,
        REPEAT_OPTIONS,
    ):
        config = dict(BEST_CONFIG)
        config["hid_dim"] = int(hid_dim)
        config["time_dim"] = int(time_dim)
        config["cond_dim"] = int(cond_dim)
        config["repeat_index"] = int(repeat_index)
        config["run_tag"] = (
            f"{base_sweep.build_run_tag(config)}"
            f"_hid{hid_dim}_td{time_dim}_cd{cond_dim}"
        )
        configs.append(config)
    return configs


def score_config(config: dict) -> tuple[float, ...]:
    return (
        abs(config["hid_dim"] - 64),
        abs(config["time_dim"] - 64),
        abs(config["cond_dim"] - 32),
        abs(config["repeat_index"] - 0),
        config["run_tag"],
    )


def select_configs(count: int, seed: int) -> list[dict]:
    all_configs = build_configs()
    all_configs.sort(key=score_config)
    if count >= len(all_configs):
        return all_configs
    rng = torch.Generator()
    rng.manual_seed(seed)
    head_count = min(max(8, count // 2), len(all_configs), count)
    selected = list(all_configs[:head_count])
    remaining = all_configs[head_count:]
    if len(selected) < count and remaining:
        perm = torch.randperm(len(remaining), generator=rng).tolist()
        for idx in perm:
            selected.append(remaining[idx])
            if len(selected) >= count:
                break
    return selected


def maybe_warmstart_unet(wrapper_unet, device: str, config: dict) -> Path | None:
    if config["hid_dim"] != 64 or config["time_dim"] != 64 or config["cond_dim"] != 32:
        return None
    best_run_tag = base_sweep.build_run_tag(BEST_CONFIG)
    checkpoint_path = resolve_source_ddm_checkpoint(best_run_tag)
    if checkpoint_path is None:
        return None
    state_dict = torch.load(checkpoint_path, map_location=device)
    wrapper_unet.load_state_dict(state_dict)
    return checkpoint_path


def main() -> None:
    args = parse_args()
    device = base_sweep.choose_device(args.device)
    base_sweep.configure_reproducibility(device, args.seed)

    print("[ddm_sweep_model_a_refine_unet] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[ddm_sweep_model_a_refine_unet] finished prepare_data_a()", flush=True)

    sweep_root = base_sweep.ensure_dir(repo_root / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name)
    print("[ddm_sweep_model_a_refine_unet] preparing shared AE", flush=True)
    sdf_model, ae_checkpoint_path, _ = base_sweep.train_shared_ae(prepared_a, sweep_root, device)
    print(f"[ddm_sweep_model_a_refine_unet] shared AE ready: {ae_checkpoint_path}", flush=True)

    configs = select_configs(args.count, args.seed)
    base_sweep.save_json(
        {
            "selected_count": len(configs),
            "seed": args.seed,
            "device": device,
            "warmstart_from_best": bool(args.warmstart_from_best),
            "best_config_center": BEST_CONFIG,
            "hid_dim_options": HID_DIM_OPTIONS,
            "time_dim_options": TIME_DIM_OPTIONS,
            "cond_dim_options": COND_DIM_OPTIONS,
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
            hid_dim=config["hid_dim"],
            time_dim=config["time_dim"],
            cond_dim=config["cond_dim"],
        ).to(device)
        wrapper_unet = base_sweep.ConditioningModeWrapper(base_unet, conditioning_mode=config["conditioning_mode"]).to(device)

        warmstart_checkpoint = None
        if args.warmstart_from_best:
            warmstart_checkpoint = maybe_warmstart_unet(wrapper_unet, device, config)
            if warmstart_checkpoint is not None:
                print(f"Warmstarting from: {warmstart_checkpoint}", flush=True)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=config["T"],
            start_x=model_a.A_NEW_START_X,
            end_x=config["end_x"],
            start_alpha=model_a.A_NEW_START_ALPHA,
            end_alpha=model_a.A_NEW_END_ALPHA,
            device=device,
        )

        train_config = {k: v for k, v in config.items() if k not in {"hid_dim", "time_dim", "cond_dim"}}
        history, optimizer = base_sweep.train_ddm_config(
            wrapper_unet,
            sampler,
            sdf_model,
            train_loader,
            val_loader,
            device,
            train_config,
            checkpoint_dir,
        )
        checkpoint_path = checkpoint_dir / f"model_a_unet_{config['run_tag']}.pt"
        history_path = checkpoint_dir / f"model_a_unet_history_{config['run_tag']}.json"
        torch.save(wrapper_unet.state_dict(), checkpoint_path)
        base_sweep.save_json(history, history_path)
        base_sweep.save_torch_payload(
            {
                "epoch": config["epochs"],
                "model_state_dict": wrapper_unet.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": {**config, "fraction": 100, "device": device, "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint)},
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
        base_sweep.save_json({**config, "fraction": 100, "device": device, "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint)}, run_root / "ddm_run_config.json")

        row = {
            "status": "ok",
            "fraction": 100,
            "n_train_fraction": n_train_fraction,
            "device": device,
            "ae_checkpoint_path": str(ae_checkpoint_path),
            "ddm_checkpoint_path": str(checkpoint_path),
            "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint),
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
