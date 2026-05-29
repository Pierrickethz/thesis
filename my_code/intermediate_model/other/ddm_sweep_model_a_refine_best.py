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

SWEEP_NAME = "ddm_model_a_refine_best"
BEST_CONFIG = {
    "conditioning_mode": "no_alpha_anywhere",
    "alpha_loss_type": "mse",
    "alpha_loss_weight": 0.5,
    "alpha_penalty_weight": 1e-5,
    "T": 150,
    "end_x": 0.0075,
    "lr": 4.5e-4,
    "epochs": 180,
    "repeat_index": 1,
}
SOURCE_SWEEP_NAME = "ddm_model_a_alpha_focus_200"

DEFAULT_CONDITIONING_MODES = ["no_alpha_anywhere"]
OPEN_CONDITIONING_MODES = ["no_alpha_anywhere", "no_alpha_input"]
DEFAULT_ALPHA_LOSS_TYPES = ["mse"]
OPEN_ALPHA_LOSS_TYPES = ["mse", "huber"]
ALPHA_LOSS_WEIGHT_OPTIONS = [0.4, 0.5, 0.6]
ALPHA_PENALTY_WEIGHT_OPTIONS = [0.0, 1e-6, 1e-5, 5e-5, 1e-4]
T_OPTIONS = [140, 150, 160]
END_X_OPTIONS = [0.0070, 0.00725, 0.0075, 0.00775, 0.0080]
LR_OPTIONS = [4.0e-4, 4.5e-4, 5.0e-4]
EPOCH_OPTIONS = [160, 180, 200]
REPEAT_OPTIONS = [0, 1, 2]


def parse_args():
    parser = argparse.ArgumentParser(description="Refinement sweep around the current best Model-A DDM configuration.")
    parser.add_argument("--count", type=int, default=24, help="Number of configs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for random subset selection.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output subfolder name under outputs/model_a/ddm_sweeps.")
    parser.add_argument("--wandb-project", default="model_a_ddm_refine_best", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_a_ddm_refine_best", help="W&B group name.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")
    parser.add_argument("--warmstart-from-best", action="store_true", help="Initialize each refinement run from the current best checkpoint.")
    parser.add_argument("--open-conditioning", action="store_true", help="Also test no_alpha_input in addition to no_alpha_anywhere.")
    parser.add_argument("--open-alpha-loss", action="store_true", help="Also test huber in addition to mse.")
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


def build_centered_configs(conditioning_modes: list[str], alpha_loss_types: list[str]) -> list[dict]:
    configs = []
    for conditioning_mode, alpha_loss_type, alpha_loss_weight, alpha_penalty_weight, T, end_x, lr, epochs, repeat_index in itertools.product(
        conditioning_modes,
        alpha_loss_types,
        ALPHA_LOSS_WEIGHT_OPTIONS,
        ALPHA_PENALTY_WEIGHT_OPTIONS,
        T_OPTIONS,
        END_X_OPTIONS,
        LR_OPTIONS,
        EPOCH_OPTIONS,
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
            "repeat_index": int(repeat_index),
        }
        config["run_tag"] = base_sweep.build_run_tag(config)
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
        abs(config["repeat_index"] - center["repeat_index"]),
    )


def select_configs(count: int, seed: int) -> list[dict]:
    raise RuntimeError("select_configs requires explicit conditioning_modes and alpha_loss_types.")


def select_configs_for_space(count: int, seed: int, conditioning_modes: list[str], alpha_loss_types: list[str]) -> list[dict]:
    all_configs = build_centered_configs(conditioning_modes, alpha_loss_types)
    all_configs.sort(key=lambda cfg: (score_config(cfg), cfg["run_tag"]))
    if count >= len(all_configs):
        return all_configs
    rng = torch.Generator()
    rng.manual_seed(seed)
    head_count = min(max(6, count // 2), len(all_configs), count)
    selected = list(all_configs[:head_count])
    remaining = all_configs[head_count:]
    if len(selected) < count and remaining:
        perm = torch.randperm(len(remaining), generator=rng).tolist()
        for idx in perm:
            selected.append(remaining[idx])
            if len(selected) >= count:
                break
    return selected


def maybe_warmstart_unet(wrapper_unet, device: str) -> Path | None:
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
    conditioning_modes = OPEN_CONDITIONING_MODES if args.open_conditioning else DEFAULT_CONDITIONING_MODES
    alpha_loss_types = OPEN_ALPHA_LOSS_TYPES if args.open_alpha_loss else DEFAULT_ALPHA_LOSS_TYPES

    print("[ddm_sweep_model_a_refine_best] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[ddm_sweep_model_a_refine_best] finished prepare_data_a()", flush=True)

    sweep_root = base_sweep.ensure_dir(repo_root / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name)
    print("[ddm_sweep_model_a_refine_best] preparing shared AE", flush=True)
    sdf_model, ae_checkpoint_path, _ = base_sweep.train_shared_ae(prepared_a, sweep_root, device)
    print(f"[ddm_sweep_model_a_refine_best] shared AE ready: {ae_checkpoint_path}", flush=True)

    configs = select_configs_for_space(args.count, args.seed, conditioning_modes, alpha_loss_types)
    base_sweep.save_json(
        {
            "selected_count": len(configs),
            "seed": args.seed,
            "device": device,
            "warmstart_from_best": bool(args.warmstart_from_best),
            "conditioning_modes": conditioning_modes,
            "alpha_loss_types": alpha_loss_types,
            "best_config_center": BEST_CONFIG,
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

        warmstart_checkpoint = None
        if args.warmstart_from_best:
            warmstart_checkpoint = maybe_warmstart_unet(wrapper_unet, device)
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
