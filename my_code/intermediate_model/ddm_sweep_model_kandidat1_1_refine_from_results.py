from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import wandb
from sklearn.ensemble import RandomForestRegressor

import ddm_sweep_model_kandidat1_1_heavy as base_sweep
from model_kandidat1_1.components import sampler2D_a, unet2D_a


repo_root = Path(__file__).resolve().parent.parent.parent

DEFAULT_SOURCE_SWEEP = "ddm_model_kandidat1_1_stage1"
DEFAULT_TARGET_SWEEP = "ddm_model_kandidat1_1_bayes_refine"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Model-based refinement sweep for model_kandidat1_1 based on previous sweep results."
    )
    parser.add_argument("--count", type=int, default=36, help="Number of refinement runs to launch.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")
    parser.add_argument("--source-sweep-name", default=DEFAULT_SOURCE_SWEEP, help="Existing sweep folder to learn from.")
    parser.add_argument("--sweep-name", default=DEFAULT_TARGET_SWEEP, help="Output subfolder for the refinement sweep.")
    parser.add_argument("--wandb-project", default="model_kandidat1_1_ddm_refine", help="W&B project name.")
    parser.add_argument("--wandb-group", default="model_kandidat1_1_ddm_refine", help="W&B group name.")
    parser.add_argument("--top-k", type=int, default=8, help="How many top prior runs define the promising region.")
    parser.add_argument("--candidate-pool-size", type=int, default=6000, help="How many random candidate configs to score with the surrogate.")
    parser.add_argument("--kappa", type=float, default=1.0, help="Exploration strength for LCB acquisition.")
    parser.add_argument(
        "--objective",
        choices=["sdf", "latent", "combined"],
        default="combined",
        help="Target score used to rank previous runs.",
    )
    parser.add_argument(
        "--warmstart-from-baseline",
        action="store_true",
        help="Warmstart from the known baseline checkpoint before training each refine run.",
    )
    return parser.parse_args()


def read_rows(source_sweep_root: Path) -> list[dict]:
    json_path = source_sweep_root / "sweep_results.json"
    csv_path = source_sweep_root / "sweep_results.csv"
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    raise FileNotFoundError(f"No sweep results found in {source_sweep_root}")


def parse_float(row: dict, key: str, default: float) -> float:
    value = row.get(key, default)
    if value in (None, "", "None"):
        return float(default)
    return float(value)


def parse_int(row: dict, key: str, default: int) -> int:
    value = row.get(key, default)
    if value in (None, "", "None"):
        return int(default)
    return int(float(value))


def objective_value(row: dict, objective: str) -> float:
    sdf_mse = parse_float(row, "sdf_mse", math.inf)
    latent_mse = parse_float(row, "latent_mse", math.inf)
    if objective == "sdf":
        return sdf_mse
    if objective == "latent":
        return latent_mse
    return sdf_mse + 0.25 * latent_mse


def normalize_row(row: dict) -> dict:
    return {
        "conditioning_mode": row.get("conditioning_mode", base_sweep.BEST_CONFIG["conditioning_mode"]),
        "alpha_loss_type": row.get("alpha_loss_type", base_sweep.BEST_CONFIG["alpha_loss_type"]),
        "alpha_loss_weight": parse_float(row, "alpha_loss_weight", base_sweep.BEST_CONFIG["alpha_loss_weight"]),
        "alpha_penalty_weight": parse_float(row, "alpha_penalty_weight", base_sweep.BEST_CONFIG["alpha_penalty_weight"]),
        "T": parse_int(row, "T", base_sweep.BEST_CONFIG["T"]),
        "end_x": parse_float(row, "end_x", base_sweep.BEST_CONFIG["end_x"]),
        "lr": parse_float(row, "lr", base_sweep.BEST_CONFIG["lr"]),
        "epochs": parse_int(row, "epochs", base_sweep.BEST_CONFIG["epochs"]),
        "batch_size": parse_int(row, "batch_size", base_sweep.BEST_CONFIG["batch_size"]),
        "grad_clip": parse_float(row, "grad_clip", base_sweep.BEST_CONFIG["grad_clip"]),
        "weight_decay": parse_float(row, "weight_decay", base_sweep.BEST_CONFIG["weight_decay"]),
        "repeat_index": parse_int(row, "repeat_index", 0),
    }


def nearest_option(value, options):
    options_arr = np.asarray(list(options), dtype=float)
    idx = int(np.argmin(np.abs(options_arr - float(value))))
    candidate = options_arr[idx]
    if isinstance(list(options)[0], int):
        return int(candidate)
    return float(candidate)


def encode_config(config: dict) -> np.ndarray:
    vec: list[float] = []

    for opt in base_sweep.CONDITIONING_MODES:
        vec.append(1.0 if config["conditioning_mode"] == opt else 0.0)
    for opt in base_sweep.ALPHA_LOSS_TYPES:
        vec.append(1.0 if config["alpha_loss_type"] == opt else 0.0)

    numeric_specs = [
        ("alpha_loss_weight", base_sweep.ALPHA_LOSS_WEIGHT_OPTIONS),
        ("alpha_penalty_weight", base_sweep.ALPHA_PENALTY_WEIGHT_OPTIONS),
        ("T", base_sweep.T_OPTIONS),
        ("end_x", base_sweep.END_X_OPTIONS),
        ("lr", base_sweep.LR_OPTIONS),
        ("epochs", base_sweep.EPOCH_OPTIONS),
        ("batch_size", base_sweep.BATCH_SIZE_OPTIONS),
        ("grad_clip", base_sweep.GRAD_CLIP_OPTIONS),
        ("weight_decay", base_sweep.WEIGHT_DECAY_OPTIONS),
    ]
    for key, options in numeric_specs:
        lo = float(min(options))
        hi = float(max(options))
        if hi <= lo:
            vec.append(0.0)
        else:
            vec.append((float(config[key]) - lo) / (hi - lo))

    return np.asarray(vec, dtype=np.float32)


def random_config(rng: random.Random) -> dict:
    config = {
        "conditioning_mode": rng.choice(base_sweep.CONDITIONING_MODES),
        "alpha_loss_type": rng.choice(base_sweep.ALPHA_LOSS_TYPES),
        "alpha_loss_weight": float(rng.choice(base_sweep.ALPHA_LOSS_WEIGHT_OPTIONS)),
        "alpha_penalty_weight": float(rng.choice(base_sweep.ALPHA_PENALTY_WEIGHT_OPTIONS)),
        "T": int(rng.choice(base_sweep.T_OPTIONS)),
        "end_x": float(rng.choice(base_sweep.END_X_OPTIONS)),
        "lr": float(rng.choice(base_sweep.LR_OPTIONS)),
        "epochs": int(rng.choice(base_sweep.EPOCH_OPTIONS)),
        "batch_size": int(rng.choice(base_sweep.BATCH_SIZE_OPTIONS)),
        "grad_clip": float(rng.choice(base_sweep.GRAD_CLIP_OPTIONS)),
        "weight_decay": float(rng.choice(base_sweep.WEIGHT_DECAY_OPTIONS)),
        "repeat_index": int(rng.randint(0, 99999)),
    }
    config["run_tag"] = base_sweep.build_run_tag(config)
    return config


def fit_surrogate(rows: list[dict], objective: str) -> RandomForestRegressor:
    ok_rows = [row for row in rows if row.get("status") == "ok" and row.get("sdf_mse") not in (None, "", "None")]
    X = np.stack([encode_config(normalize_row(row)) for row in ok_rows], axis=0)
    y = np.asarray([objective_value(row, objective) for row in ok_rows], dtype=np.float64)
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def predict_with_uncertainty(model: RandomForestRegressor, configs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack([encode_config(cfg) for cfg in configs], axis=0)
    tree_preds = np.stack([est.predict(X) for est in model.estimators_], axis=0)
    mean = tree_preds.mean(axis=0)
    std = tree_preds.std(axis=0)
    return mean, std


def propose_configs(
    rows: list[dict],
    count: int,
    seed: int,
    top_k: int,
    objective: str,
    candidate_pool_size: int,
    kappa: float,
) -> list[dict]:
    ok_rows = [row for row in rows if row.get("status") == "ok" and row.get("sdf_mse") not in (None, "", "None")]
    if not ok_rows:
        raise RuntimeError("No successful rows with metrics found in source sweep.")

    ranked = sorted(ok_rows, key=lambda row: objective_value(row, objective))
    elites = [normalize_row(row) for row in ranked[: max(1, min(top_k, len(ranked)))]]
    surrogate = fit_surrogate(ok_rows, objective)

    rng = random.Random(seed)
    seen_tags = {str(row.get("run_tag")) for row in rows if row.get("run_tag")}

    candidate_pool: list[dict] = []
    candidate_tags: set[str] = set()

    for elite_idx, elite in enumerate(elites):
        cfg = dict(elite)
        cfg["repeat_index"] = elite_idx
        cfg["run_tag"] = base_sweep.build_run_tag(cfg)
        if cfg["run_tag"] not in seen_tags and cfg["run_tag"] not in candidate_tags:
            candidate_pool.append(cfg)
            candidate_tags.add(cfg["run_tag"])

    attempts = 0
    max_attempts = max(candidate_pool_size * 20, 10000)
    while len(candidate_pool) < candidate_pool_size and attempts < max_attempts:
        attempts += 1
        cfg = random_config(rng)
        if cfg["run_tag"] in seen_tags or cfg["run_tag"] in candidate_tags:
            continue
        candidate_pool.append(cfg)
        candidate_tags.add(cfg["run_tag"])

    if not candidate_pool:
        raise RuntimeError("No candidate configs available for surrogate refinement.")

    mean, std = predict_with_uncertainty(surrogate, candidate_pool)
    acquisition = mean - float(kappa) * std
    order = np.argsort(acquisition)

    proposed: list[dict] = []
    used_tags: set[str] = set()
    for idx in order.tolist():
        cfg = dict(candidate_pool[idx])
        if cfg["run_tag"] in used_tags:
            continue
        cfg["surrogate_mean"] = float(mean[idx])
        cfg["surrogate_std"] = float(std[idx])
        cfg["acquisition_lcb"] = float(acquisition[idx])
        proposed.append(cfg)
        used_tags.add(cfg["run_tag"])
        if len(proposed) >= count:
            break

    return proposed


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
    device = base_sweep.choose_device(args.device)
    base_sweep.configure_reproducibility(device, args.seed)

    source_root = repo_root / "outputs" / "model_kandidat1_1" / "ddm_sweeps" / args.source_sweep_name
    rows = read_rows(source_root)
    configs = propose_configs(
        rows,
        args.count,
        args.seed,
        args.top_k,
        args.objective,
        args.candidate_pool_size,
        args.kappa,
    )

    print("[ddm_sweep_model_kandidat1_1_refine_from_results] starting prepare_data_a()", flush=True)
    prepared_a = base_sweep.kandidat_pipeline.prepare_data_a()
    print("[ddm_sweep_model_kandidat1_1_refine_from_results] finished prepare_data_a()", flush=True)

    sweep_root = base_sweep.ensure_dir(repo_root / "outputs" / "model_kandidat1_1" / "ddm_sweeps" / args.sweep_name)
    print("[ddm_sweep_model_kandidat1_1_refine_from_results] preparing shared AE", flush=True)
    sdf_model, ae_checkpoint_path, _ = base_sweep.train_shared_ae(prepared_a, sweep_root, device)
    print(f"[ddm_sweep_model_kandidat1_1_refine_from_results] shared AE ready: {ae_checkpoint_path}", flush=True)

    base_sweep.save_json(
        {
            "source_sweep_name": args.source_sweep_name,
            "source_sweep_root": str(source_root),
            "objective": args.objective,
            "top_k": args.top_k,
            "selected_count": len(configs),
            "seed": args.seed,
            "device": device,
            "warmstart_from_baseline": bool(args.warmstart_from_baseline),
            "proposed_configs": configs,
            "reproducibility": base_sweep.build_repro_metadata(device, args.seed),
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

        run_seed = int(args.seed + 1000 * idx)
        base_sweep.configure_reproducibility(device, run_seed)
        train_loader, val_loader, test_loader, n_train_fraction = base_sweep.prepare_datasets(
            prepared_a,
            fraction=100,
            batch_size=config["batch_size"],
            seed=run_seed,
        )

        base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
            latent_channels=base_sweep.kandidat_model.SDF_AE_LATENT_CHANNELS,
            c_dim=4,
            hid_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        wrapper_unet = base_sweep.ConditioningModeWrapper(base_unet, config["conditioning_mode"]).to(device)

        warmstart_checkpoint = None
        if args.warmstart_from_baseline:
            warmstart_checkpoint = base_sweep.maybe_warmstart_unet(wrapper_unet, device)

        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=config["T"],
            start_x=base_sweep.kandidat_model.A_NEW_START_X,
            end_x=config["end_x"],
            start_alpha=base_sweep.kandidat_model.A_NEW_START_ALPHA,
            end_alpha=base_sweep.kandidat_model.A_NEW_END_ALPHA,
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
                "source_sweep_name": args.source_sweep_name,
                "objective": args.objective,
                "top_k": args.top_k,
                "warmstart_from_baseline": bool(args.warmstart_from_baseline),
                "sweep_name": args.sweep_name,
            },
            reinit=True,
        )
        try:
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
                    "config": {
                        **config,
                        "fraction": 100,
                        "device": device,
                        "seed": run_seed,
                        "warmstart_checkpoint": None if warmstart_checkpoint is None else str(warmstart_checkpoint),
                    },
                    "history": history,
                    "rng_state": base_sweep.collect_rng_state(device),
                },
                checkpoint_dir / f"resume_checkpoint_final_{config['run_tag']}.pt",
            )
            base_sweep.save_json(history, metrics_dir / "training_history_a_new.json")
            base_sweep.pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_new.csv", index=False)

            noise_metrics, generation_metrics, airfoil_stats_df = base_sweep.collect_metrics(
                wrapper_unet,
                sampler,
                sdf_model,
                test_loader,
                prepared_a,
                device,
                config,
            )
            base_sweep.save_json(noise_metrics, metrics_dir / "test_noise_metrics_a_new.json")
            base_sweep.save_json(generation_metrics, metrics_dir / "generation_metrics_a_new.json")
            airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_new.csv", index=False)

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
        except Exception as exc:
            status = "failed"
            error_message = str(exc)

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
        base_sweep.save_json(results, sweep_root / "sweep_results.json")

    ok_rows = [r for r in results if r["status"] == "ok" and r.get("sdf_mse") is not None and r.get("latent_mse") is not None]
    if ok_rows:
        best_by_sdf = min(ok_rows, key=lambda r: r["sdf_mse"])
        best_by_latent = min(ok_rows, key=lambda r: r["latent_mse"])
        base_sweep.save_json(best_by_sdf, sweep_root / "best_by_sdf_mse.json")
        base_sweep.save_json(best_by_latent, sweep_root / "best_by_latent_mse.json")


if __name__ == "__main__":
    main()
