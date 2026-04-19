from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import shutil
import subprocess
from pathlib import Path

import pandas as pd

try:
    import wandb
except Exception:
    wandb = None

try:
    if __package__:
        from .main_bezier import model as bezier_model
        from .main_bezier import pipeline as bezier_pipeline
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from main_bezier import model as bezier_model
    from main_bezier import pipeline as bezier_pipeline


REPO_ROOT = Path(__file__).resolve().parents[2]
SWEEP_NAME = "ddm_main_bezier_overnight"

BASE_CONFIG = {
    "aoa_weight": 0.25,
    "lr": 1.0e-3,
    "end_x": 0.02,
    "end_alpha": 0.20,
    "apply_reg": False,
    "reg_factor": 2.5,
    "loss_type": "mse",
    "huber_delta": 0.5,
    "epochs": 4500,
    "train_seed": 42,
}

AOA_WEIGHT_OPTIONS = [0.10, 0.20, 0.35, 0.50, 0.70]
LR_OPTIONS = [5.0e-4, 7.0e-4, 1.0e-3, 1.4e-3, 1.8e-3]
END_X_OPTIONS = [0.010, 0.020, 0.030, 0.040]
END_ALPHA_OPTIONS = [0.10, 0.16, 0.22, 0.30, 0.40]
APPLY_REG_OPTIONS = [False, True]
REG_FACTOR_OPTIONS = [2.5, 10.0]
LOSS_TYPE_OPTIONS = ["mse", "huber"]
HUBER_DELTA_OPTIONS = [0.5, 1.0]
SEED_OPTIONS = [42, 123, 777]


def parse_args():
    parser = argparse.ArgumentParser(description="Focused overnight DDM sweep for main_bezier.")
    parser.add_argument("--count", type=int, default=18, help="Number of configs to run.")
    parser.add_argument("--seed", type=int, default=42, help="Master seed for config subset selection.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device.")
    parser.add_argument("--sweep-name", default=SWEEP_NAME, help="Output folder name under main_bezier/outputs/ddm_sweeps.")
    parser.add_argument("--epochs", type=int, default=4500, help="DDM epochs for every run in the sweep.")
    parser.add_argument("--train-fraction", type=float, default=100.0, help="Training fraction to use.")
    parser.add_argument("--wandb-project", default="main_bezier_ddm_sweep", help="W&B project name.")
    parser.add_argument("--wandb-group", default=None, help="Optional W&B group. Defaults to sweep-name.")
    parser.add_argument("--wandb-entity", default=None, help="Optional W&B entity.")
    parser.add_argument("--disable-wandb", action="store_true", help="Disable W&B logging even if installed.")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip() or None


def build_run_tag(config: dict) -> str:
    lr = f"{config['lr']:.5f}".replace(".", "p")
    end_x = f"{config['end_x']:.3f}".replace(".", "p")
    end_alpha = f"{config['end_alpha']:.2f}".replace(".", "p")
    aoa_weight = f"{config['aoa_weight']:.2f}".replace(".", "p")
    reg = "reg" if config["apply_reg"] else "noreg"
    loss = config["loss_type"]
    huber = f"_hd{str(config['huber_delta']).replace('.', 'p')}" if config["loss_type"] == "huber" else ""
    return (
        f"aw{aoa_weight}"
        f"_lr{lr}"
        f"_ex{end_x}"
        f"_ea{end_alpha}"
        f"_{reg}"
        f"_{loss}{huber}"
        f"_ep{config['epochs']}"
        f"_seed{config['train_seed']}"
    )


def build_configs(epochs: int) -> list[dict]:
    configs = []
    for aoa_weight, lr, end_x, end_alpha, apply_reg, reg_factor, loss_type, huber_delta, train_seed in itertools.product(
        AOA_WEIGHT_OPTIONS,
        LR_OPTIONS,
        END_X_OPTIONS,
        END_ALPHA_OPTIONS,
        APPLY_REG_OPTIONS,
        REG_FACTOR_OPTIONS,
        LOSS_TYPE_OPTIONS,
        HUBER_DELTA_OPTIONS,
        SEED_OPTIONS,
    ):
        if not apply_reg and reg_factor != REG_FACTOR_OPTIONS[0]:
            continue
        if loss_type == "mse" and huber_delta != HUBER_DELTA_OPTIONS[0]:
            continue
        config = {
            "aoa_weight": float(aoa_weight),
            "lr": float(lr),
            "end_x": float(end_x),
            "end_alpha": float(end_alpha),
            "apply_reg": bool(apply_reg),
            "reg_factor": float(reg_factor),
            "loss_type": str(loss_type),
            "huber_delta": float(huber_delta),
            "epochs": int(epochs),
            "train_seed": int(train_seed),
        }
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def score_config(config: dict) -> tuple[float, ...]:
    return (
        abs(config["aoa_weight"] - BASE_CONFIG["aoa_weight"]),
        abs(config["lr"] - BASE_CONFIG["lr"]),
        abs(config["end_x"] - BASE_CONFIG["end_x"]),
        abs(config["end_alpha"] - BASE_CONFIG["end_alpha"]),
        0.0 if config["apply_reg"] == BASE_CONFIG["apply_reg"] else 1.0,
        abs(config["reg_factor"] - BASE_CONFIG["reg_factor"]) if config["apply_reg"] else 0.0,
        0.0 if config["loss_type"] == BASE_CONFIG["loss_type"] else 1.0,
        abs(config["huber_delta"] - BASE_CONFIG["huber_delta"]) if config["loss_type"] == "huber" else 0.0,
        abs(config["epochs"] - BASE_CONFIG["epochs"]),
        abs(config["train_seed"] - BASE_CONFIG["train_seed"]),
    )


def select_configs(configs: list[dict], count: int, seed: int) -> list[dict]:
    configs = sorted(configs, key=lambda cfg: (score_config(cfg), cfg["run_tag"]))
    if count >= len(configs):
        return configs

    head_count = min(max(6, count // 2), count)
    selected = list(configs[:head_count])
    remaining = configs[head_count:]
    rng = random.Random(seed)
    rng.shuffle(remaining)
    selected.extend(remaining[: max(0, count - len(selected))])
    return selected


def reset_model_globals() -> None:
    bezier_model.LOADING_AE = True
    bezier_model.LOADING_DDM = False
    bezier_model.DEVICE = "auto"
    bezier_model.TRAIN_FRACTION = 100.0
    bezier_model.BATCH_SIZE = bezier_pipeline.batch_size
    bezier_model.SAVE_DIFFUSION_PLOTS = False
    bezier_model.AE_EPOCHS = 1000
    bezier_model.DDM_WEIGHTS = (1.0, 0.25)
    bezier_model.DDM_APPLY_REG = False
    bezier_model.DDM_REG_FACTOR = 2.5
    bezier_model.DDM_LOSS_TYPE = "mse"
    bezier_model.DDM_HUBER_DELTA = 0.5
    bezier_model.DDM_OPT_LR = 1.0e-3
    bezier_model.DDM_TRAIN_EPOCHS = 4500
    sampler_cfg = dict(bezier_model.SAMPLER_CFG)
    sampler_cfg["end_x"] = 0.02
    sampler_cfg["end_alpha"] = 0.20
    bezier_model.SAMPLER_CFG = sampler_cfg


def configure_run_globals(config: dict, run_root: Path, device: str, train_fraction: float) -> tuple[Path, Path]:
    reset_model_globals()
    bezier_model.SEED = int(config["train_seed"])
    bezier_model.DEVICE = device
    bezier_model.TRAIN_FRACTION = float(train_fraction)
    bezier_model.DDM_WEIGHTS = (1.0, float(config["aoa_weight"]))
    bezier_model.DDM_APPLY_REG = bool(config["apply_reg"])
    bezier_model.DDM_REG_FACTOR = float(config["reg_factor"])
    bezier_model.DDM_LOSS_TYPE = str(config["loss_type"])
    bezier_model.DDM_HUBER_DELTA = float(config["huber_delta"])
    bezier_model.DDM_OPT_LR = float(config["lr"])
    bezier_model.DDM_TRAIN_EPOCHS = int(config["epochs"])
    sampler_cfg = dict(bezier_model.SAMPLER_CFG)
    sampler_cfg["end_x"] = float(config["end_x"])
    sampler_cfg["end_alpha"] = float(config["end_alpha"])
    bezier_model.SAMPLER_CFG = sampler_cfg

    output_dir = ensure_dir(run_root / "frac100")
    checkpoint_dir = ensure_dir(run_root / "checkpoints")
    bezier_model.OUTPUT_DIR = str(output_dir)
    bezier_model.DDM_CHECKPOINT_DIR = checkpoint_dir
    bezier_model.DDM_STATE_PATH = checkpoint_dir / "ddm_unet_state_dict.pt"
    bezier_model.DDM_STATS_PATH = checkpoint_dir / "ddm_stats.pt"
    return output_dir, checkpoint_dir


def extract_result_row(metrics_summary: dict, config: dict, run_root: Path) -> dict:
    ddm_noise = metrics_summary["DDM"]["test_noise_metrics"]
    ddm_gen = metrics_summary["DDM"]["generation_metrics"]
    return {
        "run_tag": config["run_tag"],
        "run_root": str(run_root),
        "aoa_weight": config["aoa_weight"],
        "lr": config["lr"],
        "end_x": config["end_x"],
        "end_alpha": config["end_alpha"],
        "apply_reg": config["apply_reg"],
        "reg_factor": config["reg_factor"],
        "loss_type": config["loss_type"],
        "huber_delta": config["huber_delta"],
        "epochs": config["epochs"],
        "train_seed": config["train_seed"],
        "latent_and_aoa_mse_loss": ddm_noise["latent_and_aoa_mse_loss"],
        "latent_mse_loss": ddm_noise["latent_mse_loss"],
        "aoa_mse_loss": ddm_noise["aoa_mse_loss"],
        "xy_mse": ddm_gen["xy_mse"],
        "xy_mae": ddm_gen["xy_mae"],
        "xy_rmse": ddm_gen["xy_rmse"],
        "aoa_mae": ddm_gen["aoa_mae"],
        "aoa_rmse": ddm_gen["aoa_rmse"],
        "aoa_bias": ddm_gen["aoa_bias"],
        "aoa_corr": ddm_gen["aoa_corr"],
        "contour_extraction_success_rate": ddm_gen["contour_extraction_success_rate"],
        "ddm_checkpoint_path": str(bezier_model.DDM_STATE_PATH),
        "ddm_checkpoint_sha256": sha256_file(bezier_model.DDM_STATE_PATH),
        "ddm_stats_path": str(bezier_model.DDM_STATS_PATH),
        "ddm_stats_sha256": sha256_file(bezier_model.DDM_STATS_PATH),
    }


def sort_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    for col in [
        "xy_mse",
        "aoa_mae",
        "latent_and_aoa_mse_loss",
        "aoa_rmse",
    ]:
        if col not in df.columns:
            df[col] = np.nan
    return df.sort_values(
        by=[
            "xy_mse",
            "aoa_mae",
            "latent_and_aoa_mse_loss",
            "aoa_rmse",
        ],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)


def load_existing_rows(sweep_root: Path) -> list[dict]:
    results_json = sweep_root / "results_summary.json"
    if not results_json.exists():
        return []
    try:
        with open(results_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    return data if isinstance(data, list) else []


def completed_run_tags(rows: list[dict]) -> set[str]:
    done = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        run_tag = row.get("run_tag")
        status = str(row.get("status", ""))
        if run_tag and status == "ok":
            done.add(run_tag)
    return done


def snapshot_sources(snapshot_root: Path) -> list[str]:
    ensure_dir(snapshot_root)
    sources = [
        Path(__file__),
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "model.py",
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "metrics.py",
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "pipeline.py",
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "plotting" / "plotting_a.py",
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "ddm" / "ddms.py",
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "ddm" / "samplers.py",
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "ddm" / "unets.py",
    ]
    copied = []
    for source in sources:
        if source.exists():
            shutil.copy2(source, snapshot_root / source.name)
            copied.append(source.name)
    return copied


def collect_run_repro(config: dict, run_root: Path, output_dir: Path, source_snapshot_files: list[str]) -> dict:
    return {
        "git_commit": current_git_commit(),
        "config": dict(config),
        "run_root": str(run_root),
        "output_dir": str(output_dir),
        "ae_checkpoint": {
            "path": str(bezier_model.AE_STATE_PATH),
            "exists": bezier_model.AE_STATE_PATH.exists(),
            "sha256": sha256_file(bezier_model.AE_STATE_PATH),
        },
        "ae_stats": {
            "path": str(bezier_model.AE_STATS_PATH),
            "exists": bezier_model.AE_STATS_PATH.exists(),
            "sha256": sha256_file(bezier_model.AE_STATS_PATH),
        },
        "ddm_checkpoint": {
            "path": str(bezier_model.DDM_STATE_PATH),
            "exists": bezier_model.DDM_STATE_PATH.exists(),
            "sha256": sha256_file(bezier_model.DDM_STATE_PATH),
        },
        "ddm_stats": {
            "path": str(bezier_model.DDM_STATS_PATH),
            "exists": bezier_model.DDM_STATS_PATH.exists(),
            "sha256": sha256_file(bezier_model.DDM_STATS_PATH),
        },
        "source_snapshot_files": source_snapshot_files,
        "main_bezier_reproducibility_json": str(output_dir / "reproducibility.json"),
        "main_bezier_metrics_summary_json": str(output_dir / "metrics" / "metrics_summary.json"),
    }


def maybe_init_wandb(args, config: dict):
    if args.disable_wandb or wandb is None:
        return None
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group or args.sweep_name,
        job_type="ddm_sweep",
        name=config["run_tag"],
        config=dict(config),
        reinit=True,
    )


def maybe_log_wandb(run, row: dict, run_repro: dict) -> None:
    if run is None or wandb is None:
        return
    wandb.log(row)
    for key, value in row.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            run.summary[key] = value
    run.summary["git_commit"] = run_repro.get("git_commit")
    run.summary["ae_checkpoint_sha256"] = run_repro["ae_checkpoint"]["sha256"]
    run.summary["ddm_checkpoint_sha256"] = run_repro["ddm_checkpoint"]["sha256"]
    run.summary["run_reproducibility_json"] = str(Path(run_repro["run_root"]) / "run_reproducibility.json")


def maybe_log_wandb_artifacts(run, run_root: Path, run_repro: dict) -> None:
    if run is None or wandb is None:
        return
    artifact = wandb.Artifact(f"{run.name}_artifacts", type="main_bezier_ddm_run")
    for key in ("ae_checkpoint", "ae_stats", "ddm_checkpoint", "ddm_stats"):
        path = Path(run_repro[key]["path"])
        if path.exists():
            artifact.add_file(str(path), name=f"{key}/{path.name}")
    repro_json = run_root / "run_reproducibility.json"
    if repro_json.exists():
        artifact.add_file(str(repro_json), name="run_reproducibility.json")
    metrics_json = Path(run_repro["main_bezier_metrics_summary_json"])
    if metrics_json.exists():
        artifact.add_file(str(metrics_json), name="metrics_summary.json")
    run.log_artifact(artifact)


def main() -> None:
    args = parse_args()
    prepared = bezier_pipeline.prepare_data_a()

    sweep_root = ensure_dir(
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "outputs" / "ddm_sweeps" / args.sweep_name
    )
    source_snapshot_files = snapshot_sources(sweep_root / "source_snapshot")

    all_configs = build_configs(args.epochs)
    selected_configs = select_configs(all_configs, args.count, args.seed)
    save_json(
        {
            "count": int(args.count),
            "device": args.device,
            "master_seed": int(args.seed),
            "train_fraction": float(args.train_fraction),
            "base_config": BASE_CONFIG,
            "aoa_weight_options": AOA_WEIGHT_OPTIONS,
            "lr_options": LR_OPTIONS,
            "end_x_options": END_X_OPTIONS,
            "end_alpha_options": END_ALPHA_OPTIONS,
            "apply_reg_options": APPLY_REG_OPTIONS,
            "reg_factor_options": REG_FACTOR_OPTIONS,
            "loss_type_options": LOSS_TYPE_OPTIONS,
            "huber_delta_options": HUBER_DELTA_OPTIONS,
            "seed_options": SEED_OPTIONS,
            "selected_configs": selected_configs,
            "selection_note": (
                "Configs are chosen around the current strong main_bezier baseline, "
                "with emphasis on DDM noise schedules, AoA weighting, optimizer scale, seed, and loss variant."
            ),
        },
        sweep_root / "sweep_config.json",
    )

    rows = load_existing_rows(sweep_root)
    done_tags = completed_run_tags(rows)
    pending_configs = [cfg for cfg in selected_configs if cfg["run_tag"] not in done_tags]

    print(
        f"Found {len(done_tags)} completed runs in {sweep_root.name}; "
        f"{len(pending_configs)} configs remaining.",
        flush=True,
    )

    for idx, config in enumerate(pending_configs, start=1):
        print(f"\n[{idx}/{len(pending_configs)}] Running {config['run_tag']}", flush=True)
        run_root = ensure_dir(sweep_root / config["run_tag"])
        output_dir, checkpoint_dir = configure_run_globals(config, run_root, args.device, args.train_fraction)
        save_json(config, run_root / "run_config.json")
        wandb_run = maybe_init_wandb(args, config)

        try:
            bezier_model.main(prepared)
            metrics_summary_path = output_dir / "metrics" / "metrics_summary.json"
            if not metrics_summary_path.exists():
                raise FileNotFoundError(f"Missing metrics summary: {metrics_summary_path}")
            with open(metrics_summary_path, "r", encoding="utf-8") as f:
                metrics_summary = json.load(f)
            run_repro = collect_run_repro(config, run_root, output_dir, source_snapshot_files)
            save_json(run_repro, run_root / "run_reproducibility.json")
            row = extract_result_row(metrics_summary, config, run_root)
            row["run_reproducibility_json"] = str(run_root / "run_reproducibility.json")
            row["git_commit"] = run_repro["git_commit"]
            row["status"] = "ok"
            rows = [r for r in rows if not (isinstance(r, dict) and r.get("run_tag") == config["run_tag"])]
            rows.append(row)
            maybe_log_wandb(wandb_run, row, run_repro)
            maybe_log_wandb_artifacts(wandb_run, run_root, run_repro)
        except Exception as exc:
            failure_row = {
                "run_tag": config["run_tag"],
                "run_root": str(run_root),
                "aoa_weight": config["aoa_weight"],
                "lr": config["lr"],
                "end_x": config["end_x"],
                "end_alpha": config["end_alpha"],
                "apply_reg": config["apply_reg"],
                "reg_factor": config["reg_factor"],
                "loss_type": config["loss_type"],
                "huber_delta": config["huber_delta"],
                "epochs": config["epochs"],
                "train_seed": config["train_seed"],
                "status": f"failed: {type(exc).__name__}: {exc}",
            }
            rows = [r for r in rows if not (isinstance(r, dict) and r.get("run_tag") == config["run_tag"])]
            rows.append(failure_row)
            if wandb_run is not None:
                wandb_run.summary["error"] = str(exc)
        finally:
            if wandb_run is not None:
                wandb_run.finish()

        results_df = sort_results(pd.DataFrame(rows))
        results_df.to_csv(sweep_root / "results_summary.csv", index=False)
        save_json(rows, sweep_root / "results_summary.json")

    print("\nSweep finished.", flush=True)
    print(f"Results: {sweep_root / 'results_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
