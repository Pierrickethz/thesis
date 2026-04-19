from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    if __package__:
        from .ddm_sweep_main_bezier_overnight import (
            REPO_ROOT,
            configure_run_globals,
            ensure_dir,
            extract_result_row,
            load_existing_rows,
            maybe_init_wandb,
            maybe_log_wandb,
            maybe_log_wandb_artifacts,
            save_json,
            snapshot_sources,
            sort_results,
            collect_run_repro,
        )
        from .main_bezier import model as bezier_model
        from .main_bezier import pipeline as bezier_pipeline
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from ddm_sweep_main_bezier_overnight import (
        REPO_ROOT,
        configure_run_globals,
        ensure_dir,
        extract_result_row,
        load_existing_rows,
        maybe_init_wandb,
        maybe_log_wandb,
        maybe_log_wandb_artifacts,
        save_json,
        snapshot_sources,
        sort_results,
        collect_run_repro,
    )
    from main_bezier import model as bezier_model
    from main_bezier import pipeline as bezier_pipeline


SWEEP_NAME = "ddm_main_bezier_mini"

BASE_CONFIG = {
    "aoa_weight": 0.20,
    "lr": 1.0e-3,
    "end_x": 0.02,
    "end_alpha": 0.22,
    "apply_reg": False,
    "reg_factor": 2.5,
    "loss_type": "mse",
    "huber_delta": 0.5,
    "epochs": 4500,
    "train_seed": 123,
}

AOA_WEIGHT_OPTIONS = [0.18, 0.20, 0.22, 0.25]
LR_OPTIONS = [8.0e-4, 1.0e-3, 1.2e-3]
END_X_OPTIONS = [0.02, 0.03]
END_ALPHA_OPTIONS = [0.16, 0.22, 0.26, 0.30]
LOSS_TYPE_OPTIONS = ["mse", "huber"]
HUBER_DELTA_OPTIONS = [0.5, 1.0]
SEED_OPTIONS = [42, 123]


def parse_args():
    parser = argparse.ArgumentParser(description="Small safe DDM sweep for main_bezier lower-surface refinement.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--sweep-name", default=SWEEP_NAME)
    parser.add_argument("--epochs", type=int, default=4500)
    parser.add_argument("--train-fraction", type=float, default=100.0)
    parser.add_argument("--wandb-project", default="main_bezier_ddm_sweep")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--disable-wandb", action="store_true")
    return parser.parse_args()


def build_run_tag(config: dict) -> str:
    lr = f"{config['lr']:.5f}".replace(".", "p")
    end_x = f"{config['end_x']:.3f}".replace(".", "p")
    end_alpha = f"{config['end_alpha']:.2f}".replace(".", "p")
    aoa_weight = f"{config['aoa_weight']:.2f}".replace(".", "p")
    loss = config["loss_type"]
    huber = f"_hd{str(config['huber_delta']).replace('.', 'p')}" if loss == "huber" else ""
    return (
        f"mini_aw{aoa_weight}"
        f"_lr{lr}"
        f"_ex{end_x}"
        f"_ea{end_alpha}"
        f"_{loss}{huber}"
        f"_ep{config['epochs']}"
        f"_seed{config['train_seed']}"
    )


def build_configs(epochs: int) -> list[dict]:
    configs: list[dict] = []
    for aoa_weight in AOA_WEIGHT_OPTIONS:
        for lr in LR_OPTIONS:
            for end_x in END_X_OPTIONS:
                for end_alpha in END_ALPHA_OPTIONS:
                    for loss_type in LOSS_TYPE_OPTIONS:
                        huber_values = HUBER_DELTA_OPTIONS if loss_type == "huber" else [HUBER_DELTA_OPTIONS[0]]
                        for huber_delta in huber_values:
                            for train_seed in SEED_OPTIONS:
                                config = {
                                    "aoa_weight": float(aoa_weight),
                                    "lr": float(lr),
                                    "end_x": float(end_x),
                                    "end_alpha": float(end_alpha),
                                    "apply_reg": False,
                                    "reg_factor": 2.5,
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
        0.0 if config["loss_type"] == BASE_CONFIG["loss_type"] else 1.0,
        abs(config["huber_delta"] - BASE_CONFIG["huber_delta"]) if config["loss_type"] == "huber" else 0.0,
        abs(config["train_seed"] - BASE_CONFIG["train_seed"]),
    )


def reset_model_globals() -> None:
    bezier_model.LOADING_AE = True
    bezier_model.LOADING_DDM = False
    bezier_model.DEVICE = "auto"
    bezier_model.TRAIN_FRACTION = 100.0
    bezier_model.BATCH_SIZE = bezier_pipeline.batch_size
    bezier_model.SAVE_DIFFUSION_PLOTS = False
    bezier_model.AE_EPOCHS = 1000
    bezier_model.DDM_WEIGHTS = (1.0, 0.20)
    bezier_model.DDM_APPLY_REG = False
    bezier_model.DDM_REG_FACTOR = 2.5
    bezier_model.DDM_LOSS_TYPE = "mse"
    bezier_model.DDM_HUBER_DELTA = 0.5
    bezier_model.DDM_OPT_LR = 1.0e-3
    bezier_model.DDM_TRAIN_EPOCHS = 4500
    sampler_cfg = dict(bezier_model.SAMPLER_CFG)
    sampler_cfg["end_x"] = 0.02
    sampler_cfg["end_alpha"] = 0.22
    bezier_model.SAMPLER_CFG = sampler_cfg


def configure_mini_run_globals(config: dict, run_root: Path, device: str, train_fraction: float):
    reset_model_globals()
    bezier_model.SEED = int(config["train_seed"])
    bezier_model.DEVICE = device
    bezier_model.TRAIN_FRACTION = float(train_fraction)
    bezier_model.DDM_WEIGHTS = (1.0, float(config["aoa_weight"]))
    bezier_model.DDM_APPLY_REG = False
    bezier_model.DDM_REG_FACTOR = 2.5
    bezier_model.DDM_LOSS_TYPE = str(config["loss_type"])
    bezier_model.DDM_HUBER_DELTA = float(config["huber_delta"])
    bezier_model.DDM_OPT_LR = float(config["lr"])
    bezier_model.DDM_TRAIN_EPOCHS = int(config["epochs"])
    sampler_cfg = dict(bezier_model.SAMPLER_CFG)
    sampler_cfg["end_x"] = float(config["end_x"])
    sampler_cfg["end_alpha"] = float(config["end_alpha"])
    bezier_model.SAMPLER_CFG = sampler_cfg
    return configure_run_globals(config, run_root, device, train_fraction)


def main() -> None:
    args = parse_args()
    prepared = bezier_pipeline.prepare_data_a()

    sweep_root = ensure_dir(
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "outputs" / "ddm_sweeps" / args.sweep_name
    )
    source_snapshot_files = snapshot_sources(sweep_root / "source_snapshot")
    selected_configs = sorted(build_configs(args.epochs), key=lambda cfg: (score_config(cfg), cfg["run_tag"]))

    save_json(
        {
            "device": args.device,
            "train_fraction": float(args.train_fraction),
            "base_config": BASE_CONFIG,
            "aoa_weight_options": AOA_WEIGHT_OPTIONS,
            "lr_options": LR_OPTIONS,
            "end_x_options": END_X_OPTIONS,
            "end_alpha_options": END_ALPHA_OPTIONS,
            "loss_type_options": LOSS_TYPE_OPTIONS,
            "huber_delta_options": HUBER_DELTA_OPTIONS,
            "seed_options": SEED_OPTIONS,
            "selected_configs": selected_configs,
            "selection_note": (
                "Mini safe sweep around the current strong main_bezier baseline, "
                "focused on aoa weight, noise schedule, loss type and optimizer scale."
            ),
        },
        sweep_root / "sweep_config.json",
    )

    rows = load_existing_rows(sweep_root)
    done_tags = {r.get("run_tag") for r in rows if isinstance(r, dict) and r.get("status") == "ok"}
    pending_configs = [cfg for cfg in selected_configs if cfg["run_tag"] not in done_tags]

    print(
        f"Found {len(done_tags)} completed runs in {sweep_root.name}; "
        f"{len(pending_configs)} configs remaining.",
        flush=True,
    )

    for idx, config in enumerate(pending_configs, start=1):
        print(f"\n[{idx}/{len(pending_configs)}] Running {config['run_tag']}", flush=True)
        run_root = ensure_dir(sweep_root / config["run_tag"])
        output_dir, checkpoint_dir = configure_mini_run_globals(config, run_root, args.device, args.train_fraction)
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

        results_df = sort_results(__import__("pandas").DataFrame(rows))
        results_df.to_csv(sweep_root / "results_summary.csv", index=False)
        save_json(rows, sweep_root / "results_summary.json")

    print("\nMini sweep finished.", flush=True)
    print(f"Results: {sweep_root / 'results_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
