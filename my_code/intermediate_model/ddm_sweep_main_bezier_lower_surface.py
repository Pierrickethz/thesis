from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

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


SWEEP_NAME = "ddm_main_bezier_lower_surface"

BASE_CONFIG = {
    "aoa_weight": 0.20,
    "lr": 1.0e-3,
    "end_x": 0.02,
    "end_alpha": 0.26,
    "apply_reg": False,
    "reg_factor": 2.5,
    "loss_type": "huber",
    "huber_delta": 0.5,
    "epochs": 4500,
    "train_seed": 123,
    "geom_reg_weight": 1.0e-5,
    "lower_surface_weight": 1.02,
}

LOWER_SURFACE_WEIGHT_OPTIONS = [1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.14, 1.17, 1.20]


def parse_args():
    parser = argparse.ArgumentParser(description="Tiny lower-surface sweep around the best main_bezier candidate.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--sweep-name", default=SWEEP_NAME)
    parser.add_argument("--epochs", type=int, default=4500)
    parser.add_argument("--train-fraction", type=float, default=100.0)
    parser.add_argument("--wandb-project", default="main_bezier_lower_surface_mini")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--disable-wandb", action="store_true")
    return parser.parse_args()


def build_run_tag(config: dict) -> str:
    lower = f"{config['lower_surface_weight']:.2f}".replace(".", "p")
    return f"lsw_{lower}_geom1e5_huber_ea026_seed123_ep{config['epochs']}"


def build_configs(epochs: int) -> list[dict]:
    configs = []
    for lower_surface_weight in LOWER_SURFACE_WEIGHT_OPTIONS:
        config = dict(BASE_CONFIG)
        config["epochs"] = int(epochs)
        config["lower_surface_weight"] = float(lower_surface_weight)
        config["run_tag"] = build_run_tag(config)
        configs.append(config)
    return configs


def reset_model_globals() -> None:
    bezier_model.LOADING_AE = True
    bezier_model.LOADING_DDM = False
    bezier_model.DEVICE = "auto"
    bezier_model.TRAIN_FRACTION = 100.0
    bezier_model.BATCH_SIZE = bezier_pipeline.batch_size
    bezier_model.SAVE_DIFFUSION_PLOTS = False
    bezier_model.AE_EPOCHS = 1000
    bezier_model.SEED = 123
    bezier_model.DDM_WEIGHTS = (1.0, 0.20)
    bezier_model.DDM_APPLY_REG = False
    bezier_model.DDM_REG_FACTOR = 2.5
    bezier_model.DDM_LOSS_TYPE = "huber"
    bezier_model.DDM_HUBER_DELTA = 0.5
    bezier_model.DDM_OPT_LR = 1.0e-3
    bezier_model.DDM_TRAIN_EPOCHS = 4500
    bezier_model.DDM_GEOM_REG_WEIGHT = 1.0e-5
    bezier_model.DDM_LOWER_SURFACE_WEIGHT = 1.02
    sampler_cfg = dict(bezier_model.SAMPLER_CFG)
    sampler_cfg["end_x"] = 0.02
    sampler_cfg["end_alpha"] = 0.26
    bezier_model.SAMPLER_CFG = sampler_cfg


def configure_lower_surface_run(config: dict, run_root: Path, device: str, train_fraction: float):
    reset_model_globals()
    bezier_model.SEED = int(config["train_seed"])
    bezier_model.DEVICE = device
    bezier_model.TRAIN_FRACTION = float(train_fraction)
    bezier_model.DDM_TRAIN_EPOCHS = int(config["epochs"])
    bezier_model.DDM_GEOM_REG_WEIGHT = float(config["geom_reg_weight"])
    bezier_model.DDM_LOWER_SURFACE_WEIGHT = float(config["lower_surface_weight"])
    return configure_run_globals(config, run_root, device, train_fraction)


def main() -> None:
    args = parse_args()
    prepared = bezier_pipeline.prepare_data_a()

    sweep_root = ensure_dir(
        REPO_ROOT / "my_code" / "intermediate_model" / "main_bezier" / "outputs" / "ddm_sweeps" / args.sweep_name
    )
    source_snapshot_files = snapshot_sources(sweep_root / "source_snapshot")
    selected_configs = build_configs(args.epochs)

    save_json(
        {
            "device": args.device,
            "train_fraction": float(args.train_fraction),
            "base_config": BASE_CONFIG,
            "lower_surface_weight_options": LOWER_SURFACE_WEIGHT_OPTIONS,
            "selected_configs": selected_configs,
            "selection_note": (
                "Nine-run lower-surface-only sweep around the current best mini-sweep candidate. "
                "Only lower_surface_weight varies; a tiny fixed geom_reg_weight=1e-5 is used to make it effective."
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
        output_dir, checkpoint_dir = configure_lower_surface_run(config, run_root, args.device, args.train_fraction)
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
            row["geom_reg_weight"] = config["geom_reg_weight"]
            row["lower_surface_weight"] = config["lower_surface_weight"]
            row["status"] = "ok"
            rows = [r for r in rows if not (isinstance(r, dict) and r.get("run_tag") == config["run_tag"])]
            rows.append(row)
            maybe_log_wandb(wandb_run, row, run_repro)
            maybe_log_wandb_artifacts(wandb_run, run_root, run_repro)
        except Exception as exc:
            failure_row = {
                "run_tag": config["run_tag"],
                "run_root": str(run_root),
                "geom_reg_weight": config["geom_reg_weight"],
                "lower_surface_weight": config["lower_surface_weight"],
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

    print("\nLower-surface sweep finished.", flush=True)
    print(f"Results: {sweep_root / 'results_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
