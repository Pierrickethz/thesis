from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd

try:
    import wandb
except Exception:
    wandb = None

try:
    if __package__:
        from . import model
        from . import pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    model_spec = importlib.util.spec_from_file_location("model_b_onestep_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    assert model_spec.loader is not None
    model_spec.loader.exec_module(model)

    pipeline_spec = importlib.util.spec_from_file_location("model_b_onestep_pipeline", _THIS_DIR / "pipeline.py")
    pipeline = importlib.util.module_from_spec(pipeline_spec)
    assert pipeline_spec.loader is not None
    pipeline_spec.loader.exec_module(pipeline)


ROOT = Path(__file__).resolve().parent
SWEEP_OUTPUT_ROOT = ROOT / "outputs" / "wandb_sweeps"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="W&B sweep runner for model_b_onestep.")
    parser.add_argument("--sweep-name", default="candidate_conditions_losses_300")
    parser.add_argument("--wandb-project", default="model_b_onestep_sweeps")
    parser.add_argument("--wandb-group", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=int, default=100)
    return parser.parse_args()


def sweep_space():
    return {
        "condition_preset": [
            "mach_re_cltarget_minarea",
            "mach_cltarget_minarea",
            "mach_re_clerr_minarea",
            "mach_clerr_minarea",
        ],
        "use_progress_condition": [False, True],
        "delta_recon_loss_weight": [0.75, 1.0, 1.25],
        "alpha_next_loss_weight": [0.05, 0.1, 0.2],
        "delta_direction_loss_weight": [0.0, 0.05, 0.1],
        "delta_norm_loss_weight": [0.0, 0.02, 0.05],
        "one_step_xy_recon_loss_weight": [0.0, 0.001, 0.002],
        "one_step_do_no_harm_loss_weight": [0.0, 0.001, 0.002],
        "delta_magnitude_guard_loss_weight": [0.0, 0.01, 0.02],
        "large_step_weight_strength": [0.5, 1.0, 1.5],
    }


def sample_config(rng: random.Random, run_idx: int) -> dict:
    space = sweep_space()
    cfg = {key: rng.choice(values) for key, values in space.items()}
    cfg["epochs"] = 300
    cfg["use_initial_case_conditions_only"] = True
    cfg["train_fraction"] = 100
    cfg["seed"] = int(rng.randint(1, 10_000_000))
    cfg["run_index"] = int(run_idx)
    payload = json.dumps(cfg, sort_keys=True)
    short_hash = hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]
    cfg["run_tag"] = f"run{run_idx:03d}_{short_hash}"
    return cfg


def maybe_init_wandb(args, config: dict, run_root: Path):
    if args.wandb_mode == "disabled" or wandb is None:
        return None
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group or args.sweep_name,
        name=config["run_tag"],
        config=config,
        dir=str(run_root),
        mode=args.wandb_mode,
        reinit=True,
    )


def apply_config(config: dict, run_root: Path) -> Path:
    output_dir = ensure_dir(run_root / "output")
    checkpoint_dir = ensure_dir(run_root / "checkpoints" / "ddm")

    model.LOADING_AE = True
    model.LOADING_DDM = False
    model.TRAIN_FRACTION = float(config["train_fraction"])
    model.SEED = int(config["seed"])
    model.DDM_TRAIN_EPOCHS = int(config["epochs"])
    model.USE_INITIAL_CASE_CONDITIONS_ONLY = True
    model.DELTA_Z_RECON_LOSS_WEIGHT = float(config["delta_recon_loss_weight"])
    model.ALPHA_NEXT_LOSS_WEIGHT = float(config["alpha_next_loss_weight"])
    model.DELTA_DIRECTION_LOSS_WEIGHT = float(config["delta_direction_loss_weight"])
    model.DELTA_NORM_LOSS_WEIGHT = float(config["delta_norm_loss_weight"])
    model.ONE_STEP_XY_RECON_LOSS_WEIGHT = float(config["one_step_xy_recon_loss_weight"])
    model.ONE_STEP_DO_NO_HARM_LOSS_WEIGHT = float(config["one_step_do_no_harm_loss_weight"])
    model.DELTA_MAGNITUDE_GUARD_LOSS_WEIGHT = float(config["delta_magnitude_guard_loss_weight"])
    model.LARGE_STEP_WEIGHT_ENABLE = True
    model.LARGE_STEP_WEIGHT_STRENGTH = float(config["large_step_weight_strength"])
    model.DDM_CHECKPOINT_DIR = checkpoint_dir
    model.set_condition_preset(str(config["condition_preset"]))
    model.set_use_progress_condition(bool(config["use_progress_condition"]))
    model.set_run_variant_tag(str(config["run_tag"]))
    model.refresh_checkpoint_paths()
    return output_dir


def extract_log_metrics(summary: dict) -> dict:
    ddm = summary.get("DDM_Model_B_Onestep", {})
    gen = ddm.get("generation_metrics", {})
    one = ddm.get("one_step_metrics_summary", {})
    return {
        "rollout_xy_mse": gen.get("rollout_xy_mse", gen.get("xy_mse")),
        "rollout_xy_mae": gen.get("rollout_xy_mae", gen.get("xy_mae")),
        "rollout_shape_mse": gen.get("shape_mse"),
        "rollout_aoa_mae": gen.get("aoa_mae"),
        "one_step_xy_mse": one.get("xy_mse"),
        "one_step_xy_mae": one.get("xy_mae"),
        "one_step_latent_mse": one.get("latent_mse"),
        "one_step_aoa_mae": one.get("aoa_mae"),
    }


def maybe_log_artifacts(run, run_root: Path):
    if run is None or wandb is None:
        return
    artifact = wandb.Artifact(name=f"{run.name}-artifacts", type="model_b_onestep_run")
    for path in [
        run_root / "config.json",
        run_root / "output" / "metrics" / "metrics_summary.json",
        run_root / "output" / "metrics" / "one_step_metrics_summary.json",
        run_root / "checkpoints" / "ddm",
    ]:
        if path.exists():
            artifact.add_dir(str(path), name=path.name) if path.is_dir() else artifact.add_file(str(path), name=path.name)
    run.log_artifact(artifact)


def main():
    args = parse_args()
    rng = random.Random(int(args.seed))
    sweep_root = ensure_dir(SWEEP_OUTPUT_ROOT / args.sweep_name)
    rows = []

    for run_idx in range(1, int(args.count) + 1):
        config = sample_config(rng, run_idx)
        run_root = ensure_dir(sweep_root / config["run_tag"])
        config_path = run_root / "config.json"
        summary_path = run_root / "output" / "metrics" / "metrics_summary.json"
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            row = {**config, **extract_log_metrics(summary), "status": "skipped_existing"}
            rows.append(row)
            continue

        save_json(config, config_path)
        run = maybe_init_wandb(args, config, run_root)
        try:
            output_dir = apply_config(config, run_root)
            summary = pipeline.main(fraction=args.fraction, output_dir=str(output_dir))
            save_json(summary, summary_path)
            row = {**config, **extract_log_metrics(summary), "status": "ok", "output_dir": str(output_dir)}
            rows.append(row)
            if run is not None:
                run.log(row)
                for key, value in row.items():
                    if isinstance(value, (int, float, str, bool)):
                        run.summary[key] = value
                maybe_log_artifacts(run, run_root)
        except Exception as exc:
            row = {**config, "status": "error", "error": str(exc)}
            rows.append(row)
            save_json(row, run_root / "error.json")
            if run is not None:
                run.summary["status"] = "error"
                run.summary["error"] = str(exc)
        finally:
            if run is not None:
                run.finish()
            pd.DataFrame(rows).to_csv(sweep_root / "results_summary.csv", index=False)
            save_json(rows, sweep_root / "results_summary.json")

    print(f"Sweep finished. Results: {sweep_root / 'results_summary.csv'}")


if __name__ == "__main__":
    main()
