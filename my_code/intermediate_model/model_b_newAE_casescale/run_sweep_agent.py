"""
W&B Sweep Agent for model_b_newAE_casescale.

Usage (on cluster):
  # Step 1: Create sweep (once)
  wandb sweep sweep_config.yaml --project final_model_b_newAE_kopie --entity pdeboer-ethz

  # Step 2: Launch agents (repeat on multiple nodes/terminals)
  python3 run_sweep_agent.py --sweep_id <SWEEP_ID> --count 10

  # Or with the background launch script:
  bash launch_sweep.sh <SWEEP_ID>
"""
import sys
import os
import json
import argparse
from pathlib import Path

LOCAL = Path(__file__).resolve().parent
sys.path.insert(0, str(LOCAL))


def run_one(config: dict) -> dict:
    """Run a single training + evaluation with the given sweep config."""
    import pipeline as pipe
    import model as m

    # Apply hyperparameters from wandb config via environment variables
    os.environ["MODEL_B_LOG_MAG_LOSS_WEIGHT"]          = str(config.get("log_mag_loss_weight", 0.005))
    os.environ["MODEL_B_DIRECTION_LOSS_WEIGHT"]         = str(config.get("direction_loss_weight", 1.0))
    os.environ["MODEL_B_TRAJ_NORM_SMOOTH_SIGMA"]        = str(config.get("traj_norm_smooth_sigma", 0.0))
    os.environ["MODEL_B_PURE_TERMINAL_FRACTION"]        = str(config.get("pure_terminal_fraction", 0.05))
    os.environ["MODEL_B_LATE_STEP_L1_SHRINK_WEIGHT"]   = str(config.get("late_step_shrink_weight", 0.01))

    # ISW weights: build (w0, 1.0, 1.0, w3) tuple
    w0 = float(config.get("isw_weight_0", 2.0))
    w3 = float(config.get("isw_weight_3", 1.0))
    os.environ["MODEL_B_ISW_PHASE_WEIGHTS"] = f"{w0},1.0,1.0,{w3}"

    # Force fresh training (no checkpoint loading for sweep)
    os.environ["MODEL_B_LOAD_DDM"] = "False"

    # Reload model module to pick up new env vars
    import importlib
    importlib.reload(m)

    # Run pipeline
    summary = pipe.main(fraction=100)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep_id", type=str, required=False,
                        help="W&B sweep ID (e.g. pdeboer-ethz/final_model_b_newAE_kopie/abc123)")
    parser.add_argument("--count", type=int, default=5,
                        help="Number of runs for this agent")
    args = parser.parse_args()

    import wandb

    def sweep_run():
        run = wandb.init()
        cfg = dict(run.config)
        print(f"\n[sweep] Starting run {run.id} with config: {cfg}\n")

        try:
            summary = run_one(cfg)
        except Exception as e:
            print(f"[sweep] Run failed: {e}")
            wandb.log({"xy_rmse": 9.99, "ddm_index": 99.0, "error": str(e)})
            return

        # Extract key metrics
        ddm = summary.get("DDM", {})
        gen = ddm.get("generation_metrics", {})
        ae_floor = summary.get("AE_floor", {})
        train_hist = ddm.get("history", {})

        xy_rmse    = float(gen.get("xy_rmse_rollout", gen.get("xy_rmse", 9.99)))
        ddm_index  = float(ae_floor.get("ddm_index", 99.0))
        best_epoch = int(train_hist.get("selected_epoch", -1))
        aoa_mae    = float(gen.get("aoa_mae", -1))
        sampler    = str(gen.get("rollout_selection_label", "unknown"))

        print(f"[sweep] xy_rmse={xy_rmse:.4f}  DDM-Index={ddm_index:.2f}  "
              f"best_epoch={best_epoch}  sampler={sampler}")

        wandb.log({
            "xy_rmse":         xy_rmse,
            "ddm_index":       ddm_index,
            "best_epoch":      best_epoch,
            "aoa_mae":         aoa_mae,
            "sampler":         sampler,
            # Log config for reference
            "log_mag_loss_weight":       float(cfg.get("log_mag_loss_weight", 0.005)),
            "direction_loss_weight":     float(cfg.get("direction_loss_weight", 1.0)),
            "traj_norm_smooth_sigma":    float(cfg.get("traj_norm_smooth_sigma", 0.0)),
            "pure_terminal_fraction":    float(cfg.get("pure_terminal_fraction", 0.05)),
            "late_step_shrink_weight":   float(cfg.get("late_step_shrink_weight", 0.01)),
            "isw_weight_0":              float(cfg.get("isw_weight_0", 2.0)),
            "isw_weight_3":              float(cfg.get("isw_weight_3", 1.0)),
        })

    if args.sweep_id:
        wandb.agent(
            args.sweep_id,
            function=sweep_run,
            count=args.count,
        )
    else:
        # Single test run without sweep
        print("No sweep_id given — running single test with defaults.")
        os.environ["MODEL_B_LOAD_DDM"] = "False"
        import pipeline as pipe
        summary = pipe.main(fraction=100)
        print(json.dumps({
            "xy_rmse": summary.get("DDM", {}).get("generation_metrics", {}).get("xy_rmse_rollout"),
            "ddm_index": summary.get("AE_floor", {}).get("ddm_index"),
        }, indent=2))


if __name__ == "__main__":
    main()
