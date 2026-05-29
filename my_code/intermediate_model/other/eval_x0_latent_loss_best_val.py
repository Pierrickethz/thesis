from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

import ddm_sweep_model_a_alpha_focus as base_sweep
import pipeline as base
from components import SDF, sampler2D_a, unet2D_a
from models import model_a


repo_root = Path(__file__).resolve().parent.parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate best-val checkpoints from an x0 latent loss sweep.")
    parser.add_argument("--sweep-name", default="ddm_model_a_x0_latent_loss_overnight")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-runs", type=int, default=0, help="Evaluate only first N runs from sweep_results.csv; 0 means all.")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_sweep_rows(sweep_root: Path) -> list[dict]:
    csv_path = sweep_root / "sweep_results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(value, default=0.0):
    try:
        if value in {None, "", "-"}:
            return default
        return float(value)
    except Exception:
        return default


def to_int(value, default=0):
    try:
        if value in {None, "", "-"}:
            return default
        return int(float(value))
    except Exception:
        return default


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_unet_from_config(config: dict, device: str):
    base_unet = unet2D_a.SpatialLatentUNetAoAInit_a_new(
        latent_channels=model_a.SDF_AE_LATENT_CHANNELS,
        c_dim=4,
        hid_dim=to_int(config.get("hid_dim"), 64),
        time_dim=to_int(config.get("time_dim"), 64),
        cond_dim=to_int(config.get("cond_dim"), 32),
    ).to(device)
    return base_sweep.ConditioningModeWrapper(
        base_unet,
        conditioning_mode=config.get("conditioning_mode", "no_alpha_anywhere"),
    ).to(device)


def main() -> None:
    args = parse_args()
    device = base_sweep.choose_device(args.device)
    base_sweep.configure_reproducibility(device, args.seed)

    sweep_root = repo_root / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name
    if not sweep_root.exists():
        cluster_root = Path("/cluster/home/pdeboer/thesis") / "outputs" / "model_a" / "ddm_sweeps" / args.sweep_name
        if cluster_root.exists():
            sweep_root = cluster_root
    if not sweep_root.exists():
        raise FileNotFoundError(sweep_root)

    print("[eval_x0_latent_loss_best_val] starting prepare_data_a()", flush=True)
    prepared_a = base.prepare_data_a()
    print("[eval_x0_latent_loss_best_val] finished prepare_data_a()", flush=True)

    ae_path = sweep_root / "shared_ae" / f"sdf_ae_{model_a.SDF_AE_CHECKPOINT_TAG}.pt"
    if not ae_path.exists():
        raise FileNotFoundError(ae_path)

    sdf_model = SDF.SpatialSDFAutoencoder(
        H=model_a.H,
        W=model_a.W,
        latent_channels=model_a.SDF_AE_LATENT_CHANNELS,
        latent_h=model_a.SDF_AE_LATENT_H,
        latent_w=model_a.SDF_AE_LATENT_W,
        channels=model_a.SDF_AE_CHANNELS,
    ).to(device)
    sdf_model.load_state_dict(torch.load(ae_path, map_location=device))
    sdf_model.eval()

    _, _, test_loader, _ = base_sweep.prepare_datasets(prepared_a, 100)

    rows = read_sweep_rows(sweep_root)
    if args.max_runs and args.max_runs > 0:
        rows = rows[: args.max_runs]

    out_rows = []
    for idx, row in enumerate(rows, 1):
        run_tag = row.get("run_tag") or row.get("Name")
        if not run_tag:
            continue
        run_root = sweep_root / run_tag
        best_val_path = run_root / "checkpoints" / "resume_checkpoint_best_val.pt"
        if not best_val_path.exists():
            print(f"[{idx}/{len(rows)}] missing best-val checkpoint: {best_val_path}", flush=True)
            continue

        config_path = run_root / "ddm_run_config.json"
        config = load_json(config_path) if config_path.exists() else dict(row)
        sampler = sampler2D_a.SpatialSampler_AoA_a_new(
            T=to_int(config.get("T"), 150),
            start_x=model_a.A_NEW_START_X,
            end_x=to_float(config.get("end_x"), 0.0075),
            start_alpha=model_a.A_NEW_START_ALPHA,
            end_alpha=model_a.A_NEW_END_ALPHA,
            device=device,
        )

        wrapper_unet = build_unet_from_config(config, device)
        # Resume checkpoints include RNG/NumPy state, so PyTorch 2.6's default
        # weights_only=True rejects them. These files are produced by our sweep.
        payload = torch.load(best_val_path, map_location=device, weights_only=False)
        wrapper_unet.load_state_dict(payload["model_state_dict"])
        wrapper_unet.eval()

        noise_metrics, generation_metrics = base_sweep.collect_metrics(
            wrapper_unet,
            sampler,
            sdf_model,
            test_loader,
            prepared_a,
            device,
        )

        eval_row = {
            "run_tag": run_tag,
            "checkpoint_kind": "best_val",
            "checkpoint_path": str(best_val_path),
            "best_val_epoch": payload.get("epoch"),
            "final_latent_mse": row.get("latent_mse"),
            "final_sdf_mse": row.get("sdf_mse"),
            "best_val_latent_mse": generation_metrics.get("latent_mse"),
            "best_val_sdf_mse": generation_metrics.get("sdf_mse"),
            "best_val_sdf_mae": generation_metrics.get("sdf_mae"),
            "best_val_aoa_mae": generation_metrics.get("aoa_mae"),
            "best_val_aoa_corr": generation_metrics.get("aoa_corr"),
            "best_val_ddm_test_total_loss": noise_metrics.get("test_total_loss"),
            "best_val_ddm_test_latent_loss": noise_metrics.get("test_latent_noise_loss"),
            "best_val_ddm_test_alpha_loss": noise_metrics.get("test_aoa_noise_loss"),
            "x0_latent_loss_weight": config.get("x0_latent_loss_weight", row.get("x0_latent_loss_weight")),
            "lr": config.get("lr", row.get("lr")),
            "epochs": config.get("epochs", row.get("epochs")),
            "device": device,
        }
        print(
            f"[{idx}/{len(rows)}] {run_tag} "
            f"best_val_latent={eval_row['best_val_latent_mse']} "
            f"best_val_sdf={eval_row['best_val_sdf_mse']}",
            flush=True,
        )
        out_rows.append(eval_row)

        out_dir = base_sweep.ensure_dir(sweep_root / "best_val_eval")
        write_csv(out_rows, out_dir / "best_val_eval_results.csv")
        base_sweep.save_json(out_rows, out_dir / "best_val_eval_results.json")

    if out_rows:
        out_dir = base_sweep.ensure_dir(sweep_root / "best_val_eval")
        ranked_latent = sorted(out_rows, key=lambda r: float(r["best_val_latent_mse"]))
        ranked_sdf = sorted(out_rows, key=lambda r: float(r["best_val_sdf_mse"]))
        base_sweep.save_json(ranked_latent[0], out_dir / "best_by_latent_mse.json")
        base_sweep.save_json(ranked_sdf[0], out_dir / "best_by_sdf_mse.json")
        print("\nBest best-val by latent_mse:", json.dumps(ranked_latent[0], indent=2), flush=True)
        print("\nBest best-val by sdf_mse:", json.dumps(ranked_sdf[0], indent=2), flush=True)


if __name__ == "__main__":
    main()
