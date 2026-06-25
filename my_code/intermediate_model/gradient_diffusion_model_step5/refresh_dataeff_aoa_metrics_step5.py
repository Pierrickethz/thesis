from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch

from gradient_diffusion_model.aoa import train_aoa_head
from gradient_diffusion_model.config import config_from_checkpoint_dict
from gradient_diffusion_model.dataset import load_raw_splits
from gradient_diffusion_model.metrics import readabilify, save_json
from gradient_diffusion_model.train import load_ae, prepare_split, subset_train_cases
from gradient_diffusion_model.utils import pick_device


AOA_KEYS = (
    "aoa_mae",
    "aoa_rmse",
    "aoa_bias",
    "aoa_true_mean",
    "aoa_true_std",
    "aoa_pred_mean",
    "aoa_pred_std",
    "aoa_corr",
    "aoa_n_cases",
    "aoa_one_step_mae",
    "aoa_one_step_rmse",
    "aoa_one_step_bias",
    "aoa_one_step_corr",
    "aoa_n_pairs",
    "aoa_basis",
)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def backup_file(path: Path) -> None:
    if path.exists():
        bak = path.with_suffix(path.suffix + ".bak_before_aoa_refresh")
        if not bak.exists():
            shutil.copy2(path, bak)


def update_metrics(run_dir: Path, aoa_metrics: dict, backup: bool) -> None:
    metrics_dir = run_dir / "metrics"
    raw_path = metrics_dir / "metrics_summary.json"
    readable_path = metrics_dir / "metrics_summary_readable.json"
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)
    if backup:
        backup_file(raw_path)
        backup_file(readable_path)

    summary = load_json(raw_path)
    gm = summary.setdefault("DDM", {}).setdefault("generation_metrics", {})
    for key in AOA_KEYS:
        if key in aoa_metrics:
            gm[key] = aoa_metrics[key]
    gm["aoa_mode"] = aoa_metrics.get("mode", "diffusion")
    gm["aoa_target"] = aoa_metrics.get(
        "target",
        "5-step delta_alpha = alpha_next - alpha_current; final AoA from rollout accumulation",
    )
    gm["aoa_note"] = aoa_metrics.get("note", aoa_metrics.get("aoa_basis", ""))

    save_json(summary, raw_path)
    save_json(readabilify(summary), readable_path)


def infer_n_seed(run_name: str) -> tuple[int | None, int]:
    seed_match = re.search(r"_s(\d+)$", run_name)
    seed = int(seed_match.group(1)) if seed_match else 42
    n_match = re.search(r"_n(\d+)(?:_s\d+)?$", run_name)
    n_cases = int(n_match.group(1)) if n_match else None
    return n_cases, seed


def refresh_run(
    run_dir: Path,
    device,
    epochs: int,
    backup: bool,
    save_head: bool,
    data_dir: Path | None = None,
    ae_checkpoint: Path | None = None,
) -> None:
    checkpoint = run_dir / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = config_from_checkpoint_dict(ckpt.get("config", {}))
    cfg.output_dir = str(run_dir)
    cfg.device = str(device)
    if data_dir is not None:
        cfg.data_dir = str(data_dir)
    if ae_checkpoint is not None:
        cfg.ae_checkpoint = str(ae_checkpoint)
    if int(getattr(cfg, "step", 1)) != 5:
        print(f"[aoa-refresh-step5] WARNING: checkpoint cfg.step={cfg.step}; forcing step=5 for Step5 AoA refresh")
        cfg.step = 5
    n_cases, seed = infer_n_seed(run_dir.name)
    cfg.seed = seed
    if n_cases is not None:
        cfg.n_train_cases = n_cases

    ae = load_ae(cfg, device)
    (df_tr, af_tr), (df_va, af_va), (df_te, af_te) = load_raw_splits(cfg.data_dir)
    df_tr, af_tr = subset_train_cases(df_tr, af_tr, cfg.n_train_cases, cfg.data_fraction)
    train_pairs = prepare_split(df_tr, af_tr, ae, cfg, device)
    val_pairs = prepare_split(df_va, af_va, ae, cfg, device)
    test_pairs = prepare_split(df_te, af_te, ae, cfg, device)

    aoa_ckpt, aoa_metrics = train_aoa_head(
        train_pairs,
        val_pairs,
        test_pairs,
        device,
        epochs=epochs,
        seed=seed,
        verbose=True,
    )
    if save_head:
        head_path = run_dir / "aoa_head.pt"
        if backup:
            backup_file(head_path)
        torch.save(aoa_ckpt, head_path)
    update_metrics(run_dir, aoa_metrics, backup=backup)
    print(
        f"[aoa-refresh-step5] wrote metrics: one-step delta mae={aoa_metrics['aoa_one_step_mae']:.3f} "
        f"-> rollout final mae={aoa_metrics['aoa_mae']:.3f} corr={aoa_metrics['aoa_corr']:.3f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_root", type=Path, default=Path(__file__).resolve().parent.parent / "dataefficiency" / "outputs")
    ap.add_argument("--pattern", default="gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--data_dir", type=Path, default=None, help="Override data_dir stored in each checkpoint.")
    ap.add_argument("--ae_checkpoint", type=Path, default=None, help="Override AE checkpoint path stored in each checkpoint.")
    ap.add_argument("--backup", action="store_true")
    ap.add_argument("--save_head", action="store_true", help="Overwrite run_dir/aoa_head.pt with the refreshed delta-AoA head.")
    args = ap.parse_args()

    device = pick_device(args.device)
    run_dirs = [p for p in sorted(args.outputs_root.glob(args.pattern)) if p.is_dir()]
    print(f"[aoa-refresh-step5] found {len(run_dirs)} run dirs")
    for run_dir in run_dirs:
        print(f"\n[aoa-refresh-step5] run={run_dir}")
        refresh_run(
            run_dir,
            device,
            epochs=args.epochs,
            backup=args.backup,
            save_head=args.save_head,
            data_dir=args.data_dir,
            ae_checkpoint=args.ae_checkpoint,
        )


if __name__ == "__main__":
    main()
