from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import torch

try:
    if __package__:
        from . import model, pipeline
        from .aoa_head import train_aoa_head
        from .relabel_dataefficiency_aoa_plots import SELECTED_INDICES, relabel_png
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model
    import pipeline
    from aoa_head import train_aoa_head
    from relabel_dataefficiency_aoa_plots import SELECTED_INDICES, relabel_png


def parse_run_name(name: str) -> tuple[int | None, int]:
    seed_match = re.search(r"_s(\d+)$", name)
    seed = int(seed_match.group(1)) if seed_match else 42
    n_match = re.search(r"_n(\d+)(?:_s\d+)?$", name)
    n_cases = int(n_match.group(1)) if n_match else None
    return n_cases, seed


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_json(obj, path)


def backup_file(path: Path) -> None:
    if path.exists():
        bak = path.with_suffix(path.suffix + ".bak_before_aoa_refresh")
        if not bak.exists():
            shutil.copy2(path, bak)


def subset_train(prepared: dict, n_cases: int | None):
    keys = [
        "init_airfoils_train_np",
        "target_airfoils_train_np",
        "c_train_np",
        "alpha_train_np",
        "alpha_init_train_np",
    ]
    arrays = [prepared[k] for k in keys]
    if n_cases is not None:
        n_keep = max(1, min(int(n_cases), len(arrays[0])))
        arrays = [a[:n_keep] for a in arrays]
    return arrays


def load_ae(device: str):
    model.LOADING_AE = True
    model.DEVICE = device
    ae = model.build_ae()
    dummy = np.zeros((1, 2, 192), dtype=np.float32)
    ae, _, _ = model.train_or_load_ae(ae, dummy, dummy, device)
    return ae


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
    mapping = {
        "final_aoa_mae": "aoa_mae",
        "final_aoa_rmse": "aoa_rmse",
        "final_aoa_bias": "aoa_bias",
        "final_aoa_true_mean": "aoa_true_mean",
        "final_aoa_true_std": "aoa_true_std",
        "final_aoa_pred_mean": "aoa_pred_mean",
        "final_aoa_pred_std": "aoa_pred_std",
        "final_aoa_corr": "aoa_corr",
        "final_n_test_pairs": "aoa_n_cases",
    }
    for src, dst in mapping.items():
        if src in aoa_metrics:
            gm[dst] = aoa_metrics[src]
    gm["aoa_mode"] = "diffusion"
    gm["aoa_target"] = "alpha_final"
    gm["aoa_feature_set"] = "z_init_conditions_alpha_init"
    gm["aoa_note"] = (
        "AoA from separate scalar diffusion head: directly samples alpha_final from "
        "z_init + conditions + alpha_init; geometry DDM uses DDM_WEIGHTS=(1,0), "
        "so AoA loss does not train geometry."
    )

    save_json(summary, raw_path)
    save_json(model.format_metrics_for_readability(summary), readable_path)


def update_true_vs_generated_plot(run_dir: Path, prepared: dict, pred_final: np.ndarray, backup: bool) -> None:
    src_png = run_dir / "plots" / "bezier_test" / "true_vs_generated_bezier_airfoils_a_new.png"
    if not src_png.exists():
        print(f"[aoa-refresh-a] skip missing true_vs_generated plot: {src_png}")
        return

    pred_path = run_dir / "metrics" / "csv" / "aoa_final_predictions_for_plot.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    alpha_true = np.asarray(prepared["alpha_test_np"], dtype=np.float32).reshape(-1)
    case_nums = np.asarray(prepared["case_nums_test_np"]).reshape(-1)
    with pred_path.open("w", encoding="utf-8") as f:
        f.write("sample_index,case_num,aoa_true,aoa_gen_pred\n")
        for idx in range(len(pred_final)):
            f.write(f"{idx},{int(case_nums[idx])},{float(alpha_true[idx])},{float(pred_final[idx])}\n")

    backup = bool(backup)
    if backup:
        bak = src_png.with_suffix(".png.bak_fixed_aoa_labels")
        legacy_backup = src_png.with_suffix(".png.bak_fixed_alpha_labels")
        if legacy_backup.exists():
            clean_src_png = legacy_backup
        elif bak.exists():
            clean_src_png = bak
        else:
            shutil.copy2(src_png, bak)
            clean_src_png = bak
    else:
        clean_src_png = src_png
    relabel_png(clean_src_png, src_png, alpha_true, pred_final)
    print(f"[aoa-refresh-a] overwrote plot labels -> {src_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs_root", type=Path, default=Path(__file__).resolve().parent.parent / "dataefficiency" / "outputs")
    ap.add_argument("--pattern", default="model_a_newAE_kopie_new_n*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--backup", action="store_true")
    ap.add_argument("--save_head", action="store_true", help="Overwrite run_dir/aoa_head.pt with the refreshed final-AoA head.")
    ap.add_argument("--relabel_plot", action="store_true", help="Overwrite true_vs_generated AoA labels with refreshed final-AoA predictions.")
    args = ap.parse_args()

    model.DATA_DIR = str(pipeline.data_dir_a)
    prepared = pipeline.prepare_data_a()
    ae = load_ae(args.device)

    run_dirs = [p for p in sorted(args.outputs_root.glob(args.pattern)) if p.is_dir()]
    print(f"[aoa-refresh-a] found {len(run_dirs)} run dirs")
    for run_dir in run_dirs:
        n_cases, seed = parse_run_name(run_dir.name)
        print(f"\n[aoa-refresh-a] run={run_dir.name} n={n_cases} seed={seed}")
        model.set_seed(seed)
        torch.manual_seed(seed)
        init_train, target_train, c_train, alpha_train, alpha_init_train = subset_train(prepared, n_cases)
        z_train = model.encode_airfoils(ae, init_train, device=args.device)
        z_val = model.encode_airfoils(ae, prepared["init_airfoils_val_np"], device=args.device)
        z_test = model.encode_airfoils(ae, prepared["init_airfoils_test_np"], device=args.device)
        ckpt, metrics = train_aoa_head(
            z_train=z_train,
            c_train=c_train,
            alpha_init_train=alpha_init_train,
            alpha_final_train=alpha_train,
            z_val=z_val,
            c_val=prepared["c_val_np"],
            alpha_init_val=prepared["alpha_init_val_np"],
            alpha_final_val=prepared["alpha_val_np"],
            z_test=z_test,
            c_test=prepared["c_test_np"],
            alpha_init_test=prepared["alpha_init_test_np"],
            alpha_final_test=prepared["alpha_test_np"],
            device=args.device,
            epochs=args.epochs,
            seed=seed,
        )
        if args.save_head:
            head_path = run_dir / "aoa_head.pt"
            if args.backup:
                backup_file(head_path)
            torch.save(ckpt, head_path)
        update_metrics(run_dir, metrics, backup=args.backup)
        if args.relabel_plot:
            pred_final = np.asarray(ckpt["test_pred_final"], dtype=np.float32).reshape(-1)
            update_true_vs_generated_plot(run_dir, prepared, pred_final, backup=args.backup)
        print(
            f"[aoa-refresh-a] wrote metrics: final alpha mae={metrics['final_aoa_mae']:.3f} "
            f"rmse={metrics['final_aoa_rmse']:.3f} corr={metrics['final_aoa_corr']:.3f}"
        )


if __name__ == "__main__":
    main()
