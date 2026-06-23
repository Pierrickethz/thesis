from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

try:
    if __package__:
        from . import model
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import model


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def backup_file(path: Path) -> None:
    if path.exists():
        bak = path.with_suffix(path.suffix + ".bak_before_tail_refresh")
        if not bak.exists():
            shutil.copy2(path, bak)


def insert_after(mapping: dict, after_key: str, new_key: str, new_value) -> dict:
    updated = {}
    inserted = False
    for key, value in mapping.items():
        updated[key] = value
        if key == after_key:
            updated[new_key] = new_value
            inserted = True
    if not inserted:
        updated[new_key] = new_value
    return updated


def compute_tip_tail_l2_from_diag(diag_path: Path) -> tuple[float, float, int]:
    diag = np.load(diag_path)
    gen_xy_np = np.asarray(diag["xy_pred_final"], dtype=np.float32)
    target_xy_np = np.asarray(diag["xy_true_final"], dtype=np.float32)
    if gen_xy_np.shape != target_xy_np.shape:
        raise ValueError(f"shape mismatch in {diag_path}: {gen_xy_np.shape} vs {target_xy_np.shape}")

    tip_l2_vals = []
    tail_l2_vals = []
    for gen_xy_i, target_xy_i in zip(gen_xy_np, target_xy_np):
        gen_xy_r = model.renorm_airfoil(gen_xy_i)
        target_xy_r = model.renorm_airfoil(target_xy_i)
        if (
            gen_xy_r is None
            or target_xy_r is None
            or np.asarray(gen_xy_r).ndim != 2
            or np.asarray(target_xy_r).ndim != 2
            or np.asarray(gen_xy_r).shape != np.asarray(target_xy_r).shape
            or not np.all(np.isfinite(gen_xy_r))
            or not np.all(np.isfinite(target_xy_r))
        ):
            continue
        gen_xy_r = np.asarray(gen_xy_r, dtype=np.float32)
        target_xy_r = np.asarray(target_xy_r, dtype=np.float32)
        tip_l2_vals.append(model.contour_extreme_x_error_l2(gen_xy_r, target_xy_r, "tip"))
        tail_l2_vals.append(model.contour_extreme_x_error_l2(gen_xy_r, target_xy_r, "tail"))

    if not tail_l2_vals:
        raise RuntimeError(f"no valid airfoils in {diag_path}")
    tip_error_l2 = float(np.nanmean(np.asarray(tip_l2_vals, dtype=np.float32)))
    tail_error_l2 = float(np.nanmean(np.asarray(tail_l2_vals, dtype=np.float32)))
    return tip_error_l2, tail_error_l2, len(tail_l2_vals)


def update_run(run_dir: Path, backup: bool, check_tip: bool) -> None:
    diag_path = run_dir / "diag_predictions_a.npz"
    raw_path = run_dir / "metrics" / "metrics_summary.json"
    readable_path = run_dir / "metrics" / "metrics_summary_readable.json"
    if not diag_path.exists():
        print(f"[tail-refresh-a] skip missing diag_predictions_a.npz: {run_dir}")
        return
    if not raw_path.exists():
        print(f"[tail-refresh-a] skip missing metrics_summary.json: {run_dir}")
        return

    tip_error_l2, tail_error_l2, n_valid = compute_tip_tail_l2_from_diag(diag_path)
    summary = load_json(raw_path)
    gm = summary.setdefault("DDM", {}).setdefault("generation_metrics", {})

    old_tip = gm.get("tip_error_l2")
    if check_tip and old_tip is not None and np.isfinite(float(old_tip)):
        delta = abs(float(old_tip) - tip_error_l2)
        if delta > 5e-7:
            print(
                f"[tail-refresh-a] warning tip mismatch run={run_dir.name}: "
                f"json={float(old_tip):.9g} diag={tip_error_l2:.9g} delta={delta:.3g}"
            )

    gm = insert_after(gm, "tip_error_l2", "tail_error_l2", tail_error_l2)
    summary["DDM"]["generation_metrics"] = gm

    if backup:
        backup_file(raw_path)
        backup_file(readable_path)
    model.save_json(summary, raw_path)
    model.save_json(model.format_metrics_for_readability(summary), readable_path)
    print(
        f"[tail-refresh-a] updated {run_dir.name}: "
        f"tail_error_l2={tail_error_l2:.9g} tip_check={tip_error_l2:.9g} n={n_valid}"
    )


def main() -> None:
    base = Path(__file__).resolve().parent.parent / "dataefficiency"
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--outputs_root",
        type=Path,
        action="append",
        default=None,
        help="Run root to update. Can be passed multiple times.",
    )
    ap.add_argument("--pattern", default="model_a_newAE_kopie_new_n*")
    ap.add_argument("--backup", action="store_true")
    ap.add_argument("--no_check_tip", action="store_true")
    args = ap.parse_args()

    outputs_roots = args.outputs_root or [base / "outputs_new", base / "outputs"]
    total = 0
    for outputs_root in outputs_roots:
        if not outputs_root.exists():
            print(f"[tail-refresh-a] skip missing outputs root: {outputs_root}")
            continue
        run_dirs = [p for p in sorted(outputs_root.glob(args.pattern)) if p.is_dir()]
        print(f"[tail-refresh-a] root={outputs_root} found={len(run_dirs)}")
        for run_dir in run_dirs:
            update_run(run_dir, backup=args.backup, check_tip=not args.no_check_tip)
            total += 1
    print(f"[tail-refresh-a] done scanned_runs={total}")


if __name__ == "__main__":
    main()
