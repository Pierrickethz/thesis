from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def backup_file(path: Path, suffix: str) -> None:
    if path.exists():
        bak = path.with_suffix(path.suffix + suffix)
        if not bak.exists():
            shutil.copy2(path, bak)


def readabilify(value: Any, thresh: float = 1e-3) -> Any:
    if isinstance(value, dict):
        return {k: readabilify(v, thresh) for k, v in value.items()}
    if isinstance(value, list):
        return [readabilify(v, thresh) for v in value]
    if isinstance(value, float):
        if value != value or value == 0.0:
            return value
        return f"{value:.6e}" if abs(value) < thresh else value
    return value


def insert_after(mapping: dict[str, Any], after_key: str, new_items: dict[str, Any]) -> dict[str, Any]:
    updated: dict[str, Any] = {}
    inserted = False
    for key, value in mapping.items():
        if key not in new_items:
            updated[key] = value
        if key == after_key:
            updated.update(new_items)
            inserted = True
    if not inserted:
        updated.update(new_items)
    return updated


def rollout_candidates(run_dir: Path, clip: float) -> list[Path]:
    clip_str = str(float(clip))
    return [
        run_dir / "diag_pipeline" / "rollout" / f"rollout_eval_clip{clip_str}.json",
        run_dir / "plots" / f"rollout_eval_clip{clip_str}.json",
    ]


def find_rollout(run_dir: Path, clip: float) -> tuple[dict[str, Any] | None, Path | None]:
    for path in rollout_candidates(run_dir, clip):
        if path.exists():
            return load_json(path), path
    return None, None


def rollout_additions(rollout: dict[str, Any], rollout_path: Path, run_dir: Path, clip: float) -> dict[str, Any]:
    key_clip = str(clip).replace(".", "_")
    return {
        f"rollout_clip_{key_clip}_xy_mse": rollout.get("rollout_final_xy_mse_mean"),
        f"rollout_clip_{key_clip}_xy_mse_median": rollout.get("rollout_final_xy_mse_median"),
        f"rollout_clip_{key_clip}_n_cases": rollout.get("n_cases"),
        f"rollout_clip_{key_clip}_source": str(rollout_path.relative_to(run_dir)),
    }


def update_summary_file(
    summary_path: Path,
    additions: dict[str, Any],
    backup: bool,
    readable: bool,
) -> bool:
    if not summary_path.exists():
        return False
    summary = load_json(summary_path)
    ddm = summary.setdefault("DDM", {})
    if not isinstance(ddm, dict):
        raise ValueError(f"DDM is not a dictionary in {summary_path}")
    gm = ddm.setdefault("generation_metrics", {})
    if not isinstance(gm, dict):
        raise ValueError(f"DDM.generation_metrics is not a dictionary in {summary_path}")

    values = readabilify(additions) if readable else additions
    ddm["generation_metrics"] = insert_after(gm, "xy_mse", values)
    summary["DDM"] = ddm

    if backup:
        backup_file(summary_path, ".bak_before_clip0_rollout_refresh")
    save_json(summary, summary_path)
    return True


def update_run(run_dir: Path, clip: float, backup: bool, summary_files: list[str]) -> None:
    rollout, rollout_path = find_rollout(run_dir, clip)
    if rollout is None or rollout_path is None:
        tried = ", ".join(str(p.relative_to(run_dir)) for p in rollout_candidates(run_dir, clip))
        print(f"[rollout-refresh-step5] skip missing clip={clip:g} rollout: {run_dir.name} tried={tried}")
        return

    additions = rollout_additions(rollout, rollout_path, run_dir, clip)
    updated_files = []
    for summary_name in summary_files:
        summary_path = run_dir / "metrics" / summary_name
        readable = summary_name.endswith("_readable.json")
        if update_summary_file(summary_path, additions, backup=backup, readable=readable):
            updated_files.append(summary_name)

    if not updated_files:
        print(f"[rollout-refresh-step5] skip missing summaries: {run_dir.name}")
        return

    print(
        f"[rollout-refresh-step5] updated {run_dir.name}: "
        f"clip={clip:g} xy_mse={rollout.get('rollout_final_xy_mse_mean'):.9g} "
        f"source={rollout_path.relative_to(run_dir)} files={','.join(updated_files)}"
    )


def main() -> None:
    base = Path(__file__).resolve().parent.parent / "dataefficiency"
    ap = argparse.ArgumentParser(
        description="Copy Step5 rollout_eval_clip*.json metrics into dataefficiency metrics summaries."
    )
    ap.add_argument(
        "--outputs_root",
        type=Path,
        action="append",
        default=None,
        help="Run root to update. Can be passed multiple times.",
    )
    ap.add_argument(
        "--pattern",
        default="gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*",
    )
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--backup", action="store_true")
    ap.add_argument(
        "--summary_file",
        action="append",
        default=None,
        help="Summary filename under metrics/. Can be passed multiple times.",
    )
    args = ap.parse_args()

    outputs_roots = args.outputs_root or [base / "outputs_new", base / "outputs"]
    summary_files = args.summary_file or ["metrics_summary_readable.json", "metrics_summary.json"]

    total = 0
    for outputs_root in outputs_roots:
        if not outputs_root.exists():
            print(f"[rollout-refresh-step5] skip missing outputs root: {outputs_root}")
            continue
        run_dirs = [p for p in sorted(outputs_root.glob(args.pattern)) if p.is_dir()]
        print(f"[rollout-refresh-step5] root={outputs_root} found={len(run_dirs)}")
        for run_dir in run_dirs:
            update_run(run_dir, clip=args.clip, backup=args.backup, summary_files=summary_files)
            total += 1
    print(f"[rollout-refresh-step5] done scanned_runs={total}")


if __name__ == "__main__":
    main()
