from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_json_if_exists(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def readabilify(obj, thresh=1e-3):
    if isinstance(obj, dict):
        return {k: readabilify(v, thresh) for k, v in obj.items()}
    if isinstance(obj, list):
        return [readabilify(v, thresh) for v in obj]
    if isinstance(obj, float):
        if obj != obj or obj == 0.0:
            return obj
        return f"{obj:.6e}" if abs(obj) < thresh else obj
    return obj


def _insert_after_key(mapping: dict, after_key: str, new_items: dict) -> dict:
    out = {}
    inserted = False
    for key, value in mapping.items():
        out[key] = value
        if key == after_key:
            out.update(new_items)
            inserted = True
    if not inserted:
        out.update(new_items)
    return out


def attach_rollout_metrics(metrics_summary: dict, run_dir: Path, clip: float = 0.075) -> tuple[dict, bool]:
    clip_str = str(float(clip))
    candidates = [
        run_dir / "diag_pipeline" / "rollout" / f"rollout_eval_clip{clip_str}.json",
        run_dir / "plots" / f"rollout_eval_clip{clip_str}.json",
    ]
    rollout = None
    rollout_path = None
    for path in candidates:
        rollout = _load_json_if_exists(path)
        if rollout is not None:
            rollout_path = path
            break
    if rollout is None:
        return metrics_summary, False

    ddm = metrics_summary.get("DDM", {})
    gen = ddm.get("generation_metrics", {})
    if not isinstance(gen, dict):
        return metrics_summary, False

    key_clip = str(clip).replace(".", "_")
    additions = {
        f"rollout_clip_{key_clip}_xy_mse": rollout.get("rollout_final_xy_mse_mean"),
        f"rollout_clip_{key_clip}_xy_mse_median": rollout.get("rollout_final_xy_mse_median"),
        f"rollout_clip_{key_clip}_n_cases": rollout.get("n_cases"),
        f"rollout_clip_{key_clip}_source": str(rollout_path.relative_to(run_dir)),
    }
    ddm["generation_metrics"] = _insert_after_key(gen, "xy_mse", additions)
    metrics_summary["DDM"] = ddm
    return metrics_summary, True


def refresh_run(run_dir: Path, clip: float) -> tuple[bool, bool]:
    metrics_path = run_dir / "metrics" / "metrics_summary.json"
    readable_path = run_dir / "metrics" / "metrics_summary_readable.json"
    summary = _load_json_if_exists(metrics_path)
    if summary is None:
        return False, False
    updated, had_rollout = attach_rollout_metrics(summary, run_dir, clip=clip)
    save_json(updated, metrics_path)
    save_json(readabilify(updated), readable_path)
    return True, had_rollout


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy clipped rollout diagnostics into metrics_summary(.readable).json for finished Step5 runs."
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Step5 outputs directory.",
    )
    parser.add_argument(
        "--pattern",
        default="gradient_ddpm_cp128_x0_progress_logmag_bwd2grad_wavy_dir150_early075_n*",
        help="Run directory glob under --outputs.",
    )
    parser.add_argument("--clip", type=float, default=0.075)
    args = parser.parse_args()

    n_ok = 0
    n_seen = 0
    for run_dir in sorted(p for p in args.outputs.glob(args.pattern) if p.is_dir()):
        n_seen += 1
        ok, had_rollout = refresh_run(run_dir, args.clip)
        if ok and had_rollout:
            status = "updated with rollout"
        elif ok:
            status = "updated, rollout missing"
        else:
            status = "missing metrics"
        print(f"[refresh-rollout] {status}: {run_dir}")
        n_ok += int(ok)
    print(f"[refresh-rollout] updated {n_ok}/{n_seen} runs")


if __name__ == "__main__":
    main()
