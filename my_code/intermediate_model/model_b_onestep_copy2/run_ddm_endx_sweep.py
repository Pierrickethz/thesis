from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


LOCAL_ROOT = Path(__file__).resolve().parent
METRICS_DIR = LOCAL_ROOT / "outputs" / "frac100" / "metrics"
SWEEP_DIR = METRICS_DIR / "ddm_endx_sweep"


def _endx_tag(value: float) -> str:
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return "lowendx" + text.replace(".", "")


def _extract_row(end_x: float, run_tag: str, summary: dict) -> dict:
    ddm = summary.get("DDM", {})
    generation = ddm.get("generation_metrics", {})
    sampler = ddm.get("sampler", {})
    rollout_sweep = ddm.get("rollout_sampler_sweep", {})
    rows_by_sampler = rollout_sweep.get("rows_by_sampler", {}) if isinstance(rollout_sweep, dict) else {}
    terminal = rows_by_sampler.get("terminal_x0_deltaAoA_g1.00", {})
    ddim = rows_by_sampler.get("ddim_5_deltaAoA", {})

    return {
        "run_tag": run_tag,
        "end_x": float(end_x),
        "matched_terminal_prior": os.environ.get("MODEL_B_MATCH_TERMINAL_PRIOR", "1"),
        "generation_mode": generation.get("geometry_sampling_mode"),
        "generation_xy_rmse": generation.get("xy_rmse"),
        "generation_close_xy": generation.get("xy_closer_frac_raw_data"),
        "generation_latent_mse": generation.get("latent_mse"),
        "generation_close_z": generation.get("latent_closer_frac"),
        "generation_aoa_mae": generation.get("aoa_mae"),
        "terminal_xy_rmse": terminal.get("xy_rmse"),
        "terminal_close_xy": terminal.get("xy_closer_frac_raw_data"),
        "terminal_latent_mse": terminal.get("latent_mse"),
        "terminal_close_z": terminal.get("latent_closer_frac"),
        "terminal_aoa_mae": terminal.get("aoa_mae"),
        "ddim5_xy_rmse": ddim.get("xy_rmse"),
        "ddim5_close_xy": ddim.get("xy_closer_frac_raw_data"),
        "ddim5_latent_mse": ddim.get("latent_mse"),
        "ddim5_close_z": ddim.get("latent_closer_frac"),
        "ddim5_aoa_mae": ddim.get("aoa_mae"),
        "sampler_end_x": sampler.get("end_x"),
        "summary_json": str(SWEEP_DIR / run_tag / "metrics_summary.json"),
    }


def _write_outputs(rows: list[dict]) -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    json_path = SWEEP_DIR / "ddm_endx_sweep.json"
    csv_path = SWEEP_DIR / "ddm_endx_sweep.csv"
    md_path = SWEEP_DIR / "ddm_endx_sweep.md"

    json_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        "# DDM end_x Sweep",
        "",
        "| run | end_x | gen_xy | gen_close_z | gen_aoa | terminal_xy | terminal_close_z | ddim5_xy | ddim5_close_z | ddim5_aoa |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        def fmt(value, digits=4):
            return "n/a" if value is None else f"{float(value):.{digits}f}"

        lines.append(
            "| "
            f"{row['run_tag']} | {row['end_x']:.4f} | "
            f"{fmt(row['generation_xy_rmse'])} | {fmt(row['generation_close_z'], 2)} | {fmt(row['generation_aoa_mae'])} | "
            f"{fmt(row['terminal_xy_rmse'])} | {fmt(row['terminal_close_z'], 2)} | "
            f"{fmt(row['ddim5_xy_rmse'])} | {fmt(row['ddim5_close_z'], 2)} | {fmt(row['ddim5_aoa_mae'])} |"
        )
    lines.extend(["", f"CSV: `{csv_path}`", f"JSON: `{json_path}`"])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate matched-prior DDM end_x schedule ablations.")
    parser.add_argument("--end-x", nargs="+", type=float, default=[0.003, 0.002])
    parser.add_argument("--load-ddm", action="store_true", help="Load existing checkpoints instead of training from scratch.")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    rows: list[dict] = []
    for end_x in args.end_x:
        run_tag = _endx_tag(end_x)
        run_dir = SWEEP_DIR / run_tag
        run_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            {
                "MODEL_B_LOAD_DDM": "1" if args.load_ddm else "0",
                "MODEL_B_DDM_END_X": f"{float(end_x):.8g}",
                "MODEL_B_MATCH_TERMINAL_PRIOR": "1",
                "MODEL_B_RUN_VARIANT_TAG": run_tag,
                "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE": "ddim_x0",
                "MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS": "5",
            }
        )
        print(f"\n=== DDM end_x sweep: {run_tag} (end_x={end_x:g}, load_ddm={args.load_ddm}) ===", flush=True)
        subprocess.run([args.python, str(LOCAL_ROOT / "run_pipeline.py")], cwd=str(LOCAL_ROOT), env=env, check=True)

        summary_path = METRICS_DIR / "metrics_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Expected metrics summary after run: {summary_path}")
        copied_summary_path = run_dir / "metrics_summary.json"
        shutil.copy2(summary_path, copied_summary_path)
        summary = json.loads(copied_summary_path.read_text(encoding="utf-8"))
        rows.append(_extract_row(end_x=end_x, run_tag=run_tag, summary=summary))
        _write_outputs(rows)

    print(f"\nSweep summary: {SWEEP_DIR / 'ddm_endx_sweep.md'}")


if __name__ == "__main__":
    main()
