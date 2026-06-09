#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


LOCAL_ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = LOCAL_ROOT / "checkpoint_ddm"
OUTPUT_ROOT = LOCAL_ROOT / "outputs" / "lastsweep"
DEFAULT_CSV = Path("/Users/pierrickdeboer/Downloads/wandb_export_2026-06-09T23_13_37.243+02_00.csv")
VISUALLYBEST_STEM = (
    "cashen_progress_area_dynamic_deployable_current_noprog_nostepcond_"
    "snrmin0.05_snrmax5.00_condfilm__h7de564196aa9__rm0.05_rawshrink0.010thr0.50_"
    "preg0.15-0.25d1.0de0e00df0.05rlm2e-02tl25e-02_aoadeltax0_isw2-1-1-1"
)
FALLBACK_TOP_CSV_RUNS = [
    {
        "run_id": "o7nyhz7h",
        "Name": "chocolate-sweep-9",
        "seed": "57",
        "xy_rmse_rollout": "0.007451669369299994",
        "xy_mse_rollout": "0.00005552737638936378",
        "alpha_next_loss_weight": "0.1",
        "aoa_zero_norm_weight": "0.05",
        "direction_loss_weight": "1.5",
        "isw_phase_weights": "1.5,1,1,1",
        "late_step_l1_shrink_weight": "0",
        "log_mag_loss_weight": "0.015",
        "progress_norm_bins": "0",
        "progress_reg_enabled": "false",
        "progress_reg_raw_logmag_weight": "0.04",
        "progress_reg_tiny_l2_weight": "0.025",
        "pure_terminal_fraction": "0.025",
        "rollout_delta_clip": "0.1",
        "sampler_end_alpha": "0.00035",
        "sampler_end_x": "0.003",
    },
    {
        "run_id": "ww0uiz6c",
        "Name": "dutiful-sweep-16",
        "seed": "42",
        "xy_rmse_rollout": "0.007469538152935343",
        "xy_mse_rollout": "0.000055794000218156725",
        "alpha_next_loss_weight": "0.2",
        "aoa_zero_norm_weight": "0",
        "direction_loss_weight": "2",
        "isw_phase_weights": "1,1,1.5,2",
        "late_step_l1_shrink_weight": "0.05",
        "log_mag_loss_weight": "0.0025",
        "progress_norm_bins": "8",
        "progress_reg_enabled": "false",
        "progress_reg_raw_logmag_weight": "0.01",
        "progress_reg_tiny_l2_weight": "0",
        "pure_terminal_fraction": "0.1",
        "rollout_delta_clip": "0.05",
        "sampler_end_alpha": "0.00023",
        "sampler_end_x": "0.003",
    },
    {
        "run_id": "uwjnowxa",
        "Name": "smart-sweep-24",
        "seed": "11",
        "xy_rmse_rollout": "0.007576135468767355",
        "xy_mse_rollout": "0.00005739782864111475",
        "alpha_next_loss_weight": "0.3",
        "aoa_zero_norm_weight": "0",
        "direction_loss_weight": "1.5",
        "isw_phase_weights": "2,1,1,1",
        "late_step_l1_shrink_weight": "0",
        "log_mag_loss_weight": "0.01",
        "progress_norm_bins": "0",
        "progress_reg_enabled": "false",
        "progress_reg_raw_logmag_weight": "0",
        "progress_reg_tiny_l2_weight": "0.025",
        "pure_terminal_fraction": "0.1",
        "rollout_delta_clip": "0.075",
        "sampler_end_alpha": "0.00035",
        "sampler_end_x": "0.0015",
    },
]


@dataclass(frozen=True)
class Candidate:
    label: str
    stem: str
    seed: int
    csv_name: str
    csv_rmse: float | None
    csv_mse: float | None
    config: dict[str, str]


def _safe_float(value: str | None) -> float | None:
    try:
        if value is None or value == "":
            return None
        out = float(value)
        return out if math.isfinite(out) else None
    except ValueError:
        return None


def _safe_int(value: str | None, default: int = 42) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except ValueError:
        return default


def _run_id_from_output_dir(output_dir: str) -> str:
    match = re.search(r"/([^/]+)_seed\d+/?$", output_dir or "")
    return match.group(1) if match else ""


def _stem_from_state_path(path: Path) -> str:
    name = path.name
    prefix = "ddm_model_b_"
    suffix = "_unet_state_dict.pt"
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"not a model_b state checkpoint: {path}")
    return name[len(prefix) : -len(suffix)]


def _checkpoint_pair_exists(stem: str) -> bool:
    return (
        (CHECKPOINT_DIR / f"ddm_model_b_{stem}_unet_state_dict.pt").exists()
        and (CHECKPOINT_DIR / f"ddm_model_b_{stem}_stats.pt").exists()
    )


def _checkpoint_stem_for_run_id(run_id: str) -> str | None:
    if not run_id:
        return None
    matches = sorted(CHECKPOINT_DIR.glob(f"ddm_model_b_*{run_id}*_unet_state_dict.pt"))
    if not matches:
        return None
    stem = _stem_from_state_path(matches[0])
    return stem if _checkpoint_pair_exists(stem) else None


def load_top_csv_candidates(csv_path: Path, limit: int = 3) -> list[Candidate]:
    rows: list[tuple[float, dict[str, str], str, str]] = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            csv_rows = list(csv.DictReader(handle))
    else:
        print(f"[lasttest] CSV not found at {csv_path}; using embedded fallback top runs.")
        csv_rows = FALLBACK_TOP_CSV_RUNS

    for row in csv_rows:
        if "run_id" in row:
            run_id = row["run_id"]
            rmse = _safe_float(row.get("xy_rmse_rollout"))
            if rmse is None or rmse >= 9:
                continue
        else:
            rmse = _safe_float(row.get("xy_rmse_rollout"))
            if row.get("State") != "finished" or rmse is None or rmse >= 9:
                continue
            run_id = _run_id_from_output_dir(row.get("output_dir", ""))
        stem = _checkpoint_stem_for_run_id(run_id)
        if stem is None:
            continue
        rows.append((rmse, row, run_id, stem))

    rows.sort(key=lambda item: item[0])
    candidates: list[Candidate] = []
    for rank, (rmse, row, run_id, stem) in enumerate(rows[:limit], start=1):
        config = {
            key: row[key]
            for key in (
                "alpha_next_loss_weight",
                "aoa_zero_norm_weight",
                "direction_loss_weight",
                "isw_phase_weights",
                "late_step_l1_shrink_weight",
                "log_mag_loss_weight",
                "progress_norm_bins",
                "progress_reg_enabled",
                "progress_reg_raw_logmag_weight",
                "progress_reg_tiny_l2_weight",
                "pure_terminal_fraction",
                "rollout_delta_clip",
                "sampler_end_alpha",
                "sampler_end_x",
            )
            if row.get(key) not in (None, "")
        }
        candidates.append(
            Candidate(
                label=f"top{rank}_{run_id}",
                stem=stem,
                seed=_safe_int(row.get("seed"), 42),
                csv_name=row.get("Name", ""),
                csv_rmse=rmse,
                csv_mse=_safe_float(row.get("xy_mse_rollout")),
                config=config,
            )
        )
    return candidates


def visuallybest_candidate() -> Candidate:
    if not _checkpoint_pair_exists(VISUALLYBEST_STEM):
        raise FileNotFoundError(
            "visuallybest/source h7 checkpoint pair is missing:\n"
            f"  {CHECKPOINT_DIR / ('ddm_model_b_' + VISUALLYBEST_STEM + '_unet_state_dict.pt')}\n"
            f"  {CHECKPOINT_DIR / ('ddm_model_b_' + VISUALLYBEST_STEM + '_stats.pt')}"
        )
    return Candidate(
        label="visuallybest_h7de564196aa9",
        stem=VISUALLYBEST_STEM,
        seed=42,
        csv_name="visuallybest",
        csv_rmse=None,
        csv_mse=None,
        config={},
    )


def build_env(candidate: Candidate, output_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "MODEL_B_LOAD_AE": "1",
            "MODEL_B_LOAD_DDM": "1",
            "MODEL_B_DDM_CHECKPOINT_STEM": candidate.stem,
            "MODEL_B_RUN_VARIANT_TAG": f"lasttest_{candidate.label}",
            "MODEL_B_OUTPUT_DIR": str(output_dir),
            "MODEL_B_LASTSWEEP_FAST": "1",
            "MODEL_B_ROLLOUT_AUTO_SELECT_BEST_SAMPLER": "0",
            "MODEL_B_ROLLOUT_SELECTION_METRIC": "xy_rmse",
            "MODEL_B_ROLLOUT_GEOMETRY_SAMPLING_MODE": "ddim_x0",
            "MODEL_B_ROLLOUT_GEOMETRY_DDIM_STEPS": "5",
            "MODEL_B_ROLLOUT_DDIM_CANDIDATE_STEPS": "5",
        }
    )
    mapping = {
        "pure_terminal_fraction": "MODEL_B_PURE_TERMINAL_FRACTION",
        "rollout_delta_clip": "MODEL_B_ROLLOUT_DELTA_CLIP",
        "direction_loss_weight": "MODEL_B_DIRECTION_LOSS_WEIGHT",
        "log_mag_loss_weight": "MODEL_B_LOG_MAG_LOSS_WEIGHT",
        "sampler_end_x": "MODEL_B_SAMPLER_END_X",
        "sampler_end_alpha": "MODEL_B_SAMPLER_END_ALPHA",
        "isw_phase_weights": "MODEL_B_ISW_PHASE_WEIGHTS",
        "progress_reg_enabled": "MODEL_B_PROGRESS_REG_ENABLED",
        "progress_reg_raw_logmag_weight": "MODEL_B_PROGRESS_REG_RAW_LOGMAG_WEIGHT",
        "progress_reg_tiny_l2_weight": "MODEL_B_PROGRESS_REG_TINY_L2_WEIGHT",
        "late_step_l1_shrink_weight": "MODEL_B_LATE_STEP_L1_SHRINK_WEIGHT",
        "aoa_zero_norm_weight": "MODEL_B_AOA_ZERO_NORM_WEIGHT",
        "alpha_next_loss_weight": "MODEL_B_ALPHA_NEXT_LOSS_WEIGHT",
        "progress_norm_bins": "MODEL_B_PROGRESS_NORM_BINS",
    }
    for csv_key, env_key in mapping.items():
        value = candidate.config.get(csv_key)
        if value not in (None, ""):
            env[env_key] = str(value)
    return env


def run_candidate(candidate: Candidate, overwrite: bool = False) -> dict:
    output_dir = OUTPUT_ROOT / candidate.label
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "lasttest.log"
    meta_path = output_dir / "lasttest_candidate.json"
    meta_path.write_text(
        json.dumps(
            {
                "label": candidate.label,
                "stem": candidate.stem,
                "seed": candidate.seed,
                "csv_name": candidate.csv_name,
                "csv_rmse": candidate.csv_rmse,
                "csv_mse": candidate.csv_mse,
                "config": candidate.config,
            },
            indent=2,
        )
    )

    env = build_env(candidate, output_dir)
    code = (
        "import json; "
        "from pathlib import Path; "
        "import model as M; "
        "import pipeline; "
        "M.LOADING_AE = True; "
        "M.LOADING_DDM = True; "
        f"M.DDM_CHECKPOINT_STEM_OVERRIDE = {candidate.stem!r}; "
        "M.refresh_checkpoint_paths(); "
        "print('[lasttest-subprocess] LOAD_DDM=', M.LOADING_DDM, flush=True); "
        "print('[lasttest-subprocess] DDM_STATE_PATH=', M.DDM_STATE_PATH, flush=True); "
        "print('[lasttest-subprocess] DDM_STATS_PATH=', M.DDM_STATS_PATH, flush=True); "
        f"summary = pipeline.main(fraction=100, output_dir={str(output_dir)!r}, seed_override={candidate.seed}); "
        f"Path({str(output_dir / 'summary_returned.json')!r}).write_text(json.dumps(summary, indent=2))"
    )
    print(f"[lasttest] log: {log_path}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", code],
            cwd=LOCAL_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(f"[{candidate.label}] {line}", end="", flush=True)
        returncode = process.wait()
    if returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-80:])
        raise RuntimeError(f"{candidate.label} failed with exit code {returncode}\n{tail}")

    metrics_path = output_dir / "metrics" / "metrics_summary.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"{candidate.label} did not write {metrics_path}")
    summary = json.loads(metrics_path.read_text())
    gen = summary.get("DDM", {}).get("generation_metrics", {})
    return {
        "label": candidate.label,
        "csv_rmse": candidate.csv_rmse,
        "csv_mse": candidate.csv_mse,
        "xy_rmse_rollout": gen.get("xy_rmse_rollout"),
        "xy_mse_rollout": gen.get("xy_mse_rollout"),
        "latent_mse": gen.get("latent_mse"),
        "aoa_mae": gen.get("aoa_mae"),
        "generated_samples": gen.get("generated_samples"),
        "dropped_invalid_samples": gen.get("dropped_invalid_samples"),
        "geometry_sampling_mode": gen.get("geometry_sampling_mode"),
        "ddim_steps": gen.get("ddim_steps"),
        "output_dir": str(output_dir),
    }


def write_summary(results: list[dict]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "lasttest_summary.json").write_text(json.dumps(results, indent=2))
    with (OUTPUT_ROOT / "lasttest_summary.csv").open("w", newline="") as handle:
        fieldnames = [
            "label",
            "csv_rmse",
            "csv_mse",
            "xy_rmse_rollout",
            "xy_mse_rollout",
            "latent_mse",
            "aoa_mae",
            "generated_samples",
            "dropped_invalid_samples",
            "geometry_sampling_mode",
            "ddim_steps",
            "output_dir",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate visuallybest plus top local W&B checkpoints into outputs/lastsweep.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()

    candidates = [visuallybest_candidate()]
    candidates.extend(load_top_csv_candidates(args.csv, limit=args.top_k))
    if len(candidates) < args.top_k + 1:
        raise RuntimeError(f"Only found {len(candidates) - 1} local CSV checkpoints, expected {args.top_k}.")

    print("Lasttest candidates:")
    for cand in candidates:
        print(f"  {cand.label}: seed={cand.seed}, csv_rmse={cand.csv_rmse}, stem={cand.stem}")
    if args.list_only:
        return

    results = []
    for cand in candidates:
        print(f"\n[lasttest] validating {cand.label}", flush=True)
        result = run_candidate(cand, overwrite=args.overwrite)
        results.append(result)
        print(
            f"[lasttest] done {cand.label}: "
            f"rmse={result.get('xy_rmse_rollout')} mse={result.get('xy_mse_rollout')} "
            f"out={result.get('output_dir')}",
            flush=True,
        )
    write_summary(results)
    print(f"\n[lasttest] summary: {OUTPUT_ROOT / 'lasttest_summary.csv'}")


if __name__ == "__main__":
    main()
