"""
Run a direct-delta regressor ablation sweep and aggregate the results.

Each ablation is launched as a separate Python process so the environment-based
configuration in train_direct_delta_regressor.py stays isolated per run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "train_direct_delta_regressor.py"
OUT_ROOT = ROOT / "outputs" / "frac100" / "metrics" / "direct_delta_regressor"
SWEEP_DIR = OUT_ROOT / "ablation_sweep"


ABLATIONS = [
    {
        "run_tag": "c_alpha",
        "feature_mode": "c_alpha",
        "geom_mode": "none",
        "description": "conditions and alpha only",
    },
    {
        "run_tag": "zcurr_alpha",
        "feature_mode": "zcurr_alpha",
        "geom_mode": "none",
        "description": "current latent and alpha only",
    },
    {
        "run_tag": "zcurr_c_alpha",
        "feature_mode": "zcurr_c_alpha",
        "geom_mode": "none",
        "description": "current latent plus deployable conditions",
    },
    {
        "run_tag": "zcurr_zprevdelta_alpha",
        "feature_mode": "zcurr_zprevdelta_alpha",
        "geom_mode": "none",
        "description": "current latent plus latent momentum, no conditions",
    },
    {
        "run_tag": "base_momentum_c",
        "feature_mode": "zcurr_zprevdelta_c_alpha",
        "geom_mode": "none",
        "description": "current latent plus momentum plus deployable conditions",
    },
    {
        "run_tag": "current_geom",
        "feature_mode": "zcurr_zprevdelta_c_alpha",
        "geom_mode": "current",
        "description": "base plus deployable current geometry stats",
    },
    {
        "run_tag": "oracle_next_geom",
        "feature_mode": "zcurr_zprevdelta_c_alpha",
        "geom_mode": "next",
        "description": "base plus oracle next/target geometry stats",
    },
    {
        "run_tag": "oracle_delta_geom",
        "feature_mode": "zcurr_zprevdelta_c_alpha",
        "geom_mode": "delta_next_current",
        "description": "base plus oracle target-current geometry deltas",
    },
]


def _env_flag(name: str, default: str = "0") -> bool:
    value = os.environ.get(name, default).strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


def _metric_row(run: dict, summary: dict, split: str) -> dict:
    metrics = summary["direct_delta"][split]
    config = summary.get("config", {})
    return {
        "run_tag": run["run_tag"],
        "description": run["description"],
        "split": split,
        "feature_mode": config.get("feature_mode", run["feature_mode"]),
        "geom_mode": config.get("geom_mode", run["geom_mode"]),
        "target_norm": config.get("target_norm"),
        "epochs": config.get("epochs"),
        "n": metrics["n"],
        "delta_cosine_mean": metrics["delta_cosine_mean"],
        "delta_cosine_median": metrics["delta_cosine_median"],
        "wrong_direction_frac": metrics["wrong_direction_frac"],
        "weak_direction_frac": metrics["weak_direction_frac"],
        "delta_raw_l2_ratio_median": metrics["delta_raw_l2_ratio_median"],
        "delta_raw_l2_ratio_filtered_mean": metrics["delta_raw_l2_ratio_filtered_mean"],
        "latent_mse_mean": metrics["latent_mse_mean"],
        "latent_closer_frac": metrics["latent_closer_frac"],
        "summary_json": str(OUT_ROOT / run["run_tag"] / "summary.json"),
    }


def _read_summary(run_tag: str) -> dict:
    path = OUT_ROOT / run_tag / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing summary for {run_tag}: {path}")
    return json.loads(path.read_text())


def _summary_matches_run(summary_path: Path, run: dict) -> bool:
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text())
    except Exception:
        return False
    config = summary.get("config", {})
    return (
        config.get("feature_mode") == run["feature_mode"]
        and config.get("geom_mode", "none") == run["geom_mode"]
        and config.get("run_tag", run["run_tag"]) == run["run_tag"]
    )


def _write_markdown(df: pd.DataFrame) -> None:
    if df.empty:
        (SWEEP_DIR / "direct_delta_ablation_sweep.md").write_text(
            "# Direct Delta Ablation Sweep\n\nNo completed runs were found.\n"
        )
        return
    test_df = df[df["split"] == "test"].copy()
    test_df = test_df.sort_values("delta_cosine_mean", ascending=False)
    lines = [
        "# Direct Delta Ablation Sweep",
        "",
        "| run | feature_mode | geom_mode | cos | wrong | weak | mag_med | latent_mse | closer |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in test_df.iterrows():
        lines.append(
            f"| {row['run_tag']} | `{row['feature_mode']}` | `{row['geom_mode']}` | "
            f"{row['delta_cosine_mean']:.4f} | {row['wrong_direction_frac']:.4f} | "
            f"{row['weak_direction_frac']:.4f} | {row['delta_raw_l2_ratio_median']:.4f} | "
            f"{row['latent_mse_mean']:.4e} | {row['latent_closer_frac']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Guide",
            "",
            "- `zcurr_c_alpha - zcurr_alpha` estimates the deployable condition benefit.",
            "- `zcurr_zprevdelta_alpha - zcurr_alpha` estimates the momentum benefit.",
            "- `base_momentum_c - zcurr_zprevdelta_alpha` estimates condition benefit after momentum.",
            "- `current_geom - base_momentum_c` estimates deployable geometry-stat benefit.",
            "- `oracle_next_geom` and `oracle_delta_geom` are diagnostic only; they use target/future geometry.",
            "",
            f"CSV: `{SWEEP_DIR / 'direct_delta_ablation_sweep.csv'}`",
            f"JSON: `{SWEEP_DIR / 'direct_delta_ablation_sweep.json'}`",
        ]
    )
    (SWEEP_DIR / "direct_delta_ablation_sweep.md").write_text("\n".join(lines))


def main() -> None:
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    summary_only = _env_flag("MODEL_B_DIRECT_SWEEP_SUMMARY_ONLY")
    skip_existing = _env_flag("MODEL_B_DIRECT_SWEEP_SKIP_EXISTING", "1")

    rows = []
    failures = []
    for run in ABLATIONS:
        env = os.environ.copy()
        env.update(
            {
                "MODEL_B_DIRECT_RUN_TAG": run["run_tag"],
                "MODEL_B_DIRECT_FEATURE_MODE": run["feature_mode"],
                "MODEL_B_DIRECT_GEOM_MODE": run["geom_mode"],
            }
        )
        summary_path = OUT_ROOT / run["run_tag"] / "summary.json"
        existing_matches = _summary_matches_run(summary_path, run)
        should_run = not summary_only and not (skip_existing and existing_matches)
        if should_run:
            print(
                f"\n=== direct-delta ablation: {run['run_tag']} "
                f"({run['feature_mode']}, geom={run['geom_mode']}) ===",
                flush=True,
            )
            result = subprocess.run([sys.executable, str(TRAIN_SCRIPT)], cwd=str(ROOT), env=env)
            if result.returncode != 0:
                failures.append({"run_tag": run["run_tag"], "returncode": result.returncode})
                continue
        else:
            reason = "summary-only" if summary_only else "existing summary"
            print(f"Skipping run ({reason}): {run['run_tag']}", flush=True)

        try:
            summary = _read_summary(run["run_tag"])
        except Exception as exc:
            failures.append({"run_tag": run["run_tag"], "error": str(exc)})
            continue
        for split in ("train", "val", "test"):
            rows.append(_metric_row(run, summary, split))

    df = pd.DataFrame(rows)
    df.to_csv(SWEEP_DIR / "direct_delta_ablation_sweep.csv", index=False)
    (SWEEP_DIR / "direct_delta_ablation_sweep.json").write_text(
        json.dumps({"rows": rows, "failures": failures}, indent=2)
    )
    _write_markdown(df)

    print(f"\nWrote sweep CSV: {SWEEP_DIR / 'direct_delta_ablation_sweep.csv'}")
    print(f"Wrote sweep MD : {SWEEP_DIR / 'direct_delta_ablation_sweep.md'}")
    if failures:
        print(f"Failures: {failures}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
