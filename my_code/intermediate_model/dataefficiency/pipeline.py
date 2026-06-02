from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REGIME_SIZES: list[int | str] = ["full", 700, 500, 300, 200, 100, 50]
SEEDS = [1, 2, 3]
SCRIPT_DIR = Path(__file__).resolve().parent
INTERMEDIATE_MODEL_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
RUNS_DIR = OUTPUT_DIR / "runs"

if str(INTERMEDIATE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(INTERMEDIATE_MODEL_DIR))


def _json_default(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_regime(value: str) -> int | str:
    value = str(value).strip().lower()
    if value == "full":
        return "full"
    out = int(value)
    if out <= 0:
        raise argparse.ArgumentTypeError("Regime size must be positive or 'full'.")
    return out


def regime_label(regime: int | str) -> str:
    return "full" if regime == "full" else str(int(regime))


def sample_case_nums(all_case_nums: np.ndarray, regime: int | str, seed: int) -> np.ndarray:
    import numpy as np

    all_case_nums = np.asarray(sorted({int(c) for c in all_case_nums}), dtype=np.int64)
    if regime == "full":
        return all_case_nums
    size = int(regime)
    if size > len(all_case_nums):
        raise ValueError(f"Requested {size} train cases, but only {len(all_case_nums)} are available.")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(all_case_nums, size=size, replace=False).astype(np.int64))


def existing_run_summary(output_dir: Path) -> dict | None:
    summary_path = output_dir / "metrics" / "metrics_summary.json"
    if summary_path.exists():
        return load_json(summary_path)
    return None


def run_model_a(regime: int | str, seed: int, train_case_nums: np.ndarray, output_dir: Path, force: bool = False) -> dict:
    from model_a import model as model_a
    from model_a import pipeline as model_a_pipeline

    if not force:
        existing = existing_run_summary(output_dir)
        if existing is not None:
            print(f"[dataefficiency] Train {regime_label(regime)} Seed {seed} | model_a | existing metrics found, skipping")
            return existing

    model_a.LOADING_DDM = False
    load_ae = model_a.AE_STATE_PATH.exists()
    print(
        f"[dataefficiency] Train {regime_label(regime)} Seed {seed} | model_a | "
        f"AE={'load' if load_ae else 'train-once'} | DDM=train"
    )
    summary = model_a_pipeline.main(
        output_dir=str(output_dir),
        load_ae=load_ae,
        train_case_nums=train_case_nums,
        seed_override=seed,
    )
    if not model_a.AE_STATE_PATH.exists():
        raise FileNotFoundError(f"model_a AE checkpoint was not created: {model_a.AE_STATE_PATH}")
    model_a.LOADING_AE = True
    return summary


def run_model_b(regime: int | str, seed: int, train_case_nums: np.ndarray, output_dir: Path, force: bool = False) -> dict:
    from model_b import model as model_b
    from model_b import pipeline as model_b_pipeline

    if not force:
        existing = existing_run_summary(output_dir)
        if existing is not None:
            print(f"[dataefficiency] Train {regime_label(regime)} Seed {seed} | model_b | existing metrics found, skipping")
            return existing

    model_b.LOADING_DDM = False
    load_ae = model_b.AE_STATE_PATH.exists()
    print(
        f"[dataefficiency] Train {regime_label(regime)} Seed {seed} | model_b | "
        f"AE={'load' if load_ae else 'train-once'} | DDM=train"
    )
    summary = model_b_pipeline.main(
        output_dir=str(output_dir),
        load_ae=load_ae,
        train_case_nums=train_case_nums,
        seed_override=seed,
    )
    if not model_b.AE_STATE_PATH.exists():
        raise FileNotFoundError(f"model_b AE checkpoint was not created: {model_b.AE_STATE_PATH}")
    model_b.LOADING_AE = True
    return summary


def load_train_case_nums() -> np.ndarray:
    import numpy as np

    from model_a import pipeline as model_a_pipeline

    prepared = model_a_pipeline.prepare_data_a()
    return np.asarray(prepared["case_nums_train_np"], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run case-count data ablation for Model A/B.")
    parser.add_argument("--regimes", type=parse_regime, nargs="*", default=REGIME_SIZES)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--models", choices=["a", "b", "both"], default="both")
    parser.add_argument("--skip-plot", action="store_true")
    parser.add_argument("--force", action="store_true", help="Retrain even when a run metrics_summary.json already exists.")
    args = parser.parse_args()

    import numpy as np

    regimes = list(args.regimes)
    seeds = list(args.seeds)
    if not regimes:
        raise ValueError("At least one regime is required.")
    if not seeds:
        raise ValueError("At least one seed is required.")

    all_train_case_nums = load_train_case_nums()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    index: dict[str, Any] = {
        "definition": "Data ablation by number of training optimization runs (unique train case_num).",
        "available_train_case_nums": int(len(np.unique(all_train_case_nums))),
        "regimes": [regime_label(r) for r in regimes],
        "seeds": seeds,
        "models": args.models,
        "metric_summary_files": [],
    }

    for regime in regimes:
        label = regime_label(regime)
        regime_summary: dict[str, Any] = {
            "regime": label,
            "n_train_case_nums_requested": int(len(np.unique(all_train_case_nums))) if regime == "full" else int(regime),
            "seeds": {},
        }
        for seed in seeds:
            train_case_nums = sample_case_nums(all_train_case_nums, regime, seed)
            seed_key = f"seed_{int(seed)}"
            regime_summary["seeds"][seed_key] = {
                "seed": int(seed),
                "train_case_nums": train_case_nums.tolist(),
                "n_train_case_nums": int(len(train_case_nums)),
                "models": {},
            }
            run_root = RUNS_DIR / f"train{label}_seed{int(seed)}"
            if args.models in {"a", "both"}:
                model_a_summary = run_model_a(regime, seed, train_case_nums, run_root / "model_a", force=args.force)
                regime_summary["seeds"][seed_key]["models"]["model_a"] = model_a_summary
            if args.models in {"b", "both"}:
                model_b_summary = run_model_b(regime, seed, train_case_nums, run_root / "model_b", force=args.force)
                regime_summary["seeds"][seed_key]["models"]["model_b"] = model_b_summary

        summary_path = OUTPUT_DIR / f"metric_summary_{label}.json"
        save_json(regime_summary, summary_path)
        index["metric_summary_files"].append(str(summary_path.relative_to(OUTPUT_DIR)))
        print(f"[dataefficiency] wrote {summary_path}")

    save_json(index, OUTPUT_DIR / "metric_summary_index.json")
    if not args.skip_plot:
        from dataefficiency.plot_data_efficiency import main as plot_main

        old_argv = sys.argv[:]
        try:
            sys.argv = [str(SCRIPT_DIR / "plot_data_efficiency.py")]
            plot_main()
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    main()
