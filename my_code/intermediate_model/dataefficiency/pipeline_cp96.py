from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


REGIME_SIZES: list[int | str] = ["full", 700, 500, 300, 200, 100, 50]
SEEDS = [1, 2, 3]
SCRIPT_DIR = Path(__file__).resolve().parent
INTERMEDIATE_MODEL_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "outputs_cp96"
RUNS_DIR = OUTPUT_DIR / "runs"

if str(INTERMEDIATE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(INTERMEDIATE_MODEL_DIR))


def prepare_model_import(model_dir_name: str) -> None:
    """Avoid cross-talk between model_a/model_b absolute helper imports.

    The copied model folders both import local modules with top-level names like
    `metrics`, `plotting`, `bezier_ae`, and `ddm`. When A and B run in the same
    Python process, whichever model imports first can poison sys.modules for the
    other. Put the requested model directory first and clear those shared helper
    names before importing the next model.
    """
    model_dir = INTERMEDIATE_MODEL_DIR / model_dir_name
    model_dir_str = str(model_dir)
    sys.path[:] = [p for p in sys.path if p != model_dir_str]
    sys.path.insert(0, model_dir_str)
    for name in list(sys.modules):
        if (
            name in {"metrics", "plotting", "bezier_ae", "anna_bezier_ae"}
            or name == "ddm"
            or name.startswith("ddm.")
        ):
            sys.modules.pop(name, None)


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


def sample_case_nums(all_case_nums, regime: int | str, seed: int):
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


def _subset_prepared_a(prepared: dict, train_case_nums) -> dict:
    """Filter model_a training pairs to the given case_nums.

    all_airfoils_*_np (used to train the AE) is kept unfiltered — the AE
    should see the full geometry space regardless of regime size.
    Only the DDM training pairs (one per case) are subsampled.
    """
    import numpy as np

    if train_case_nums is None:
        return prepared

    selected = np.asarray(sorted({int(c) for c in train_case_nums}), dtype=np.int64)
    case_nums = np.asarray(prepared["case_nums_train_np"], dtype=np.int64)
    mask = np.isin(case_nums, selected)

    if not np.any(mask):
        raise ValueError(
            f"No model_a training pairs matched train_case_nums "
            f"(requested {len(selected)} cases, found 0 matches)."
        )

    out = dict(prepared)
    pair_keys = [
        "init_airfoils_train_np",
        "target_airfoils_train_np",
        "c_train_np",
        "alpha_train_np",
        "alpha_init_train_np",
        "area_initial_train_np",
        "min_area_train_np",
        "case_nums_train_np",
    ]
    for key in pair_keys:
        if key in prepared:
            arr = np.asarray(prepared[key])
            if len(arr) == len(case_nums):
                out[key] = arr[mask]

    n_kept = int(np.sum(mask))
    print(f"[dataefficiency] model_a subset: {n_kept}/{len(case_nums)} training pairs retained")
    return out


def run_model_a(
    regime: int | str,
    seed: int,
    train_case_nums,
    output_dir: Path,
    force: bool = False,
) -> dict:
    prepare_model_import("model_a_newAE_kopie_new_96")
    from model_a_newAE_kopie_new_96 import model as mod_a
    from model_a_newAE_kopie_new_96 import pipeline as pipe_a

    if not force:
        existing = existing_run_summary(output_dir)
        if existing is not None:
            print(
                f"[dataefficiency] regime={regime_label(regime)} seed={seed} "
                f"| model_a | existing metrics found, skipping"
            )
            return existing

    prepared = pipe_a.prepare_data_a()
    prepared_sub = _subset_prepared_a(prepared, train_case_nums)
    n_pairs = len(prepared_sub["case_nums_train_np"])

    load_ae = mod_a.WAVY_AE_CHECKPOINT.exists() or mod_a.AE_STATE_PATH.exists()
    print(
        f"[dataefficiency] regime={regime_label(regime)} seed={seed} | model_a | "
        f"AE={'load' if load_ae else 'train'} | DDM=train | pairs={n_pairs}"
    )

    mod_a.OUTPUT_DIR = str(output_dir)
    mod_a.LOADING_AE = load_ae
    mod_a.LOADING_DDM = False
    mod_a.SEED = seed
    mod_a.BATCH_SIZE = 32
    mod_a.SAVE_DIFFUSION_PLOTS = True  # generate qualitative visuals per run

    t0 = time.time()
    mod_a.main(prepared_sub)
    elapsed = time.time() - t0

    # Save training time separately (preserved across re-runs since it's only
    # written here, not when the run is loaded from cache)
    save_json(
        {
            "training_time_seconds": round(elapsed, 1),
            "n_training_pairs": n_pairs,
            "regime": regime_label(regime),
            "seed": seed,
        },
        output_dir / "training_time.json",
    )
    print(
        f"[dataefficiency] model_a done | regime={regime_label(regime)} seed={seed} "
        f"| elapsed={elapsed / 60:.1f} min"
    )

    summary_path = output_dir / "metrics" / "metrics_summary.json"
    if summary_path.exists():
        return load_json(summary_path)
    raise FileNotFoundError(f"model_a metrics_summary.json not found: {summary_path}")


def run_model_b(
    regime: int | str,
    seed: int,
    train_case_nums,
    output_dir: Path,
    force: bool = False,
) -> dict:
    prepare_model_import("model_b_newAE_kopie_96")
    from model_b_newAE_kopie_96 import model as mod_b
    from model_b_newAE_kopie_96 import pipeline as pipe_b

    if not force:
        existing = existing_run_summary(output_dir)
        if existing is not None:
            print(
                f"[dataefficiency] regime={regime_label(regime)} seed={seed} "
                f"| model_b | existing metrics found, skipping"
            )
            return existing

    # model_b falls back to model_a's AE checkpoint when its own is missing
    load_ae = mod_b.WAVY_AE_CHECKPOINT.exists() or mod_b.AE_STATE_PATH.exists() or mod_b.MODEL_A_AE_STATE_PATH.exists()
    print(
        f"[dataefficiency] regime={regime_label(regime)} seed={seed} | model_b | "
        f"AE={'load' if load_ae else 'train'} | DDM=train"
    )

    # Data-efficiency runs must train their own DDMs. The production model_b
    # default points at the final uwjnowxa checkpoint; clear that override here
    # so regime/seed runs cannot load or overwrite the final model checkpoint.
    mod_b.LOADING_DDM = False
    mod_b.DDM_CHECKPOINT_STEM_OVERRIDE = ""
    mod_b.set_run_variant_tag(f"dataeff_train{regime_label(regime)}_s{int(seed)}")

    t0 = time.time()
    pipe_b.main(
        output_dir=str(output_dir),
        load_ae=load_ae,
        train_case_nums=train_case_nums,
        seed_override=seed,
    )
    elapsed = time.time() - t0

    save_json(
        {
            "training_time_seconds": round(elapsed, 1),
            "regime": regime_label(regime),
            "seed": seed,
        },
        output_dir / "training_time.json",
    )
    print(
        f"[dataefficiency] model_b done | regime={regime_label(regime)} seed={seed} "
        f"| elapsed={elapsed / 60:.1f} min"
    )

    summary_path = output_dir / "metrics" / "metrics_summary.json"
    if summary_path.exists():
        return load_json(summary_path)
    raise FileNotFoundError(f"model_b metrics_summary.json not found: {summary_path}")


def load_train_case_nums():
    import numpy as np

    prepare_model_import("model_a_newAE_kopie_new_96")
    from model_a_newAE_kopie_new_96 import pipeline as pipe_a

    prepared = pipe_a.prepare_data_a()
    return np.asarray(prepared["case_nums_train_np"], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CP96 case-count data ablation for Model A / Model B (wavy_ae_cp96 variants)."
    )
    parser.add_argument("--regimes", type=parse_regime, nargs="*", default=REGIME_SIZES)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--models", choices=["a", "b", "both"], default="both")
    parser.add_argument("--skip-plot", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even when a metrics_summary.json already exists.",
    )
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
            "n_train_case_nums_requested": (
                int(len(np.unique(all_train_case_nums))) if regime == "full" else int(regime)
            ),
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
                model_a_summary = run_model_a(
                    regime, seed, train_case_nums, run_root / "model_a", force=args.force
                )
                regime_summary["seeds"][seed_key]["models"]["model_a"] = model_a_summary

            if args.models in {"b", "both"}:
                model_b_summary = run_model_b(
                    regime, seed, train_case_nums, run_root / "model_b", force=args.force
                )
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
