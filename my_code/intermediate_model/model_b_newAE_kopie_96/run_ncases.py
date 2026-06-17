from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
INTERMEDIATE_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(INTERMEDIATE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERMEDIATE_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model_b_newAE_kopie_96 for exact train-case counts.")
    parser.add_argument("--n_cases", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--tag", default="", help="Optional suffix for the output directory/run tag.")
    parser.add_argument("--log_mag_loss_weight", type=float, default=None)
    parser.add_argument("--direction_loss_weight", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output_root", type=Path, default=THIS_DIR / "outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import model
    import pipeline

    prepared = pipeline.prepare_data_b(step=5)
    all_cases = np.asarray(prepared["train_trajectory"]["case_nums_np"], dtype=np.int64)
    unique_cases = np.asarray(sorted(set(int(c) for c in all_cases)), dtype=np.int64)

    model.LOADING_DDM = False
    model.DDM_CHECKPOINT_STEM_OVERRIDE = ""
    if args.log_mag_loss_weight is not None:
        model.LOG_MAG_LOSS_WEIGHT = float(args.log_mag_loss_weight)
    if args.direction_loss_weight is not None:
        model.DIRECTION_LOSS_WEIGHT = float(args.direction_loss_weight)
    tag_suffix = f"_{args.tag.strip()}" if args.tag.strip() else ""
    print(
        "[model_b-ncases] config "
        f"LOG_MAG_LOSS_WEIGHT={model.LOG_MAG_LOSS_WEIGHT} "
        f"DIRECTION_LOSS_WEIGHT={model.DIRECTION_LOSS_WEIGHT} "
        f"tag_suffix={tag_suffix or '<none>'}"
    )

    for n_cases in args.n_cases:
        n_cases = int(n_cases)
        if n_cases <= 0 or n_cases > len(unique_cases):
            raise ValueError(f"--n_cases must be in [1, {len(unique_cases)}], got {n_cases}.")
        train_case_nums = unique_cases[:n_cases]
        for seed in args.seeds:
            seed = int(seed)
            seed_tag = "" if seed == 42 else f"_s{seed}"
            out_dir = args.output_root / f"model_b_newAE_kopie_96_n{n_cases}{seed_tag}{tag_suffix}"
            metrics_path = out_dir / "metrics" / "metrics_summary.json"
            if metrics_path.exists() and not args.force:
                print(f"[model_b-ncases] skip existing n={n_cases} seed={seed}: {metrics_path}")
                continue

            model.set_run_variant_tag(f"model_b_n{n_cases}_s{seed}{tag_suffix}")
            print(f"[model_b-ncases] run n={n_cases} seed={seed} out={out_dir}")
            pipeline.main(
                output_dir=str(out_dir),
                train_case_nums=train_case_nums,
                seed_override=seed,
            )


if __name__ == "__main__":
    main()
