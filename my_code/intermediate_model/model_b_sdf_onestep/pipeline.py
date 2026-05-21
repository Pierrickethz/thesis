import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .components import SDF
    from . import model
else:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF
    import model


repo_root = Path(__file__).resolve().parents[3]


def resolve_existing_dir(*candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


data_dir_a = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
    repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)
cache_dir_a = repo_root / "my_code" / "cache" / "Model_B_SDF_onestep"
output_root_a = repo_root / "outputs" / "Model_B_SDF_onestep"

# Model B onestep target: predict the optimizer step Δ_SDF over `STEP_SIZE` trajectory
# slices instead of the full init→final delta. Set to 5 per the thesis spec.
STEP_SIZE = 5

# DELTA_CLAMP is computed from the percentile of |delta|. For Model B the step-delta is
# extremely sparse: ~99 % of pixels are exactly 0 (both `curr` and `next` saturate at
# ±CLAMP far from the airfoil) and the remaining ~1 % carry the actual signal up to ~CLAMP.
# A 99.5-percentile clip (the Model A default) lands at ~3e-3, which throws away ~97 % of
# the magnitude information in the band pixels. Use a much higher percentile here and an
# absolute floor.
STEP_DELTA_CLIP_PERCENTILE = 99.99
STEP_DELTA_CLIP_ABS_MIN = 0.05  # never clamp below this, regardless of percentile result

# Pairs where |delta_sdf|.max < this threshold are considered "near-zero" (optimizer has
# already converged for that segment). They are NOT discarded — instead a WeightedRandomSampler
# down-samples them so that active pairs dominate each epoch while the model still sees some
# "no change needed" signal from converged segments.
ZERO_DELTA_FILTER_THRESHOLD = 1e-4

# Ratio of near-zero to active pairs drawn per epoch.  1.0 = equal numbers; 0.5 = half as
# many near-zero as active.  Actual epoch length = n_active * (1 + ZERO_PAIR_SAMPLE_RATIO).
ZERO_PAIR_SAMPLE_RATIO = 1.0

# Hyperparameter constants used by prepare_data_a(). The actual training entry point is
# run_pipeline.py — it overrides model.* attributes directly. Do NOT add hyperparameters
# here that aren't read by prepare_data_a(); they will silently diverge from run_pipeline.
batch_size = 32
H = 64
W = 64
T = 100
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 42

DELTA_CLIP_PERCENTILE = 99.5

def build_sdf_spec(*airfoil_arrays):
    if len(airfoil_arrays) == 0:
        raise ValueError("build_sdf_spec requires at least one airfoil array.")

    airfoil_arrays = [np.asarray(arr, dtype=np.float32) for arr in airfoil_arrays]
    xmin = min(float(arr[:, 0, :].min()) for arr in airfoil_arrays)
    xmax = max(float(arr[:, 0, :].max()) for arr in airfoil_arrays)
    ymin = min(float(arr[:, 1, :].min()) for arr in airfoil_arrays)
    ymax = max(float(arr[:, 1, :].max()) for arr in airfoil_arrays)

    px = pad_x_frac * (xmax - xmin + 1e-9)
    py = pad_y_frac * (ymax - ymin + 1e-9)

    spec = SDF.SDFGridSpec(
        H=H,
        W=W,
        x_min=xmin - px,
        x_max=xmax + px,
        y_min=ymin - py,
        y_max=ymax + py,
        clamp=clamp,
    )
    spec_dict = {
        "H": H,
        "W": W,
        "clamp": clamp,
        "x_min": float(spec.x_min),
        "x_max": float(spec.x_max),
        "y_min": float(spec.y_min),
        "y_max": float(spec.y_max),
    }
    spec_key = hashlib.md5(json.dumps(spec_dict, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    return spec, spec_dict, spec_key

#returns the path of stored cache (sdf bundle)
def load_or_create_sdf_cache(cache_dir, prefix, split_name, airfoils_np, spec, spec_key):
    cache_path = cache_dir / f"{prefix}_{split_name}_{H}x{W}_cl{clamp}_{spec_key}.npy"
    expected_shape = (int(airfoils_np.shape[0]), 1, spec.H, spec.W)

    def _cache_looks_valid(arr) -> bool:
        if tuple(arr.shape) != expected_shape:
            return False
        sample_ids = sorted(set([0, max(0, len(arr) // 2), max(0, len(arr) - 1)]))
        nontrivial = 0
        for idx in sample_ids:
            sample = np.asarray(arr[idx], dtype=np.float32)
            if not np.all(np.isfinite(sample)):
                return False
            if float(sample.max()) - float(sample.min()) > 1e-5:
                nontrivial += 1
        return nontrivial >= 1

    if cache_path.exists():
        sdf_np = np.load(cache_path, mmap_mode="r")
        if _cache_looks_valid(sdf_np):
            print(f"loaded {split_name} sdf: {sdf_np.shape}")
            return cache_path
        print(f"rebuilding invalid {split_name} sdf cache: {cache_path}")
        cache_path.unlink()

    if not cache_path.exists():
        n_samples = int(airfoils_np.shape[0])
        sdf_np = np.lib.format.open_memmap(
            cache_path,
            mode="w+",
            dtype=np.float32,
            shape=expected_shape,
        )
        for start in range(0, n_samples, sdf_cache_chunk_size):
            end = min(start + sdf_cache_chunk_size, n_samples)
            sdf_np[start:end] = SDF.batch_airfoils_to_sdf(airfoils_np[start:end], spec, verbose=False)
            sdf_np.flush()

        sdf_np = np.load(cache_path, mmap_mode="r")
        if not _cache_looks_valid(sdf_np):
            raise RuntimeError(f"Created invalid SDF cache at {cache_path}")
    return cache_path


# Conditions: 3 static (constant per case) + 5 dynamic (current-slice optimization state)
#   mach, reynolds, cl_target  — problem spec, never change within a case
#   alpha                      — current angle of attack (optimization variable, changes per step)
#   progress                   — slice_curr / max_slice ∈ [0,1]
#   cl_con                     — optimizer's Cl constraint error (pre-computed, cleaner than cl_val)
#   area_con                   — current area ratio relative to constraint (clean bounded signal)
#   cd_val                     — drag counts at current slice (winsorized before z-scoring)
CONDITION_NAMES = ["mach", "reynolds", "cl_target", "alpha", "progress", "cl_con", "area_con", "cd_val"]


def build_condition_norm_stats(c_train: np.ndarray) -> dict:
    """Compute per-channel z-score statistics from the train split.

    Channels with zero variance keep std=1 so that standardization is a centering-only
    operation and never divides by 0.  All 8 channels now vary per slice (alpha comes
    from the current optimizer slice, not the fixed initial value).
    """
    c_train = np.asarray(c_train, dtype=np.float64)
    mean = c_train.mean(axis=0)
    std = c_train.std(axis=0)
    std_safe = np.where(std < 1e-8, 1.0, std)
    return {
        "names": list(CONDITION_NAMES),
        "mean": mean.astype(np.float32).tolist(),
        "std": std.astype(np.float32).tolist(),
        "std_used_for_division": std_safe.astype(np.float32).tolist(),
        "constant_channel_mask": (std < 1e-8).astype(np.int32).tolist(),
    }


def apply_condition_norm(c: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std_safe = np.asarray(stats["std_used_for_division"], dtype=np.float32)
    return ((np.asarray(c, dtype=np.float32) - mean) / std_safe).astype(np.float32)


def build_delta_norm_stats_from_array(delta: np.ndarray, clamp_value: float):
    delta = np.asarray(delta, dtype=np.float32)
    delta_flat = delta.reshape(-1)
    abs_delta_flat = np.abs(delta_flat)
    q_low = float(np.percentile(delta_flat, 100.0 - DELTA_CLIP_PERCENTILE))
    q_high = float(np.percentile(delta_flat, DELTA_CLIP_PERCENTILE))
    clip_abs = max(
        1e-6,
        float(np.percentile(abs_delta_flat, DELTA_CLIP_PERCENTILE)),
        abs(q_low),
        abs(q_high),
    )
    return {
        "clip_abs": clip_abs,
        "percentile": float(DELTA_CLIP_PERCENTILE),
        "min": float(np.min(delta_flat)),
        "max": float(np.max(delta_flat)),
        "mean": float(np.mean(delta_flat)),
        "std": float(np.std(delta_flat)),
        "p01": float(np.percentile(delta_flat, 1.0)),
        "p05": float(np.percentile(delta_flat, 5.0)),
        "p50": float(np.percentile(delta_flat, 50.0)),
        "p95": float(np.percentile(delta_flat, 95.0)),
        "p99": float(np.percentile(delta_flat, 99.0)),
        "p995": float(np.percentile(delta_flat, 99.5)),
        "abs_p99": float(np.percentile(abs_delta_flat, 99.0)),
        "abs_p995": float(np.percentile(abs_delta_flat, 99.5)),
        "raw_theoretical_max": float(2.0 * clamp_value),
    }


def build_delta_norm_stats(init_cache_path: Path, target_cache_path: Path, clamp_value: float):
    init_sdf = np.load(init_cache_path, mmap_mode="r")
    target_sdf = np.load(target_cache_path, mmap_mode="r")
    delta = np.asarray(target_sdf - init_sdf, dtype=np.float32)
    return build_delta_norm_stats_from_array(delta, clamp_value)


def create_noisy_initial_sdf(clean_sdf_np, rng, clamp_value: float, noise_std_frac: float):
    clean_sdf_np = np.asarray(clean_sdf_np, dtype=np.float32)
    noise_std = max(1e-8, clamp_value * noise_std_frac)
    noisy = clean_sdf_np + rng.normal(loc=0.0, scale=noise_std, size=clean_sdf_np.shape).astype(np.float32)
    return np.clip(noisy, -clamp_value, clamp_value).astype(np.float32)


def build_model_a_pairs(df_split, airfoils_split, split_name: str):
    df_split = df_split.reset_index(drop=True).copy()
    airfoils_np = np.asarray(airfoils_split, dtype=np.float32)
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)

    init_rows = (
        df_split.loc[df_split["initial"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )
    final_rows = (
        df_split.loc[df_split["final"] == 1]
        .sort_values(["case_num", "slice_num"])
        .drop_duplicates(subset=["case_num"], keep="first")
    )

    pair_rows = init_rows[["case_num", "_row_idx"]].merge(
        final_rows[["case_num", "_row_idx"]],
        on="case_num",
        how="inner",
        suffixes=("_init", "_final"),
    ).sort_values("case_num")

    if pair_rows.empty:
        raise RuntimeError(f"No Model A pairs found in split '{split_name}'.")

    init_idx = pair_rows["_row_idx_init"].to_numpy(dtype=np.int64)
    final_idx = pair_rows["_row_idx_final"].to_numpy(dtype=np.int64)
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    return {
        "init_airfoils_np": airfoils_np[init_idx],
        "target_airfoils_np": airfoils_np[final_idx],
        "conditions_np": df_split.loc[init_idx, condition_cols].to_numpy(dtype=np.float32),
        "pair_case_nums": pair_rows["case_num"].to_numpy(dtype=np.int64),
        "num_initial_rows": int(len(init_rows)),
        "num_final_rows": int(len(final_rows)),
        "num_pairs": int(len(pair_rows)),
    }


def build_model_b_trajectory_data(df_split, sdf_np, step_compression: int, split_name: str):
    df_split = df_split.reset_index(drop=True).copy()
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    pair_curr_idx = []
    pair_next_idx = []
    pair_case_nums = []
    pair_slice_curr = []
    pair_slice_next = []

    case_start_idx = []
    case_first_next_idx = []
    case_first_pair_idx = []
    case_final_idx = []
    case_conditions = []
    case_inference_steps = []
    case_nums = []

    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        slice_to_row = {}
        for _, row in case_df.iterrows():
            slice_num = int(row["slice_num"])
            slice_to_row.setdefault(slice_num, int(row["_row_idx"]))

        if not slice_to_row:
            continue

        slices = sorted(slice_to_row.keys())
        first_pair_idx = len(pair_curr_idx)
        for slice_curr in slices:
            slice_next = slice_curr + step_compression
            if slice_next in slice_to_row:
                pair_curr_idx.append(slice_to_row[slice_curr])
                pair_next_idx.append(slice_to_row[slice_next])
                pair_case_nums.append(int(case_num))
                pair_slice_curr.append(slice_curr)
                pair_slice_next.append(slice_next)

        start_rows = case_df.loc[case_df["initial"] == 1]
        start_slice = int(start_rows["slice_num"].min()) if not start_rows.empty else int(slices[0])
        start_idx = slice_to_row.get(start_slice)
        first_next_idx = slice_to_row.get(start_slice + step_compression)

        final_rows = case_df.loc[case_df["final"] == 1].sort_values("slice_num")
        if not final_rows.empty:
            final_row = final_rows.iloc[-1]
            final_slice = int(final_row["slice_num"])
            final_idx = int(final_row["_row_idx"])
        else:
            final_slice = int(slices[-1])
            final_idx = slice_to_row[final_slice]

        if start_idx is None or first_next_idx is None or final_idx is None:
            continue

        case_start_idx.append(start_idx)
        case_first_next_idx.append(first_next_idx)
        case_first_pair_idx.append(first_pair_idx)
        case_final_idx.append(final_idx)
        case_conditions.append(df_split.loc[start_idx, condition_cols].to_numpy(dtype=np.float32))
        case_inference_steps.append(max(1, int(np.ceil((final_slice - start_slice) / float(step_compression)))))
        case_nums.append(int(case_num))

    if len(pair_curr_idx) == 0:
        raise RuntimeError(f"No Model B trajectory pairs found in split '{split_name}'.")

    case_conditions_np = np.asarray(case_conditions, dtype=np.float32) if case_conditions else np.zeros((0, len(condition_cols)), dtype=np.float32)

    return {
        "pair_curr_sdf_np": np.asarray(sdf_np[pair_curr_idx], dtype=np.float32),
        "pair_next_sdf_np": np.asarray(sdf_np[pair_next_idx], dtype=np.float32),
        "pair_conditions_np": df_split.loc[pair_curr_idx, condition_cols].to_numpy(dtype=np.float32),
        "pair_next_conditions_np": df_split.loc[pair_next_idx, condition_cols].to_numpy(dtype=np.float32),
        "pair_case_nums_np": np.asarray(pair_case_nums, dtype=np.int64),
        "pair_slice_curr_np": np.asarray(pair_slice_curr, dtype=np.int64),
        "pair_slice_next_np": np.asarray(pair_slice_next, dtype=np.int64),
        "case_init_sdf_np": np.asarray(sdf_np[case_start_idx], dtype=np.float32),
        "case_first_next_sdf_np": np.asarray(sdf_np[case_first_next_idx], dtype=np.float32),
        "case_final_sdf_np": np.asarray(sdf_np[case_final_idx], dtype=np.float32),
        "case_first_pair_idx_np": np.asarray(case_first_pair_idx, dtype=np.int64),
        "case_conditions_np": case_conditions_np,
        "case_final_conditions_np": df_split.loc[case_final_idx, condition_cols].to_numpy(dtype=np.float32),
        "case_inference_steps_np": np.asarray(case_inference_steps, dtype=np.int64),
        "case_nums_np": np.asarray(case_nums, dtype=np.int64),
        "num_pairs": int(len(pair_curr_idx)),
        "num_cases": int(len(case_nums)),
    }


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_step_pair_indices(df_split: pd.DataFrame, step_size: int, split_name: str) -> dict:
    """Build (curr_row_idx, next_row_idx) pairs where next is `step_size` slices later.

    Static conditions (mach, reynolds, cl_target) come from the initial row — they never
    change within a case. Dynamic conditions (alpha, cl_con, area_con, cd_val) come from
    the CURRENT slice — they are the optimizer's state at that step.
    """
    df_split = df_split.reset_index(drop=True).copy()
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    static_cols  = ["mach", "reynolds", "cl_target"]   # constant per case
    dynamic_cols = ["alpha", "cl_con", "area_con", "cd_val"]  # change per slice

    pair_curr_idx: list[int] = []
    pair_next_idx: list[int] = []
    pair_case_nums: list[int] = []
    pair_slice_curr: list[int] = []
    pair_slice_next: list[int] = []
    pair_max_slice: list[int] = []
    pair_static_cond: list[np.ndarray] = []
    pair_dynamic_cond: list[np.ndarray] = []

    for case_num, case_df in df_split.groupby("case_num", sort=True):
        case_df = case_df.sort_values("slice_num")
        slice_to_row: dict[int, int] = {}
        initial_rows = case_df.loc[case_df["initial"] == 1].sort_values("slice_num")
        if not initial_rows.empty:
            initial_row_idx = int(initial_rows.iloc[0]["_row_idx"])
        else:
            initial_row_idx = int(case_df.iloc[0]["_row_idx"])
        static_cond = df_split.loc[initial_row_idx, static_cols].to_numpy(dtype=np.float32)
        for _, row in case_df.iterrows():
            slice_num = int(row["slice_num"])
            slice_to_row.setdefault(slice_num, int(row["_row_idx"]))
        max_slice = max(slice_to_row.keys())
        for slice_curr in sorted(slice_to_row.keys()):
            slice_next = slice_curr + step_size
            if slice_next in slice_to_row:
                curr_row_idx = slice_to_row[slice_curr]
                pair_curr_idx.append(curr_row_idx)
                pair_next_idx.append(slice_to_row[slice_next])
                pair_case_nums.append(int(case_num))
                pair_slice_curr.append(slice_curr)
                pair_slice_next.append(slice_next)
                pair_max_slice.append(max_slice)
                pair_static_cond.append(static_cond)
                pair_dynamic_cond.append(
                    df_split.loc[curr_row_idx, dynamic_cols].to_numpy(dtype=np.float32)
                )

    if len(pair_curr_idx) == 0:
        raise RuntimeError(f"No (curr -> curr+{step_size}) pairs found in split '{split_name}'.")

    pair_curr_idx_arr = np.asarray(pair_curr_idx, dtype=np.int64)
    pair_next_idx_arr = np.asarray(pair_next_idx, dtype=np.int64)

    return {
        "pair_curr_idx_np":    pair_curr_idx_arr,
        "pair_next_idx_np":    pair_next_idx_arr,
        "pair_static_cond_np": np.asarray(pair_static_cond,  dtype=np.float32),  # [mach, reynolds, cl_target]
        "pair_dynamic_cond_np":np.asarray(pair_dynamic_cond, dtype=np.float32),  # [alpha, cl_con, area_con, cd_val]
        "pair_case_nums_np":   np.asarray(pair_case_nums,  dtype=np.int64),
        "pair_slice_curr_np":  np.asarray(pair_slice_curr, dtype=np.int64),
        "pair_slice_next_np":  np.asarray(pair_slice_next, dtype=np.int64),
        "pair_max_slice_np":   np.asarray(pair_max_slice,  dtype=np.int64),
        "num_pairs": int(len(pair_curr_idx)),
    }


def compute_step_delta_norm_stats(full_cache_path: Path, curr_idx: np.ndarray, next_idx: np.ndarray, clamp_value: float) -> dict:
    """Compute the (next - curr) delta statistics from a full SDF cache + pair indices.

    Uses STEP_DELTA_CLIP_PERCENTILE (99.99 by default) and an absolute floor
    STEP_DELTA_CLIP_ABS_MIN to avoid the sparse-delta failure mode where a 99.5-percentile
    clip lands at numerical noise and throws away the actual band signal.
    """
    full_sdf = np.load(full_cache_path, mmap_mode="r")
    curr = np.asarray(full_sdf[curr_idx], dtype=np.float32)
    next_ = np.asarray(full_sdf[next_idx], dtype=np.float32)
    delta = next_ - curr
    delta_flat = delta.reshape(-1)
    abs_delta_flat = np.abs(delta_flat)

    abs_percentile = float(np.percentile(abs_delta_flat, STEP_DELTA_CLIP_PERCENTILE))
    raw_abs_max = float(np.max(abs_delta_flat))
    chosen_clip_abs = max(STEP_DELTA_CLIP_ABS_MIN, abs_percentile, 1e-6)

    base = build_delta_norm_stats_from_array(delta, clamp_value)
    # Override `clip_abs` with the step-aware choice.
    base_clip_abs = float(base["clip_abs"])
    base["clip_abs"] = chosen_clip_abs
    base["step_clip_abs_floor"] = STEP_DELTA_CLIP_ABS_MIN
    base["step_clip_percentile"] = STEP_DELTA_CLIP_PERCENTILE
    base["step_clip_abs_from_percentile"] = abs_percentile
    base["step_clip_abs_raw_max"] = raw_abs_max
    base["legacy_99p5_clip_abs"] = base_clip_abs

    n_total = int(delta_flat.size)
    n_nonzero = int(np.count_nonzero(np.abs(delta_flat) > 1e-9))
    n_above_clip = int(np.count_nonzero(abs_delta_flat > chosen_clip_abs))
    print(
        "Model_B_SDF_onestep step-delta stats: "
        f"n_pixels={n_total:,}, n_nonzero(>1e-9)={n_nonzero:,} ({n_nonzero / max(n_total,1):.6%}), "
        f"abs_max={raw_abs_max:.4e}, abs_p99.99={abs_percentile:.4e}, "
        f"chosen_clip_abs={chosen_clip_abs:.4e} (floor={STEP_DELTA_CLIP_ABS_MIN}), "
        f"n_above_clip={n_above_clip:,} ({n_above_clip / max(n_total,1):.6%})."
    )
    print(
        "  -> Bei diesem clip_abs werden "
        f"{n_above_clip / max(n_total, 1) * 100:.4f}% der Pixel beim Training geclamped. "
        f"Vorher (legacy 99.5) wären es {(abs_delta_flat > base_clip_abs).sum() / max(n_total,1) * 100:.4f}% gewesen."
    )
    return base


def prepare_data_b_onestep():
    """Model B onestep: predict the SDF delta between trajectory slice `t` and `t + STEP_SIZE`.

    Builds one full SDF cache per split (every trajectory slice, not just init/final) and
    pairs (curr, next) via `build_step_pair_indices`. The Dataset class in model.py reads
    SDFs by row index from the full cache rather than from a pair-aligned cache, so disk
    usage stays roughly equal to the data size instead of 2x.
    """
    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_a / "train_test_val_airfoils.pkl")

    # Guard: all 8 condition columns must exist in the pkl.
    required_cols = ["alpha", "cl_con", "area_con", "cd_val"]
    missing = [c for c in required_cols if c not in df_train.columns]
    if missing:
        raise RuntimeError(
            f"model_b_sdf_onestep pipeline: required columns missing from pkl: {missing}. "
            f"Available columns: {sorted(df_train.columns.tolist())}"
        )

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)

    train_idx = build_step_pair_indices(df_train, STEP_SIZE, "train")
    val_idx = build_step_pair_indices(df_val, STEP_SIZE, "val")
    test_idx = build_step_pair_indices(df_test, STEP_SIZE, "test")

    # Build 8D condition vector per pair:
    #   mach, reynolds, cl_target  — static problem spec (from initial row, constant per case)
    #   alpha                      — current AoA per slice (optimization variable, changes!)
    #   progress                   — slice_curr / max_slice in [0, 1]
    #   cl_con                     — optimizer's Cl constraint error (clean, bounded signal)
    #   area_con                   — current area ratio relative to constraint
    #   cd_val                     — drag counts at current slice (winsorized to remove outliers)
    def _progress_col(pairs: dict) -> np.ndarray:
        curr = pairs["pair_slice_curr_np"].astype(np.float32)
        mx = np.maximum(pairs["pair_max_slice_np"].astype(np.float32), 1.0)
        return np.clip(curr / mx, 0.0, 1.0).reshape(-1, 1)

    # Winsorize cd_val using train-set 1st/99th percentiles.
    # Unconverged early iterations can have extreme Cd values that inflate std and
    # make all z-scores near-zero, turning this signal into noise.
    cd_raw_train = train_idx["pair_dynamic_cond_np"][:, 3:4]  # cd_val is column 3
    cd_p01 = float(np.percentile(cd_raw_train, 1))
    cd_p99 = float(np.percentile(cd_raw_train, 99))
    print(f"[cd_val winsorize] p01={cd_p01:.2f}  p99={cd_p99:.2f}  "
          f"raw_mean={float(cd_raw_train.mean()):.2f}  raw_std={float(cd_raw_train.std()):.2f}")

    def _build_raw_cond(pairs: dict) -> np.ndarray:
        static   = pairs["pair_static_cond_np"]            # [mach, reynolds, cl_target]
        dynamic  = pairs["pair_dynamic_cond_np"]            # [alpha, cl_con, area_con, cd_val]
        alpha_col    = dynamic[:, 0:1]
        cl_con_col   = dynamic[:, 1:2]
        area_con_col = dynamic[:, 2:3]
        cd_col       = np.clip(dynamic[:, 3:4], cd_p01, cd_p99)
        progress     = _progress_col(pairs)
        return np.concatenate([static, alpha_col, progress, cl_con_col, area_con_col, cd_col], axis=1)

    c_train_raw_np = _build_raw_cond(train_idx)
    c_val_raw_np   = _build_raw_cond(val_idx)
    c_test_raw_np  = _build_raw_cond(test_idx)

    condition_norm_stats = build_condition_norm_stats(c_train_raw_np)
    c_train_np = apply_condition_norm(c_train_raw_np, condition_norm_stats)
    c_val_np = apply_condition_norm(c_val_raw_np, condition_norm_stats)
    c_test_np = apply_condition_norm(c_test_raw_np, condition_norm_stats)

    spec, spec_dict, spec_key = build_sdf_spec(airfoils_train_np, airfoils_val_np, airfoils_test_np)
    ensure_dir(cache_dir_a)

    # Full SDF cache per split: contains every trajectory slice in the same order as
    # airfoils_<split>_np / df_<split>. The pair indices above index directly into this.
    full_cache_train = load_or_create_sdf_cache(
        cache_dir_a, f"sdf_b_full_step{STEP_SIZE}", "train", airfoils_train_np, spec, spec_key
    )
    full_cache_val = load_or_create_sdf_cache(
        cache_dir_a, f"sdf_b_full_step{STEP_SIZE}", "val", airfoils_val_np, spec, spec_key
    )
    full_cache_test = load_or_create_sdf_cache(
        cache_dir_a, f"sdf_b_full_step{STEP_SIZE}", "test", airfoils_test_np, spec, spec_key
    )

    # ---- Weighted sampler weights (train only) ---------------------------------------
    # Instead of discarding near-zero pairs, we assign them a low sample weight so that
    # the DataLoader's WeightedRandomSampler draws mostly active pairs each epoch while
    # still showing some "no change needed" examples from converged trajectory segments.
    # Active pairs: weight = 1.0.  Near-zero pairs: weight = n_active/n_zero * RATIO.
    # This makes the expected active:zero draw ratio per epoch equal to 1:RATIO.
    _full_sdf_train = np.load(full_cache_train, mmap_mode="r")
    _curr_arr = np.asarray(_full_sdf_train[train_idx["pair_curr_idx_np"]], dtype=np.float32)
    _next_arr = np.asarray(_full_sdf_train[train_idx["pair_next_idx_np"]], dtype=np.float32)
    _delta_max = np.max(np.abs(_next_arr - _curr_arr), axis=(1, 2, 3))
    del _curr_arr, _next_arr
    _active = _delta_max > ZERO_DELTA_FILTER_THRESHOLD
    n_active = int(_active.sum())
    n_total = int(len(_active))
    n_zero = n_total - n_active
    zero_weight = float(n_active) / max(n_zero, 1) * ZERO_PAIR_SAMPLE_RATIO
    pair_sample_weights_train = np.where(_active, 1.0, zero_weight).astype(np.float32)
    num_train_samples_per_epoch = int(n_active * (1 + ZERO_PAIR_SAMPLE_RATIO))
    print(
        f"[train weighted sampler] {n_total} total pairs: {n_active} active "
        f"(|Δ|>{ZERO_DELTA_FILTER_THRESHOLD:.0e}), {n_zero} near-zero. "
        f"zero_weight={zero_weight:.4f}, samples/epoch={num_train_samples_per_epoch} "
        f"(≈{n_active} active + {int(n_active * ZERO_PAIR_SAMPLE_RATIO)} near-zero per epoch)"
    )
    # Delta norm stats and DELTA_CLAMP computed from active pairs only so that near-zero
    # pairs do not drive the clip threshold toward zero.
    _active_curr = train_idx["pair_curr_idx_np"][_active]
    _active_next = train_idx["pair_next_idx_np"][_active]
    # ---------------------------------------------------------------------------------

    # ---- Data-pipeline sanity checks ------------------------------------------------
    def _sanity_check_step_pairs(split_name: str, pairs: dict, full_cache: Path, airfoils_np: np.ndarray):
        slice_curr = pairs["pair_slice_curr_np"]
        slice_next = pairs["pair_slice_next_np"]
        case_nums = pairs["pair_case_nums_np"]
        curr_idx = pairs["pair_curr_idx_np"]
        next_idx = pairs["pair_next_idx_np"]
        n = len(curr_idx)
        diffs = slice_next - slice_curr
        bad_diffs = int(np.count_nonzero(diffs != STEP_SIZE))
        if bad_diffs > 0:
            raise RuntimeError(
                f"[{split_name}] {bad_diffs}/{n} pairs have next-curr != STEP_SIZE — pair builder bug."
            )
        # check curr_idx and next_idx are distinct row indices
        same_row = int(np.count_nonzero(curr_idx == next_idx))
        if same_row > 0:
            raise RuntimeError(
                f"[{split_name}] {same_row}/{n} pairs have curr_idx == next_idx — pair builder bug."
            )
        # check a handful of pairs end-to-end: load curr_sdf / next_sdf and confirm they differ
        full_sdf = np.load(full_cache, mmap_mode="r")
        sample_check_idx = np.linspace(0, n - 1, num=min(5, n), dtype=np.int64)
        print(f"[{split_name}] step-pair sanity (first/mid/last few pairs):")
        for s in sample_check_idx:
            ci = int(curr_idx[s])
            ni = int(next_idx[s])
            curr_sdf = np.asarray(full_sdf[ci], dtype=np.float32)
            next_sdf = np.asarray(full_sdf[ni], dtype=np.float32)
            delta = next_sdf - curr_sdf
            curr_air = airfoils_np[ci]
            next_air = airfoils_np[ni]
            air_dx = float(np.mean((curr_air - next_air) ** 2))
            print(
                f"  pair[{s:6d}]  case={int(case_nums[s])} "
                f"slice {int(slice_curr[s]):3d}->{int(slice_next[s]):3d} (Δslice={int(diffs[s])}) "
                f"|Δ_sdf|.max={float(np.max(np.abs(delta))):.4e}  |Δ_sdf|.mean={float(np.mean(np.abs(delta))):.4e}  "
                f"airfoil_xy_mse(curr,next)={air_dx:.4e}"
            )
        print(
            f"[{split_name}] num_pairs={n}, unique cases={int(np.unique(case_nums).size)}, "
            f"slice_curr in [{int(slice_curr.min())}, {int(slice_curr.max())}], "
            f"slice_next in [{int(slice_next.min())}, {int(slice_next.max())}]."
        )

    _sanity_check_step_pairs("train", train_idx, full_cache_train, airfoils_train_np)
    _sanity_check_step_pairs("val", val_idx, full_cache_val, airfoils_val_np)
    _sanity_check_step_pairs("test", test_idx, full_cache_test, airfoils_test_np)
    # ----------------------------------------------------------------------------------

    delta_norm_stats = compute_step_delta_norm_stats(
        full_cache_train, _active_curr, _active_next, clamp
    )

    return {
        # Airfoils per pair (curr / next), in (x, y) coordinates — used by plotting only.
        "init_airfoils_train_np": airfoils_train_np[train_idx["pair_curr_idx_np"]],
        "target_airfoils_train_np": airfoils_train_np[train_idx["pair_next_idx_np"]],
        "init_airfoils_val_np": airfoils_val_np[val_idx["pair_curr_idx_np"]],
        "target_airfoils_val_np": airfoils_val_np[val_idx["pair_next_idx_np"]],
        "init_airfoils_test_np": airfoils_test_np[test_idx["pair_curr_idx_np"]],
        "target_airfoils_test_np": airfoils_test_np[test_idx["pair_next_idx_np"]],
        # Conditions (z-scored, plus raw for debug).
        "c_train_np": c_train_np,
        "c_val_np": c_val_np,
        "c_test_np": c_test_np,
        "c_train_raw_np": c_train_raw_np,
        "c_val_raw_np": c_val_raw_np,
        "c_test_raw_np": c_test_raw_np,
        "condition_norm_stats": condition_norm_stats,
        # SDF grid + delta normalization.
        "spec": spec,
        "spec_dict": spec_dict,
        "delta_norm_stats": delta_norm_stats,
        # Model B onestep cache layout: full SDF cache + pair row indices.
        "full_cache_train": full_cache_train,
        "full_cache_val": full_cache_val,
        "full_cache_test": full_cache_test,
        "pair_curr_idx_train": train_idx["pair_curr_idx_np"],
        "pair_next_idx_train": train_idx["pair_next_idx_np"],
        "pair_curr_idx_val": val_idx["pair_curr_idx_np"],
        "pair_next_idx_val": val_idx["pair_next_idx_np"],
        "pair_curr_idx_test": test_idx["pair_curr_idx_np"],
        "pair_next_idx_test": test_idx["pair_next_idx_np"],
        # Step metadata.
        "step_size": int(STEP_SIZE),
        "pair_slice_curr_train": train_idx["pair_slice_curr_np"],
        "pair_slice_next_train": train_idx["pair_slice_next_np"],
        "pair_case_nums_train": train_idx["pair_case_nums_np"],
        "pair_slice_curr_val": val_idx["pair_slice_curr_np"],
        "pair_slice_next_val": val_idx["pair_slice_next_np"],
        "pair_slice_curr_test": test_idx["pair_slice_curr_np"],
        "pair_slice_next_test": test_idx["pair_slice_next_np"],
        "pair_counts": {
            "train": train_idx["num_pairs"],
            "val": val_idx["num_pairs"],
            "test": test_idx["num_pairs"],
        },
        # Weighted sampler: per-pair sampling weights (train only) and expected epoch size.
        "pair_sample_weights_train": pair_sample_weights_train,
        "num_train_samples_per_epoch": num_train_samples_per_epoch,
        "n_active_train": n_active,
    }


# Backward-compat alias so downstream code calling prepare_data_a() still works.
prepare_data_a = prepare_data_b_onestep


# Entry point lives in run_pipeline.py. This module only provides prepare_data_b_onestep()
# and the data-building helpers above.
