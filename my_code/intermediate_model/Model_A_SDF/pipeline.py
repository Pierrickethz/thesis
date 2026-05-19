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
cache_dir_a = repo_root / "my_code" / "cache" / "Model_A_SDF"
output_root_a = repo_root / "outputs" / "Model_A_SDF"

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


CONDITION_NAMES = ["mach", "reynolds", "cl_target", "alpha"]


def build_condition_norm_stats(c_train: np.ndarray) -> dict:
    """Compute per-channel z-score statistics from the train split.

    Channels with zero variance (e.g. alpha is a constant 2.5 in this dataset) keep
    std=1 so that standardization is a centering-only operation and never divides by 0.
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


def build_delta_norm_stats(init_cache_path: Path, target_cache_path: Path, clamp_value: float):
    init_sdf = np.load(init_cache_path, mmap_mode="r")
    target_sdf = np.load(target_cache_path, mmap_mode="r")
    delta = np.asarray(target_sdf - init_sdf, dtype=np.float32)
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


def prepare_data_a():
    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_a / "train_test_val_airfoils.pkl")

    train_pairs = build_model_a_pairs(df_train, airfoils_train, "train")
    val_pairs = build_model_a_pairs(df_val, airfoils_val, "val")
    test_pairs = build_model_a_pairs(df_test, airfoils_test, "test")

    init_airfoils_train_np = train_pairs["init_airfoils_np"]
    target_airfoils_train_np = train_pairs["target_airfoils_np"]
    init_airfoils_val_np = val_pairs["init_airfoils_np"]
    target_airfoils_val_np = val_pairs["target_airfoils_np"]
    init_airfoils_test_np = test_pairs["init_airfoils_np"]
    target_airfoils_test_np = test_pairs["target_airfoils_np"]
    c_train_raw_np = train_pairs["conditions_np"]
    c_val_raw_np = val_pairs["conditions_np"]
    c_test_raw_np = test_pairs["conditions_np"]

    # Z-score the conditioning vector using train-split statistics. Raw values span
    # mach ~ O(1), reynolds ~ 10^6, cl_target ~ O(1), alpha = constant 2.5 here. Without
    # standardization, reynolds takes 100% of the variance through the first Linear(4, *)
    # layer and the rest of the channels never reach the network (see diagnose_conditioning.py).
    condition_norm_stats = build_condition_norm_stats(c_train_raw_np)
    c_train_np = apply_condition_norm(c_train_raw_np, condition_norm_stats)
    c_val_np = apply_condition_norm(c_val_raw_np, condition_norm_stats)
    c_test_np = apply_condition_norm(c_test_raw_np, condition_norm_stats)

    spec, spec_dict, spec_key = build_sdf_spec(init_airfoils_train_np, target_airfoils_train_np)
    ensure_dir(cache_dir_a)

    cache_init_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_new", "train", init_airfoils_train_np, spec, spec_key)
    cache_target_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_new", "train", target_airfoils_train_np, spec, spec_key)
    cache_init_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_new", "val", init_airfoils_val_np, spec, spec_key)
    cache_target_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_new", "val", target_airfoils_val_np, spec, spec_key)
    cache_init_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_new", "test", init_airfoils_test_np, spec, spec_key)
    cache_target_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_new", "test", target_airfoils_test_np, spec, spec_key)
    delta_norm_stats = build_delta_norm_stats(cache_init_train, cache_target_train, clamp)

    return {
        "init_airfoils_train_np": init_airfoils_train_np,
        "target_airfoils_train_np": target_airfoils_train_np,
        "init_airfoils_val_np": init_airfoils_val_np,
        "target_airfoils_val_np": target_airfoils_val_np,
        "init_airfoils_test_np": init_airfoils_test_np,
        "target_airfoils_test_np": target_airfoils_test_np,
        "c_train_np": c_train_np,  # z-scored conditions, train statistics
        "c_val_np": c_val_np,
        "c_test_np": c_test_np,
        "c_train_raw_np": c_train_raw_np,  # untouched conditions, kept for logging/debug only
        "c_val_raw_np": c_val_raw_np,
        "c_test_raw_np": c_test_raw_np,
        "condition_norm_stats": condition_norm_stats,
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_init_train": cache_init_train,
        "cache_target_train": cache_target_train,
        "cache_init_val": cache_init_val,
        "cache_target_val": cache_target_val,
        "cache_init_test": cache_init_test,
        "cache_target_test": cache_target_test,
        "delta_norm_stats": delta_norm_stats,
        "pair_counts": {
            "train": train_pairs["num_pairs"],
            "val": val_pairs["num_pairs"],
            "test": test_pairs["num_pairs"],
        },
    }


# Entry point lives in run_pipeline.py. This module only provides prepare_data_a()
# and the data-building helpers above.
