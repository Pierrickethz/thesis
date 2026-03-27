import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from components import SDF
from models import model_b


fractions = [100]

repo_root = Path(__file__).resolve().parent.parent.parent


def resolve_existing_dir(*candidates):
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


data_dir_b = resolve_existing_dir(
    "/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data",
    repo_root / "external" / "OptimizingDiffusionSciTech2024-main" / "data" / "biased_data",
)
cache_dir_b = repo_root / "my_code" / "cache" / "sdf_b_onestep"
output_root_b = repo_root / "outputs" / "model_b_onestep"

force_train = True

batch_size = 32
epochs = 160
lr = 3e-4
H = 64
W = 64
T = 150
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 42


def build_sdf_spec(*airfoil_arrays):
    if len(airfoil_arrays) == 0:
        raise ValueError("build_sdf_spec requires at least one airfoil array.")

    airfoil_arrays = [np.asarray(arr, dtype=np.float32) for arr in airfoil_arrays]
    merged = np.concatenate(airfoil_arrays, axis=2) if len(airfoil_arrays) > 1 else airfoil_arrays[0]

    xmin = float(merged[:, 0, :].min())
    xmax = float(merged[:, 0, :].max())
    ymin = float(merged[:, 1, :].min())
    ymax = float(merged[:, 1, :].max())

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


def load_or_create_sdf_cache(cache_dir, prefix, split_name, airfoils_np, spec, spec_key):
    cache_path = cache_dir / f"{prefix}_{split_name}_{H}x{W}_cl{clamp}_{spec_key}.npy"
    if cache_path.exists():
        sdf_np = np.load(cache_path, mmap_mode="r")
        print(f"loaded {split_name} sdf: {sdf_np.shape}")
    else:
        n_samples = int(airfoils_np.shape[0])
        sdf_np = np.lib.format.open_memmap(
            cache_path,
            mode="w+",
            dtype=np.float32,
            shape=(n_samples, 1, spec.H, spec.W),
        )
        for start in range(0, n_samples, sdf_cache_chunk_size):
            end = min(start + sdf_cache_chunk_size, n_samples)
            sdf_np[start:end] = SDF.batch_airfoils_to_sdf(airfoils_np[start:end], spec, verbose=False)
            sdf_np.flush()
        sdf_np = np.load(cache_path, mmap_mode="r")
    return cache_path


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
    case_final_conditions = []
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
            final_idx = int(final_row["_row_idx"])
        else:
            final_idx = slice_to_row[int(slices[-1])]

        if start_idx is None or first_next_idx is None or final_idx is None:
            continue

        case_start_idx.append(start_idx)
        case_first_next_idx.append(first_next_idx)
        case_first_pair_idx.append(first_pair_idx)
        case_final_idx.append(final_idx)
        case_conditions.append(df_split.loc[start_idx, condition_cols].to_numpy(dtype=np.float32))
        case_final_conditions.append(df_split.loc[first_next_idx, condition_cols].to_numpy(dtype=np.float32))
        case_inference_steps.append(1)
        case_nums.append(int(case_num))

    if len(pair_curr_idx) == 0:
        raise RuntimeError(f"No Model B trajectory pairs found in split '{split_name}'.")

    case_conditions_np = np.asarray(case_conditions, dtype=np.float32) if case_conditions else np.zeros((0, len(condition_cols)), dtype=np.float32)
    case_final_conditions_np = np.asarray(case_final_conditions, dtype=np.float32) if case_final_conditions else np.zeros((0, len(condition_cols)), dtype=np.float32)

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
        "case_final_sdf_np": np.asarray(sdf_np[case_first_next_idx], dtype=np.float32),
        "case_first_pair_idx_np": np.asarray(case_first_pair_idx, dtype=np.int64),
        "case_conditions_np": case_conditions_np,
        "case_final_conditions_np": case_final_conditions_np,
        "case_inference_steps_np": np.asarray(case_inference_steps, dtype=np.int64),
        "case_nums_np": np.asarray(case_nums, dtype=np.int64),
        "num_pairs": int(len(pair_curr_idx)),
        "num_cases": int(len(case_nums)),
    }


def prepare_data_b():
    model_b.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_b / "train_test_val_airfoils.pkl")

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)

    spec, spec_dict, spec_key = build_sdf_spec(airfoils_train_np)
    model_b.ensure_dir(cache_dir_b)

    cache_train = load_or_create_sdf_cache(cache_dir_b, "sdf_b_onestep", "train", airfoils_train_np, spec, spec_key)
    cache_val = load_or_create_sdf_cache(cache_dir_b, "sdf_b_onestep", "val", airfoils_val_np, spec, spec_key)
    cache_test = load_or_create_sdf_cache(cache_dir_b, "sdf_b_onestep", "test", airfoils_test_np, spec, spec_key)

    sdf_train_np = np.asarray(np.load(cache_train, mmap_mode="r"), dtype=np.float32)
    sdf_val_np = np.asarray(np.load(cache_val, mmap_mode="r"), dtype=np.float32)
    sdf_test_np = np.asarray(np.load(cache_test, mmap_mode="r"), dtype=np.float32)

    train_trajectory = build_model_b_trajectory_data(df_train, sdf_train_np, model_b.STEP_COMPRESSION, "train")
    val_trajectory = build_model_b_trajectory_data(df_val, sdf_val_np, model_b.STEP_COMPRESSION, "val")
    test_trajectory = build_model_b_trajectory_data(df_test, sdf_test_np, model_b.STEP_COMPRESSION, "test")

    return {
        "airfoils_train_np": airfoils_train_np,
        "airfoils_val_np": airfoils_val_np,
        "airfoils_test_np": airfoils_test_np,
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_train": cache_train,
        "cache_val": cache_val,
        "cache_test": cache_test,
        "sdf_train_np": sdf_train_np,
        "sdf_val_np": sdf_val_np,
        "sdf_test_np": sdf_test_np,
        "train_trajectory": train_trajectory,
        "val_trajectory": val_trajectory,
        "test_trajectory": test_trajectory,
    }


def main():
    prepared_b = prepare_data_b()

    for fraction in fractions:
        print(f"\nRunning Model B one-step fraction {fraction}%")
        model_b.OPT_DATA_DIR = str(data_dir_b)
        model_b.CACHE_DIR = str(cache_dir_b)
        model_b.TRAIN_FRACTION = fraction
        model_b.OUTPUT_DIR = str(output_root_b / f"frac{fraction}")
        model_b.CHECKPOINT_DIR = None
        model_b.SEED = seed
        model_b.BATCH_SIZE = batch_size
        model_b.EPOCHS = epochs
        model_b.LR = lr
        model_b.H = H
        model_b.W = W
        model_b.T = T
        model_b.CLAMP = clamp
        model_b.PAD_X_FRAC = pad_x_frac
        model_b.PAD_Y_FRAC = pad_y_frac
        model_b.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
        model_b.FORCE_TRAIN = force_train
        model_b.SAVE_TRAINING_PLOTS = False
        model_b.SAVE_DIFFUSION_PLOTS = True
        model_b.SAVE_AE_CHECKPOINT = False
        model_b.SAVE_DIFFUSION_CHECKPOINT = False
        model_b.MAX_INFERENCE_STEPS = 1
        model_b.FORWARD_PLOT_IDX = 51
        model_b.ANALYSIS_SAMPLE_IDX = 51
        print(
            f"Model B one-step config: epochs={model_b.EPOCHS}, T={model_b.T}, H={model_b.H}, W={model_b.W}, "
            f"step_compression={model_b.STEP_COMPRESSION}, max_inference_steps={model_b.MAX_INFERENCE_STEPS}, "
            f"analysis_idx={model_b.ANALYSIS_SAMPLE_IDX}"
        )
        model_b.main(prepared_b)
        print(f"Model B one-step plots saved to: {Path(model_b.OUTPUT_DIR) / 'plots'}")


if __name__ == "__main__":
    main()
