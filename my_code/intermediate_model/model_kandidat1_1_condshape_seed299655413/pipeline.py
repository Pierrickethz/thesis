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


fractions = [100]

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
cache_dir_a = repo_root / "my_code" / "cache" / "model_kandidat1_1"
output_root_a = repo_root / "outputs" / "model_kandidat1_1_condshape_seed299655413"

force_train = True

batch_size = 32
epochs = 200
epochs_a = 200
t_a = 150
lr = 4e-4
H = 64
W = 64
T = 150
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 299655413

condition_cols_a = [
    "mach",
    "reynolds",
    "cl_target",
    "alpha",
    "area_target",
    "area_initial",
    "delta_area",
    "init_max_thickness",
    "init_x_max_thickness",
    "init_max_camber_abs",
    "init_x_max_camber_abs",
    "init_le_thickness_mean",
    "init_front_thickness",
    "init_mid_thickness",
    "init_rear_thickness",
]


def split_upper_lower(points_xy, x_min=0.0, x_max=1.0, tol=1e-3):
    if points_xy is None or points_xy.shape[1] < 20:
        return None

    x = points_xy[0]
    y = points_xy[1]

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None

    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    x_unique = []
    y_upper = []
    y_lower = []

    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and abs(x[j] - x[i]) < tol:
            j += 1
        xs = x[i:j]
        ys = y[i:j]
        x_unique.append(xs.mean())
        y_upper.append(np.max(ys))
        y_lower.append(np.min(ys))
        i = j

    x_unique = np.asarray(x_unique, dtype=np.float32)
    y_upper = np.asarray(y_upper, dtype=np.float32)
    y_lower = np.asarray(y_lower, dtype=np.float32)

    mask = (x_unique >= x_min) & (x_unique <= x_max)
    x_unique = x_unique[mask]
    y_upper = y_upper[mask]
    y_lower = y_lower[mask]

    if len(x_unique) < 20:
        return None

    return x_unique, y_upper, y_lower


def airfoil_statistics(points_xy, le_x_threshold=0.10):
    split = split_upper_lower(points_xy)
    if split is None:
        return None

    x, yu, yl = split
    thickness = yu - yl
    camber = 0.5 * (yu + yl)

    if len(x) < 5:
        return None

    max_thickness = float(np.max(thickness))
    x_max_thickness = float(x[np.argmax(thickness)])
    max_camber_abs = float(np.max(np.abs(camber)))
    x_max_camber_abs = float(x[np.argmax(np.abs(camber))])

    le_mask = x <= le_x_threshold
    if np.sum(le_mask) >= 3:
        le_thickness_mean = float(np.mean(thickness[le_mask]))
    else:
        le_thickness_mean = np.nan

    n = len(x)
    front_end = max(1, int(round(0.30 * n)))
    mid_end = max(front_end + 1, int(round(0.70 * n)))
    front_thickness = float(np.mean(thickness[:front_end]))
    mid_thickness = float(np.mean(thickness[front_end:mid_end]))
    rear_thickness = float(np.mean(thickness[mid_end:]))

    return {
        "init_max_thickness": max_thickness,
        "init_x_max_thickness": x_max_thickness,
        "init_max_camber_abs": max_camber_abs,
        "init_x_max_camber_abs": x_max_camber_abs,
        "init_le_thickness_mean": le_thickness_mean,
        "init_front_thickness": front_thickness,
        "init_mid_thickness": mid_thickness,
        "init_rear_thickness": rear_thickness,
    }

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

#returns the path of stored cache (sdf bundle)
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
    final_target_df = df_split.loc[final_idx, ["mach", "reynolds", "cl_target", "alpha", "area_target"]].reset_index(drop=True)
    init_state_df = df_split.loc[init_idx, ["area_initial"]].reset_index(drop=True)
    init_geom_rows = []
    for idx in init_idx:
        stats = airfoil_statistics(airfoils_np[idx])
        if stats is None:
            raise RuntimeError(f"Failed to compute init geometry stats for split '{split_name}' row {idx}.")
        init_geom_rows.append(stats)
    init_geom_df = pd.DataFrame(init_geom_rows)
    conditions_df = pd.concat([final_target_df, init_state_df, init_geom_df], axis=1)
    conditions_df["delta_area"] = conditions_df["area_target"] - conditions_df["area_initial"]
    conditions_df = conditions_df[condition_cols_a]

    return {
        "init_airfoils_np": airfoils_np[init_idx],
        "target_airfoils_np": airfoils_np[final_idx],
        "conditions_np": conditions_df.to_numpy(dtype=np.float32),
        "condition_cols": list(condition_cols_a),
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
    c_train_np = train_pairs["conditions_np"]
    c_val_np = val_pairs["conditions_np"]
    c_test_np = test_pairs["conditions_np"]
    print(f"[CONDSHAPE] condition columns: {condition_cols_a}")
    print(f"[CONDSHAPE] condition shapes train={c_train_np.shape} val={c_val_np.shape} test={c_test_np.shape}")

    spec, spec_dict, spec_key = build_sdf_spec(init_airfoils_train_np, target_airfoils_train_np)
    ensure_dir(cache_dir_a)

    cache_init_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_new", "train", init_airfoils_train_np, spec, spec_key)
    cache_target_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_new", "train", target_airfoils_train_np, spec, spec_key)
    cache_init_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_new", "val", init_airfoils_val_np, spec, spec_key)
    cache_target_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_new", "val", target_airfoils_val_np, spec, spec_key)
    cache_init_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_new", "test", init_airfoils_test_np, spec, spec_key)
    cache_target_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_new", "test", target_airfoils_test_np, spec, spec_key)

    return {
        "init_airfoils_train_np": init_airfoils_train_np,
        "target_airfoils_train_np": target_airfoils_train_np,
        "init_airfoils_val_np": init_airfoils_val_np,
        "target_airfoils_val_np": target_airfoils_val_np,
        "init_airfoils_test_np": init_airfoils_test_np,
        "target_airfoils_test_np": target_airfoils_test_np,
        "c_train_np": c_train_np,
        "c_val_np": c_val_np,
        "c_test_np": c_test_np,
        "condition_cols": list(condition_cols_a),
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_init_train": cache_init_train,
        "cache_target_train": cache_target_train,
        "cache_init_val": cache_init_val,
        "cache_target_val": cache_target_val,
        "cache_init_test": cache_init_test,
        "cache_target_test": cache_target_test,
        "pair_counts": {
            "train": train_pairs["num_pairs"],
            "val": val_pairs["num_pairs"],
            "test": test_pairs["num_pairs"],
        },
    }


def main():
    prepared_a = prepare_data_a()

    for fraction in fractions:
        print(f"\nRunning isolated Kandidat 1 condshape seed299655413 fraction {fraction}%")
        model.DATA_DIR = str(data_dir_a)
        model.CACHE_DIR = str(cache_dir_a)
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model.CHECKPOINT_DIR = str(repo_root / "my_code" / "checkpoints" / "model_kandidat1_1_condshape_seed299655413")
        model.SEED = seed
        model.BATCH_SIZE = batch_size
        model.H = H
        model.W = W
        model.T = t_a
        model.CLAMP = clamp
        model.PAD_X_FRAC = pad_x_frac
        model.PAD_Y_FRAC = pad_y_frac
        model.FORCE_TRAIN = True
        model.SAVE_TRAINING_PLOTS = False
        model.SAVE_DIFFUSION_PLOTS = True
        model.SAVE_AE_CHECKPOINT = True
        model.SAVE_DIFFUSION_CHECKPOINT = True
        model.main(prepared_a)
        print(f"Isolated Kandidat 1 condshape seed299655413 output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
