import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

try:
    if __package__:
        from .components import SDF
        from . import model
    else:
        raise ImportError
except Exception:
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import SDF
    import model


fractions = [100]
repo_root = Path(__file__).resolve().parents[3]
local_root = Path(__file__).resolve().parent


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
cache_dir_a = local_root / "cache"
output_root_a = local_root / "outputs"

batch_size = 32
H = 64
W = 64
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 42


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def calc_polygon_area(points_xy: np.ndarray) -> float:
    pts = np.asarray(points_xy, dtype=np.float32)
    x = pts[0]
    y = pts[1]
    return float(0.5 * abs(np.sum(x[:-1] * y[1:]) + x[-1] * y[0] - np.sum(y[:-1] * x[1:]) - y[-1] * x[0]))


def build_sdf_spec(*airfoil_arrays):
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
        np.load(cache_path, mmap_mode="r")
        return cache_path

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
    return cache_path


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
    init_airfoils_np = airfoils_np[init_idx]
    target_airfoils_np = airfoils_np[final_idx]
    area_initial = np.asarray([calc_polygon_area(init_airfoils_np[i]) for i in range(len(init_airfoils_np))], dtype=np.float32)
    area_target_ratio = df_split.loc[final_idx, "area_target"].to_numpy(dtype=np.float32)
    min_area = (area_target_ratio * area_initial).astype(np.float32)
    conditions_np = np.column_stack(
        [
            df_split.loc[final_idx, "mach"].to_numpy(dtype=np.float32),
            df_split.loc[final_idx, "reynolds"].to_numpy(dtype=np.float32),
            df_split.loc[final_idx, "cl_target"].to_numpy(dtype=np.float32),
            min_area,
        ]
    ).astype(np.float32)

    return {
        "init_airfoils_np": init_airfoils_np,
        "target_airfoils_np": target_airfoils_np,
        "conditions_np": conditions_np,
        "alpha_np": df_split.loc[final_idx, ["alpha"]].to_numpy(dtype=np.float32),
        "area_initial_np": area_initial,
        "min_area_np": min_area,
        "pair_case_nums": pair_rows["case_num"].to_numpy(dtype=np.int64),
        "num_pairs": int(len(pair_rows)),
    }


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

    spec, spec_dict, spec_key = build_sdf_spec(init_airfoils_train_np, target_airfoils_train_np)
    ensure_dir(cache_dir_a)
    cache_init_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_bezierbaseline", "train", init_airfoils_train_np, spec, spec_key)
    cache_target_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_bezierbaseline", "train", target_airfoils_train_np, spec, spec_key)
    cache_init_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_bezierbaseline", "val", init_airfoils_val_np, spec, spec_key)
    cache_target_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_bezierbaseline", "val", target_airfoils_val_np, spec, spec_key)
    cache_init_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a_init_bezierbaseline", "test", init_airfoils_test_np, spec, spec_key)
    cache_target_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a_target_bezierbaseline", "test", target_airfoils_test_np, spec, spec_key)

    return {
        "init_airfoils_train_np": init_airfoils_train_np,
        "target_airfoils_train_np": target_airfoils_train_np,
        "init_airfoils_val_np": init_airfoils_val_np,
        "target_airfoils_val_np": target_airfoils_val_np,
        "init_airfoils_test_np": init_airfoils_test_np,
        "target_airfoils_test_np": target_airfoils_test_np,
        "c_train_np": train_pairs["conditions_np"],
        "c_val_np": val_pairs["conditions_np"],
        "c_test_np": test_pairs["conditions_np"],
        "alpha_train_np": train_pairs["alpha_np"],
        "alpha_val_np": val_pairs["alpha_np"],
        "alpha_test_np": test_pairs["alpha_np"],
        "area_initial_train_np": train_pairs["area_initial_np"],
        "area_initial_val_np": val_pairs["area_initial_np"],
        "area_initial_test_np": test_pairs["area_initial_np"],
        "min_area_train_np": train_pairs["min_area_np"],
        "min_area_val_np": val_pairs["min_area_np"],
        "min_area_test_np": test_pairs["min_area_np"],
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_init_train": cache_init_train,
        "cache_target_train": cache_target_train,
        "cache_init_val": cache_init_val,
        "cache_target_val": cache_target_val,
        "cache_init_test": cache_init_test,
        "cache_target_test": cache_target_test,
    }


def main():
    prepared_a = prepare_data_a()
    for fraction in fractions:
        print(f"\nRunning isolated Kandidat 1 Bezier baseline fraction {fraction}%")
        model.DATA_DIR = str(data_dir_a)
        model.CACHE_DIR = str(cache_dir_a)
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model.SEED = seed
        model.BATCH_SIZE = batch_size
        model.main(prepared_a)
        print(f"Isolated Kandidat 1 Bezier baseline output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
