
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

if __package__:
    from .components import strip_sdf
    from . import model
else:
    import sys
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from components import strip_sdf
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
cache_dir_a = repo_root / "my_code" / "cache" / "model_kandidat1_1_strip_sdf"
output_root_a = repo_root / "outputs" / "model_kandidat1_1_strip_sdf"

batch_size = 32
epochs = 200
t_a = 150
lr = 5e-4
N_STRIPS = 128
T = 150
seed = 42
strip_cache_chunk_size = 1024

def build_strip_spec(*airfoil_arrays):
    if len(airfoil_arrays) == 0:
        raise ValueError("build_strip_spec requires at least one airfoil array.")
    airfoil_arrays = [np.asarray(arr, dtype=np.float32) for arr in airfoil_arrays]
    merged = np.concatenate(airfoil_arrays, axis=2) if len(airfoil_arrays) > 1 else airfoil_arrays[0]
    xmin = float(max(0.0, merged[:, 0, :].min()))
    xmax = float(min(1.0, merged[:, 0, :].max()))
    ymin = float(merged[:, 1, :].min())
    ymax = float(merged[:, 1, :].max())
    pad_y = 0.10 * (ymax - ymin + 1e-9)
    spec = strip_sdf.StripSpec(
        n_strips=N_STRIPS,
        x_min=0.0,
        x_max=1.0,
        y_min=ymin - pad_y,
        y_max=ymax + pad_y,
    )
    spec_dict = {
        "n_strips": N_STRIPS,
        "x_min": float(spec.x_min),
        "x_max": float(spec.x_max),
        "y_min": float(spec.y_min),
        "y_max": float(spec.y_max),
    }
    spec_key = hashlib.md5(json.dumps(spec_dict, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    return spec, spec_dict, spec_key

def load_or_create_strip_cache(cache_dir, prefix, split_name, airfoils_np, spec, spec_key):
    cache_path = cache_dir / f"{prefix}_{split_name}_{spec.n_strips}_{spec_key}.npy"
    if cache_path.exists():
        strip_np = np.load(cache_path, mmap_mode="r")
        print(f"loaded {split_name} strips: {strip_np.shape}")
    else:
        n_samples = int(airfoils_np.shape[0])
        strip_np = np.lib.format.open_memmap(
            cache_path, mode="w+", dtype=np.float32, shape=(n_samples, 2, spec.n_strips)
        )
        for start in range(0, n_samples, strip_cache_chunk_size):
            end = min(start + strip_cache_chunk_size, n_samples)
            strip_np[start:end] = strip_sdf.batch_airfoils_to_strip(airfoils_np[start:end], spec, verbose=False)
            strip_np.flush()
        strip_np = np.load(cache_path, mmap_mode="r")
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
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    return {
        "init_airfoils_np": airfoils_np[init_idx],
        "target_airfoils_np": airfoils_np[final_idx],
        "conditions_np": df_split.loc[final_idx, condition_cols].to_numpy(dtype=np.float32),
        "pair_case_nums": pair_rows["case_num"].to_numpy(dtype=np.int64),
        "num_pairs": int(len(pair_rows)),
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

    spec, spec_dict, spec_key = build_strip_spec(init_airfoils_train_np, target_airfoils_train_np)
    ensure_dir(cache_dir_a)

    cache_init_train = load_or_create_strip_cache(cache_dir_a, "strip_a_init", "train", init_airfoils_train_np, spec, spec_key)
    cache_target_train = load_or_create_strip_cache(cache_dir_a, "strip_a_target", "train", target_airfoils_train_np, spec, spec_key)
    cache_init_val = load_or_create_strip_cache(cache_dir_a, "strip_a_init", "val", init_airfoils_val_np, spec, spec_key)
    cache_target_val = load_or_create_strip_cache(cache_dir_a, "strip_a_target", "val", target_airfoils_val_np, spec, spec_key)
    cache_init_test = load_or_create_strip_cache(cache_dir_a, "strip_a_init", "test", init_airfoils_test_np, spec, spec_key)
    cache_target_test = load_or_create_strip_cache(cache_dir_a, "strip_a_target", "test", target_airfoils_test_np, spec, spec_key)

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
        print(f"\\nRunning strip-sdf model fraction {fraction}%")
        model.DATA_DIR = str(data_dir_a)
        model.CACHE_DIR = str(cache_dir_a)
        model.DEVICE = "cpu"
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model.CHECKPOINT_DIR = str(Path(repo_root) / "my_code" / "checkpoints" / "model_kandidat1_1_strip_sdf")
        model.SEED = seed
        model.BATCH_SIZE = batch_size
        model.N_STRIPS = N_STRIPS
        model.EPOCHS = epochs
        model.LR = lr
        model.T = t_a
        model.main(prepared_a)
        print(f"Strip-SDF output: {Path(model.OUTPUT_DIR)}")

if __name__ == "__main__":
    main()
