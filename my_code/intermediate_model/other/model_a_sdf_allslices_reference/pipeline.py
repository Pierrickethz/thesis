import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import model
from components import SDF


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
cache_dir_a = repo_root / "my_code" / "cache" / "sdf_a_allslices_reference"
output_root_a = local_root / "outputs"

batch_size = 32
epochs = 100
lr = 1e-4
H = 32
W = 32
T = 1000
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 42
force_train = True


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
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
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


def prepare_data_a():
    model.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_a / "train_test_val_airfoils.pkl")
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)
    c_train_np = df_train[condition_cols].to_numpy(dtype=np.float32)
    c_val_np = df_val[condition_cols].to_numpy(dtype=np.float32)
    c_test_np = df_test[condition_cols].to_numpy(dtype=np.float32)

    spec, spec_dict, spec_key = build_sdf_spec(airfoils_train_np)

    cache_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "train", airfoils_train_np, spec, spec_key)
    cache_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "val", airfoils_val_np, spec, spec_key)
    cache_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "test", airfoils_test_np, spec, spec_key)

    return {
        "airfoils_train_np": airfoils_train_np,
        "airfoils_val_np": airfoils_val_np,
        "airfoils_test_np": airfoils_test_np,
        "c_train_np": c_train_np,
        "c_val_np": c_val_np,
        "c_test_np": c_test_np,
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_train": cache_train,
        "cache_val": cache_val,
        "cache_test": cache_test,
    }


def main():
    prepared_a = prepare_data_a()
    for fraction in fractions:
        print(f"\nRunning model_a_sdf_allslices_reference fraction {fraction}%")
        model.DATA_DIR = str(data_dir_a)
        model.CACHE_DIR = str(cache_dir_a)
        model.TRAIN_FRACTION = fraction
        model.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model.CHECKPOINT_DIR = str(local_root / "checkpoints" / f"frac{fraction}")
        model.AE_CHECKPOINT_DIR = str(local_root / "checkpoint_ae")
        model.DDM_CHECKPOINT_DIR = str(local_root / "checkpoint_ddm")
        model.SEED = seed
        model.BATCH_SIZE = batch_size
        model.EPOCHS = epochs
        model.LR = lr
        model.H = H
        model.W = W
        model.T = T
        model.CLAMP = clamp
        model.PAD_X_FRAC = pad_x_frac
        model.PAD_Y_FRAC = pad_y_frac
        model.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
        model.FORCE_TRAIN = force_train
        model.SAVE_TRAINING_PLOTS = False
        model.SAVE_DIFFUSION_PLOTS = True
        model.main(prepared_a)
        print(f"model_a_sdf_allslices_reference output: {Path(model.OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
