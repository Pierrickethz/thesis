import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from components import SDF
from models import model_a as model_a
from models import model_b as model_b
from plotting.pipeline_plots import cleanup_individual_plots, plot_image_overview, plot_loss_overview


fractions = [100, 75, 50, 25, 10]

repo_root = Path(__file__).resolve().parent.parent.parent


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
cache_dir_a = repo_root / "my_code" / "cache" / "sdf_a"
output_root_a = repo_root / "outputs" / "model_a"

data_dir_b = data_dir_a
cache_dir_b = repo_root / "my_code" / "cache" / "sdf_b"
output_root_b = repo_root / "outputs" / "model_b"

force_train = True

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
keep_individual_diffusion_plots = False
init_noise_std_frac_b = 0.15

run_model_a = True
run_model_b = True
run_model_c = False #not ready yet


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


def prepare_data_a():
    model_a.set_seed(seed)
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
    model_a.ensure_dir(cache_dir_a)

    cache_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "train", airfoils_train_np, spec, spec_key)
    cache_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "val", airfoils_val_np, spec, spec_key)
    cache_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "test", airfoils_test_np, spec, spec_key)

    return {
        "airfoils_train_np": airfoils_train_np, #raw (x,y)
        "airfoils_val_np": airfoils_val_np,
        "airfoils_test_np": airfoils_test_np,
        "c_train_np": c_train_np, #conditions(mach,rey)
        "c_val_np": c_val_np,
        "c_test_np": c_test_np,
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_train": cache_train, #directions to sdf
        "cache_val": cache_val,
        "cache_test": cache_test,
    }


def prepare_data_b():
    model_b.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_b / "train_test_val_airfoils.pkl")
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)
    c_train_np = df_train[condition_cols].to_numpy(dtype=np.float32)
    c_val_np = df_val[condition_cols].to_numpy(dtype=np.float32)
    c_test_np = df_test[condition_cols].to_numpy(dtype=np.float32)

    spec, spec_dict, spec_key = build_sdf_spec(airfoils_train_np)
    model_b.ensure_dir(cache_dir_a)
    model_b.ensure_dir(cache_dir_b)

    cache_train = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "train", airfoils_train_np, spec, spec_key)
    cache_val = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "val", airfoils_val_np, spec, spec_key)
    cache_test = load_or_create_sdf_cache(cache_dir_a, "sdf_a", "test", airfoils_test_np, spec, spec_key)

    #these we need to gnerate init in first place 
    sdf_train_np = np.asarray(np.load(cache_train, mmap_mode="r"), dtype=np.float32)
    sdf_val_np = np.asarray(np.load(cache_val, mmap_mode="r"), dtype=np.float32)
    sdf_test_np = np.asarray(np.load(cache_test, mmap_mode="r"), dtype=np.float32)

    rng_train = np.random.RandomState(seed + 101)
    rng_val = np.random.RandomState(seed + 102)
    rng_test = np.random.RandomState(seed + 103)

    init_train_sdf_np = create_noisy_initial_sdf(sdf_train_np, rng_train, clamp, init_noise_std_frac_b)
    init_val_sdf_np = create_noisy_initial_sdf(sdf_val_np, rng_val, clamp, init_noise_std_frac_b)
    init_test_sdf_np = create_noisy_initial_sdf(sdf_test_np, rng_test, clamp, init_noise_std_frac_b)

    return {
        "airfoils_train_np": airfoils_train_np, #raw (x,y) data
        "airfoils_val_np": airfoils_val_np,
        "airfoils_test_np": airfoils_test_np,
        "c_train_np": c_train_np, #conditions (mach,rey,...)
        "c_val_np": c_val_np,
        "c_test_np": c_test_np,
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_train": cache_train, #direction to cache files of sdf
        "cache_val": cache_val,
        "cache_test": cache_test,
        "sdf_train_np": sdf_train_np, #sdf files from cache
        "sdf_val_np": sdf_val_np,
        "sdf_test_np": sdf_test_np,
        "init_train_sdf_np": init_train_sdf_np, #initial noised sdf
        "init_val_sdf_np": init_val_sdf_np,
        "init_test_sdf_np": init_test_sdf_np,
    }


def run_model_a_pipeline(prepared_a):
    for fraction in fractions:
        print(f"\nRunning Model A fraction {fraction}%")
        model_a.DATA_DIR = str(data_dir_a)
        model_a.CACHE_DIR = str(cache_dir_a)
        model_a.TRAIN_FRACTION = fraction
        model_a.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model_a.CHECKPOINT_DIR = str(repo_root / "checkpoints" / "model_a" / f"frac{fraction}")
        model_a.SEED = seed
        model_a.BATCH_SIZE = batch_size
        model_a.EPOCHS = epochs
        model_a.LR = lr
        model_a.H = H
        model_a.W = W
        model_a.T = T
        model_a.CLAMP = clamp
        model_a.PAD_X_FRAC = pad_x_frac
        model_a.PAD_Y_FRAC = pad_y_frac
        model_a.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
        model_a.FORCE_TRAIN = force_train
        model_a.SAVE_TRAINING_PLOTS = False
        model_a.SAVE_DIFFUSION_PLOTS = True
        model_a.main(prepared_a)

    plot_loss_overview(
        output_root_a,
        fractions,
        history_filename="training_history_a.json",
        test_filename="test_noise_metrics_a.json",
        save_name="loss_overview_a.png",
    )
    plot_image_overview(output_root_a, fractions, "forward_diffusion_sdf_a.png", "forward_overview_a.png")
    plot_image_overview(output_root_a, fractions, "reverse_diffusion_sdf_a.png", "reverse_overview_a.png")
    plot_image_overview(output_root_a, fractions, "true_vs_generated_airfoils_a.png", "true_vs_generated_overview_a.png")
    cleanup_individual_plots(
        output_root_a,
        fractions,
        keep_individual_diffusion_plots,
        plot_names=[
            "forward_diffusion_sdf_a.png",
            "reverse_diffusion_sdf_a.png",
            "true_vs_generated_airfoils_a.png",
            "train_val_test_log_a.png",
        ],
    )


def run_model_b_pipeline(prepared_b):
    for fraction in fractions:
        print(f"\nRunning Model B fraction {fraction}%")
        model_b.OPT_DATA_DIR = str(data_dir_b)
        model_b.CACHE_DIR = str(cache_dir_b)
        model_b.TRAIN_FRACTION = fraction
        model_b.OUTPUT_DIR = str(output_root_b / f"frac{fraction}")
        model_b.CHECKPOINT_DIR = str(repo_root / "checkpoints" / "model_b" / f"frac{fraction}")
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
        model_b.main(prepared_b)

    plot_loss_overview(
        output_root_b,
        fractions,
        history_filename="training_history_b.json",
        test_filename="test_noise_metrics_b.json",
        save_name="loss_overview_b.png",
    )
    plot_image_overview(output_root_b, fractions, "forward_diffusion_sdf_b.png", "forward_overview_b.png")
    plot_image_overview(output_root_b, fractions, "reverse_diffusion_sdf_b.png", "reverse_overview_b.png")
    plot_image_overview(output_root_b, fractions, "true_vs_generated_airfoils_b.png", "true_vs_generated_overview_b.png")
    cleanup_individual_plots(
        output_root_b,
        fractions,
        keep_individual_diffusion_plots,
        plot_names=[
            "forward_diffusion_sdf_b.png",
            "reverse_diffusion_sdf_b.png",
            "true_vs_generated_airfoils_b.png",
            "train_val_test_log_b.png",
        ],
    )


def run_model_c_pipeline():
    print("Model C pipeline placeholder: not implemented yet.")


def main():
    if run_model_a:
        prepared_a = prepare_data_a()
        run_model_a_pipeline(prepared_a)

    if run_model_b:
        prepared_b = prepare_data_b()
        run_model_b_pipeline(prepared_b)

    if run_model_c:
        run_model_c_pipeline()


if __name__ == "__main__":
    main()
