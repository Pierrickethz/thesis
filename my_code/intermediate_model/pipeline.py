import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from components import SDF
from models import model_a as model_a_module
from models import model_b as model_b_module
from plotting.pipeline_plots import cleanup_individual_plots, plot_image_overview, plot_loss_overview


fractions = [100, 75, 50, 25, 10]

repo_root = Path(__file__).resolve().parent.parent

data_dir_a = repo_root / "data" / "biased_data"
cache_dir_a = repo_root / "my_code" / "cache" / "sdf_a"
output_root_a = Path(__file__).resolve().parent.parent / "outputs" / "model_a"

data_dir_b = repo_root / "data" / "optimized_data"
cache_dir_b = repo_root / "my_code" / "cache" / "sdf_b"
output_root_b = Path(__file__).resolve().parent.parent / "outputs" / "model_b"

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

run_model_a = True
run_model_b = True
run_model_c = False


def build_sdf_spec_from_airfoils(airfoils_np):
    x_train = torch.from_numpy(np.asarray(airfoils_np, dtype=np.float32))
    xmin = float(x_train[:, 0, :].min().item())
    xmax = float(x_train[:, 0, :].max().item())
    ymin = float(x_train[:, 1, :].min().item())
    ymax = float(x_train[:, 1, :].max().item())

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


def build_sdf_spec_from_init_opt(init_airfoils_np, opt_airfoils_np):
    x_all = np.concatenate([init_airfoils_np[:, 0, :], opt_airfoils_np[:, 0, :]], axis=1)
    y_all = np.concatenate([init_airfoils_np[:, 1, :], opt_airfoils_np[:, 1, :]], axis=1)

    xmin = float(x_all.min())
    xmax = float(x_all.max())
    ymin = float(y_all.min())
    ymax = float(y_all.max())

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


def prepare_data_a():
    model_a_module.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_a / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_a / "train_test_val_airfoils.pkl")
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)
    c_train_np = df_train[condition_cols].to_numpy(dtype=np.float32)
    c_val_np = df_val[condition_cols].to_numpy(dtype=np.float32)
    c_test_np = df_test[condition_cols].to_numpy(dtype=np.float32)

    spec, spec_dict, spec_key = build_sdf_spec_from_airfoils(airfoils_train_np)
    model_a_module.ensure_dir(cache_dir_a)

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


def prepare_data_b():
    model_b_module.set_seed(seed)
    init_train = np.load(data_dir_b / "train" / "init_airfoils.npy").astype(np.float32)
    init_val = np.load(data_dir_b / "val" / "init_airfoils.npy").astype(np.float32)
    init_test = np.load(data_dir_b / "test" / "init_airfoils.npy").astype(np.float32)
    opt_train = np.load(data_dir_b / "train" / "opt_airfoils.npy").astype(np.float32)
    opt_val = np.load(data_dir_b / "val" / "opt_airfoils.npy").astype(np.float32)
    opt_test = np.load(data_dir_b / "test" / "opt_airfoils.npy").astype(np.float32)

    params_train = np.load(data_dir_b / "train" / "opt_params.npy").astype(np.float32)
    params_val = np.load(data_dir_b / "val" / "opt_params.npy").astype(np.float32)
    params_test = np.load(data_dir_b / "test" / "opt_params.npy").astype(np.float32)

    c_train = params_train[:, :4]
    c_val = params_val[:, :4]
    c_test = params_test[:, :4]

    spec, spec_dict, spec_key = build_sdf_spec_from_init_opt(init_train, opt_train)
    model_b_module.ensure_dir(cache_dir_b)

    init_train_sdf = load_or_create_sdf_cache(cache_dir_b, "sdf_b_init", "train", init_train, spec, spec_key)
    init_val_sdf = load_or_create_sdf_cache(cache_dir_b, "sdf_b_init", "val", init_val, spec, spec_key)
    init_test_sdf = load_or_create_sdf_cache(cache_dir_b, "sdf_b_init", "test", init_test, spec, spec_key)
    opt_train_sdf = load_or_create_sdf_cache(cache_dir_b, "sdf_b_opt", "train", opt_train, spec, spec_key)
    opt_val_sdf = load_or_create_sdf_cache(cache_dir_b, "sdf_b_opt", "val", opt_val, spec, spec_key)
    opt_test_sdf = load_or_create_sdf_cache(cache_dir_b, "sdf_b_opt", "test", opt_test, spec, spec_key)

    return {
        "init_train_sdf_np": np.asarray(init_train_sdf, dtype=np.float32),
        "init_val_sdf_np": np.asarray(init_val_sdf, dtype=np.float32),
        "init_test_sdf_np": np.asarray(init_test_sdf, dtype=np.float32),
        "opt_train_sdf_np": np.asarray(opt_train_sdf, dtype=np.float32),
        "opt_val_sdf_np": np.asarray(opt_val_sdf, dtype=np.float32),
        "opt_test_sdf_np": np.asarray(opt_test_sdf, dtype=np.float32),
        "c_train_np": c_train,
        "c_val_np": c_val,
        "c_test_np": c_test,
        "spec": spec,
        "spec_dict": spec_dict,
    }


def run_model_a_pipeline(prepared_a):
    for fraction in fractions:
        print(f"\nRunning Model A fraction {fraction}%")
        model_a_module.DATA_DIR = str(data_dir_a)
        model_a_module.CACHE_DIR = str(cache_dir_a)
        model_a_module.TRAIN_FRACTION = fraction
        model_a_module.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model_a_module.CHECKPOINT_DIR = str(Path(__file__).resolve().parent.parent / "checkpoints" / "model_a" / f"frac{fraction}")
        model_a_module.SEED = seed
        model_a_module.BATCH_SIZE = batch_size
        model_a_module.EPOCHS = epochs
        model_a_module.LR = lr
        model_a_module.H = H
        model_a_module.W = W
        model_a_module.T = T
        model_a_module.CLAMP = clamp
        model_a_module.PAD_X_FRAC = pad_x_frac
        model_a_module.PAD_Y_FRAC = pad_y_frac
        model_a_module.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
        model_a_module.FORCE_TRAIN = force_train
        model_a_module.SAVE_TRAINING_PLOTS = False
        model_a_module.SAVE_DIFFUSION_PLOTS = True
        model_a_module.main(prepared_a)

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
        model_b_module.OPT_DATA_DIR = str(data_dir_b)
        model_b_module.CACHE_DIR = str(cache_dir_b)
        model_b_module.TRAIN_FRACTION = fraction
        model_b_module.OUTPUT_DIR = str(output_root_b / f"frac{fraction}")
        model_b_module.CHECKPOINT_DIR = str(Path(__file__).resolve().parent.parent / "checkpoints" / "model_b" / f"frac{fraction}")
        model_b_module.SEED = seed
        model_b_module.BATCH_SIZE = batch_size
        model_b_module.EPOCHS = epochs
        model_b_module.LR = lr
        model_b_module.H = H
        model_b_module.W = W
        model_b_module.T = T
        model_b_module.CLAMP = clamp
        model_b_module.PAD_X_FRAC = pad_x_frac
        model_b_module.PAD_Y_FRAC = pad_y_frac
        model_b_module.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
        model_b_module.FORCE_TRAIN = force_train
        model_b_module.SAVE_TRAINING_PLOTS = False
        model_b_module.SAVE_DIFFUSION_PLOTS = True
        model_b_module.main(prepared_b)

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
