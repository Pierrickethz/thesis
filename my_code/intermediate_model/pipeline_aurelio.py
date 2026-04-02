import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from components import SDF_aurelio as SDF
from models import model_aurelio as model_a
from models import model_b as model_b
from plotting.pipeline_plots import (
    cleanup_individual_plots,
    plot_fraction_metric_overview,
    plot_image_overview,
    plot_loss_overview,
)


fractions = [100]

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
cache_dir_a = repo_root / "my_code" / "cache" / "sdf_aurelio"
output_root_a = repo_root / "outputs" / "model_aurelio"
checkpoint_root_a = repo_root / "my_code" / "checkpoints"

data_dir_b = data_dir_a
cache_dir_b = repo_root / "my_code" / "cache" / "sdf_b"
output_root_b = repo_root / "outputs" / "model_b"

force_train = True

batch_size = 32
epochs = 160
epochs_a = 160
t_a = 150
lr = 1e-4
H = 64
W = 64
T = 150
clamp = 0.10
pad_x_frac = 0.05
pad_y_frac = 0.10
sdf_cache_chunk_size = 512
seed = 42
keep_individual_diffusion_plots = False
init_noise_std_frac_b = 0.15

run_model_a = True
run_model_b = False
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


def prepare_data_a():
    model_a.set_seed(seed)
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

    spec, spec_dict, spec_key = build_sdf_spec(init_airfoils_train_np, target_airfoils_train_np)
    model_a.ensure_dir(cache_dir_a)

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
        "c_train_np": c_train_np, #conditions(mach,rey)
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


def prepare_data_b():
    model_b.set_seed(seed)
    df_train, df_test, df_val = pd.read_pickle(data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir_b / "train_test_val_airfoils.pkl")

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)

    spec, spec_dict, spec_key = build_sdf_spec(airfoils_train_np)
    model_b.ensure_dir(cache_dir_b)

    cache_train = load_or_create_sdf_cache(cache_dir_b, "sdf_b", "train", airfoils_train_np, spec, spec_key)
    cache_val = load_or_create_sdf_cache(cache_dir_b, "sdf_b", "val", airfoils_val_np, spec, spec_key)
    cache_test = load_or_create_sdf_cache(cache_dir_b, "sdf_b", "test", airfoils_test_np, spec, spec_key)

    #these we need to gnerate init in first place 
    sdf_train_np = np.asarray(np.load(cache_train, mmap_mode="r"), dtype=np.float32)
    sdf_val_np = np.asarray(np.load(cache_val, mmap_mode="r"), dtype=np.float32)
    sdf_test_np = np.asarray(np.load(cache_test, mmap_mode="r"), dtype=np.float32)

    train_trajectory = build_model_b_trajectory_data(df_train, sdf_train_np, model_b.STEP_COMPRESSION, "train")
    val_trajectory = build_model_b_trajectory_data(df_val, sdf_val_np, model_b.STEP_COMPRESSION, "val")
    test_trajectory = build_model_b_trajectory_data(df_test, sdf_test_np, model_b.STEP_COMPRESSION, "test")

    return {
        "airfoils_train_np": airfoils_train_np, #raw (x,y) data
        "airfoils_val_np": airfoils_val_np,
        "airfoils_test_np": airfoils_test_np,
        "spec": spec,
        "spec_dict": spec_dict,
        "cache_train": cache_train, #direction to cache files of sdf
        "cache_val": cache_val,
        "cache_test": cache_test,
        "sdf_train_np": sdf_train_np, #sdf files from cache
        "sdf_val_np": sdf_val_np,
        "sdf_test_np": sdf_test_np,
        "train_trajectory": train_trajectory,
        "val_trajectory": val_trajectory,
        "test_trajectory": test_trajectory,
    }


def run_model_a_pipeline(prepared_a):
    for fraction in fractions:
        print(f"\nRunning Model A fraction {fraction}%")
        model_a.DATA_DIR = str(data_dir_a)
        model_a.CACHE_DIR = str(cache_dir_a)
        model_a.TRAIN_FRACTION = fraction
        model_a.OUTPUT_DIR = str(output_root_a / f"frac{fraction}")
        model_a.CHECKPOINT_DIR = str(checkpoint_root_a)
        model_a.SEED = seed
        model_a.BATCH_SIZE = batch_size
        model_a.EPOCHS = epochs_a
        model_a.LR = lr
        model_a.H = H
        model_a.W = W
        model_a.T = t_a
        model_a.CLAMP = clamp
        model_a.PAD_X_FRAC = pad_x_frac
        model_a.PAD_Y_FRAC = pad_y_frac
        model_a.SDF_CACHE_CHUNK_SIZE = sdf_cache_chunk_size
        model_a.FORCE_TRAIN = True
        model_a.SAVE_TRAINING_PLOTS = False
        model_a.SAVE_DIFFUSION_PLOTS = True
        model_a.SAVE_AE_CHECKPOINT = False
        model_a.SAVE_DIFFUSION_CHECKPOINT = False
        print(
            f"Model A config: epochs={model_a.EPOCHS}, T={model_a.T}, H={model_a.H}, W={model_a.W}, "
            f"clamp={model_a.CLAMP}, checkpoint_dir={model_a.CHECKPOINT_DIR}, force_train={model_a.FORCE_TRAIN}"
        )
        model_a.main(prepared_a)
        print(f"Model A plots saved to: {Path(model_a.OUTPUT_DIR) / 'plots'}")

    create_fraction_overviews(output_root_a, "a")


def run_model_b_pipeline(prepared_b):
    for fraction in fractions:
        print(f"\nRunning Model B fraction {fraction}%")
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
        model_b.main(prepared_b)
        print(f"Model B plots saved to: {Path(model_b.OUTPUT_DIR) / 'plots'}")

    create_fraction_overviews(output_root_b, "b")


def create_fraction_overviews(output_root, model_suffix: str):
    if model_suffix == "a":
        history_filename = "training_history_a_new.json"
        test_filename = "test_noise_metrics_a_new.json"
        train_val_plot_name = "train_val_test_log_a_new.png"
    else:
        history_filename = f"training_history_{model_suffix}.json"
        test_filename = f"test_noise_metrics_{model_suffix}.json"
        train_val_plot_name = f"train_val_test_log_{model_suffix}.png"

    plot_loss_overview(
        output_root,
        fractions,
        history_filename=history_filename,
        test_filename=test_filename,
        save_name=f"loss_overview_{model_suffix}.png",
    )
    if model_suffix == "a":
        plot_fraction_metric_overview(
            output_root,
            fractions,
            metric_key="sdf_mse",
            metric_filename="generation_metrics_a_new.json",
            save_name="sdf_mse_overview_a.png",
            title="Model A SDF MSE vs Fraction",
            ylabel="SDF MSE",
        )
    elif model_suffix == "b":
        plot_fraction_metric_overview(
            output_root,
            fractions,
            metric_key="sdf_mse",
            metric_filename="generation_metrics_b.json",
            save_name="sdf_mse_overview_b.png",
            title="Model B SDF MSE vs Fraction",
            ylabel="SDF MSE",
        )
    if model_suffix == "a":
        forward_name = "forward_diffusion_sdf_a_new.png"
        reverse_name = "reverse_diffusion_sdf_a_new.png"
        generated_name = "true_vs_generated_airfoils_a_new.png"
    else:
        forward_name = "sdf_ae_reconstructions_b.png"
        reverse_name = "sdf_ae_reconstructions_b.png"
        generated_name = "true_vs_generated_airfoils_b.png"

    plot_image_overview(
        output_root,
        fractions,
        forward_name,
        f"forward_overview_{model_suffix}.png",
    )
    plot_image_overview(
        output_root,
        fractions,
        reverse_name,
        f"reverse_overview_{model_suffix}.png",
    )
    plot_image_overview(
        output_root,
        fractions,
        generated_name,
        f"true_vs_generated_overview_{model_suffix}.png",
    )
    cleanup_individual_plots(
        output_root,
        fractions,
        keep_individual_diffusion_plots,
        plot_names=[
            forward_name,
            reverse_name,
            generated_name,
            train_val_plot_name,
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
