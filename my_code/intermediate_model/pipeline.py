import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from components import SDF
from models import model_a as model


fractions = [100, 75, 50, 25, 10]

data_dir = Path("/cluster/home/pdeboer/thesis/external/OptimizingDiffusionSciTech2024-main/data/biased_data")
cache_dir = Path("/cluster/home/pdeboer/thesis/my_code/cache/sdf")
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
output_root = Path(__file__).resolve().parent.parent / "outputs" / "model_a"
keep_individual_diffusion_plots = False


def load_data():
    df_train, df_test, df_val = pd.read_pickle(data_dir / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_dir / "train_test_val_airfoils.pkl")
    return df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val


def build_sdf_spec(x_train):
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


def load_or_create_sdf_cache(split_name, airfoils_np, spec, spec_key):
    cache_path = cache_dir / f"sdf_{split_name}_{H}x{W}_cl{clamp}_{spec_key}.npy"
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


def prepare_data():
    model.set_seed(seed)
    df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val = load_data()
    condition_cols = ["mach", "reynolds", "cl_target", "alpha"]

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)
    c_train_np = df_train[condition_cols].to_numpy(dtype=np.float32)
    c_val_np = df_val[condition_cols].to_numpy(dtype=np.float32)
    c_test_np = df_test[condition_cols].to_numpy(dtype=np.float32)

    x_train_for_spec = torch.from_numpy(airfoils_train_np)
    spec, spec_dict, spec_key = build_sdf_spec(x_train_for_spec)

    model.ensure_dir(cache_dir)

    cache_train = load_or_create_sdf_cache("train", airfoils_train_np, spec, spec_key)
    cache_val = load_or_create_sdf_cache("val", airfoils_val_np, spec, spec_key)
    cache_test = load_or_create_sdf_cache("test", airfoils_test_np, spec, spec_key)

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


def plot_loss_overview():
    fig, axes = plt.subplots(1, len(fractions), figsize=(5 * len(fractions), 4), sharey=True)
    if len(fractions) == 1:
        axes = [axes]

    for ax, fraction in zip(axes, fractions):
        frac_dir = output_root / f"frac{fraction}" / "metrics"
        history_path = frac_dir / "training_history.json"
        test_path = frac_dir / "test_noise_metrics.json"

        if not history_path.exists() or not test_path.exists():
            ax.set_title(f"{fraction}%")
            ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
            continue

        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        with open(test_path, "r", encoding="utf-8") as f:
            test_metrics = json.load(f)

        epochs_axis = range(1, len(history["train_total"]) + 1)
        ax.plot(epochs_axis, history["train_total"], label="train", linewidth=2)
        ax.plot(epochs_axis, history["val_total"], label="val", linewidth=2)
        ax.axhline(test_metrics["test_total_loss"], linestyle="--", color="black", label="test")
        ax.set_title(f"{fraction}%")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)

    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_root / "loss_overview.png", dpi=200)
    plt.close(fig)


def plot_image_overview(filename, save_name):
    fig, axes = plt.subplots(len(fractions), 1, figsize=(16, 4 * len(fractions)))
    if len(fractions) == 1:
        axes = [axes]

    for ax, fraction in zip(axes, fractions):
        image_path = output_root / f"frac{fraction}" / "plots" / filename
        ax.set_title(f"{fraction}%")
        ax.axis("off")

        if not image_path.exists():
            ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            continue

        ax.imshow(plt.imread(image_path))

    fig.tight_layout()
    fig.savefig(output_root / save_name, dpi=200)
    plt.close(fig)


def cleanup_individual_plots():
    if keep_individual_diffusion_plots:
        return

    for fraction in fractions:
        plot_dir = output_root / f"frac{fraction}" / "plots"
        for name in [
            "forward_diffusion_sdf.png",
            "reverse_diffusion_sdf.png",
            "train_val_test_log.png",
        ]:
            path = plot_dir / name
            if path.exists():
                path.unlink()


prepared = prepare_data()


for fraction in fractions:
    print(f"\nRunning fraction {fraction}%")
    model.DATA_DIR = str(data_dir)
    model.CACHE_DIR = str(cache_dir)
    model.TRAIN_FRACTION = fraction
    model.OUTPUT_DIR = str(output_root / f"frac{fraction}")
    model.CHECKPOINT_DIR = str(Path(__file__).resolve().parent.parent / "checkpoints" / "model_a" / f"frac{fraction}")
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
    model.PREPARED = prepared

    model.main()


plot_loss_overview()
plot_image_overview("forward_diffusion_sdf.png", "forward_overview.png")
plot_image_overview("reverse_diffusion_sdf.png", "reverse_overview.png")
cleanup_individual_plots()
