import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import model_a as model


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


def prepare_sdf_cache():
    module_root = Path(__file__).resolve().parent
    model.set_seed(seed)

    SDF, _, _ = model.load_local_modules(module_root)
    SDFGridSpec = SDF.SDFGridSpec
    batch_airfoils_to_sdf = SDF.batch_airfoils_to_sdf

    df_train, df_test, df_val, airfoils_train, airfoils_test, airfoils_val = model.load_data(data_dir)

    airfoils_train_np = np.asarray(airfoils_train, dtype=np.float32)
    airfoils_val_np = np.asarray(airfoils_val, dtype=np.float32)
    airfoils_test_np = np.asarray(airfoils_test, dtype=np.float32)

    x_train_for_spec = torch.from_numpy(airfoils_train_np)
    spec, _, spec_key = model.build_sdf_spec(
        x_train=x_train_for_spec,
        SDFGridSpec=SDFGridSpec,
        H=H,
        W=W,
        clamp=clamp,
        pad_x_frac=pad_x_frac,
        pad_y_frac=pad_y_frac,
    )

    model.ensure_dir(cache_dir)

    model.load_or_create_sdf_cache(
        "train",
        airfoils_train_np,
        spec,
        spec_key,
        H,
        W,
        clamp,
        batch_airfoils_to_sdf,
        cache_dir,
        sdf_cache_chunk_size,
    )
    model.load_or_create_sdf_cache(
        "val",
        airfoils_val_np,
        spec,
        spec_key,
        H,
        W,
        clamp,
        batch_airfoils_to_sdf,
        cache_dir,
        sdf_cache_chunk_size,
    )
    model.load_or_create_sdf_cache(
        "test",
        airfoils_test_np,
        spec,
        spec_key,
        H,
        W,
        clamp,
        batch_airfoils_to_sdf,
        cache_dir,
        sdf_cache_chunk_size,
    )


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
    fig, axes = plt.subplots(1, len(fractions), figsize=(5 * len(fractions), 4))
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
            "training_curves_log.png",
            "train_val_test_log.png",
            "train_val_test_warmup_zoom.png",
        ]:
            path = plot_dir / name
            if path.exists():
                path.unlink()


prepare_sdf_cache()


for fraction in fractions:
    print(f"\nRunning fraction {fraction}%")
    model.DATA_DIR = str(data_dir)
    model.CACHE_DIR = str(cache_dir)
    model.RUN_TAG = f"frac{fraction}"
    model.TRAIN_FRACTION = fraction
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

    model.main()


plot_loss_overview()
plot_image_overview("forward_diffusion_sdf.png", "forward_overview.png")
plot_image_overview("reverse_diffusion_sdf.png", "reverse_overview.png")
cleanup_individual_plots()
