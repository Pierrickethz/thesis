import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss_overview(output_root, fractions, history_filename="training_history.json",
                       test_filename="test_noise_metrics.json", save_name="loss_overview.png"):
    fig, axes = plt.subplots(1, len(fractions), figsize=(6 * len(fractions), 4.8), sharey=True)
    if len(fractions) == 1:
        axes = [axes]

    for ax, fraction in zip(axes, fractions):
        frac_dir = output_root / f"frac{fraction}" / "metrics"
        history_path = frac_dir / history_filename
        test_path = frac_dir / test_filename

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
    fig.savefig(output_root / save_name, dpi=220)
    plt.close(fig)


def plot_image_overview(output_root, fractions, filename, save_name):
    fig, axes = plt.subplots(len(fractions), 1, figsize=(22, 5.6 * len(fractions)))
    if len(fractions) == 1:
        axes = [axes]

    for ax, fraction in zip(axes, fractions):
        image_path = output_root / f"frac{fraction}" / "plots" / filename
        ax.set_title(f"{fraction}%", fontsize=18)
        ax.axis("off")

        if not image_path.exists():
            ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            continue

        ax.imshow(plt.imread(image_path))

    fig.tight_layout()
    fig.savefig(output_root / save_name, dpi=220)
    plt.close(fig)


def cleanup_individual_plots(output_root, fractions, keep_individual_diffusion_plots, plot_names=None):
    if keep_individual_diffusion_plots:
        return

    for fraction in fractions:
        plot_dir = output_root / f"frac{fraction}" / "plots"
        for name in (plot_names or [
            "forward_diffusion_sdf.png",
            "reverse_diffusion_sdf.png",
            "true_vs_generated_airfoils.png",
            "train_val_test_log.png",
        ]):
            path = plot_dir / name
            if path.exists():
                path.unlink()
