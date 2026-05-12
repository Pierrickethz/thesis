from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    if __package__:
        from . import model
        from . import pipeline as data_pipeline
    else:
        raise ImportError
except Exception:
    import importlib.util
    import sys

    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    model_spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    model_spec.loader.exec_module(model)

    pipeline_spec = importlib.util.spec_from_file_location("model_b_segmented_curriculum_pipeline", _THIS_DIR / "pipeline.py")
    data_pipeline = importlib.util.module_from_spec(pipeline_spec)
    pipeline_spec.loader.exec_module(data_pipeline)


FRACTION = 100
N_EXAMPLES = 3
PLOT_FILENAME = "latent_segment_current_target_colored.png"
METADATA_FILENAME = "latent_segment_current_target_colored.json"

SEGMENT_COLORS = {
    "tip_core": "#e15759",
    "front_upper": "#f28e2b",
    "back_upper": "#59a14f",
    "tail_core": "#4e79a7",
    "back_lower": "#76b7b2",
    "front_lower": "#b07aa1",
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _scale_airfoil_for_ae(x_np: np.ndarray, bae_model):
    x = np.asarray(x_np, dtype=np.float32).copy()
    x[:, 0, :] = (x[:, 0, :] - float(bae_model.x_scaler[0])) * float(bae_model.x_scaler[1])
    x[:, 1, :] = (x[:, 1, :] - float(bae_model.y_scaler[0])) * float(bae_model.y_scaler[1])
    return x


def _denormalize_cp(cp_np: np.ndarray, bae_model):
    cp_plot = np.asarray(cp_np, dtype=np.float32).copy()
    cp_plot[:, 0, :] = cp_plot[:, 0, :] / float(bae_model.x_scaler[1]) + float(bae_model.x_scaler[0])
    cp_plot[:, 1, :] = cp_plot[:, 1, :] / float(bae_model.y_scaler[1]) + float(bae_model.y_scaler[0])
    return cp_plot


def encode_control_points(bae_model, x_np: np.ndarray, device: str):
    x_scaled = _scale_airfoil_for_ae(np.asarray(x_np, dtype=np.float32), bae_model)
    x_tensor = torch.from_numpy(x_scaled).to(device)

    old_auto_batch = getattr(bae_model, "auto_batch", False)
    old_batch_size = getattr(bae_model, "batch_size", None)
    if hasattr(bae_model, "change_auto_batch"):
        bae_model.change_auto_batch(True)
    if hasattr(bae_model, "change_batch_size"):
        bae_model.change_batch_size(int(x_tensor.shape[0]))

    try:
        with torch.no_grad():
            _, _, _, cp, w = bae_model.forward(x_tensor)
    finally:
        if hasattr(bae_model, "change_batch_size") and old_batch_size is not None:
            bae_model.change_batch_size(int(old_batch_size))
        if hasattr(bae_model, "change_auto_batch"):
            bae_model.change_auto_batch(old_auto_batch)

    cp_np = _denormalize_cp(cp.detach().cpu().numpy().astype(np.float32), bae_model)
    w_np = w.detach().cpu().numpy().astype(np.float32)
    return cp_np, w_np


def select_examples(trajectory: dict, n_examples: int = N_EXAMPLES):
    case_nums = np.asarray(trajectory["pair_case_nums_np"], dtype=np.int64)
    slice_curr = np.asarray(trajectory["pair_slice_curr_np"], dtype=np.int64)
    slice_next = np.asarray(trajectory["pair_slice_next_np"], dtype=np.int64)
    selected = []
    seen = set()
    for idx, case_num in enumerate(case_nums):
        if int(case_num) in seen:
            continue
        selected.append(
            {
                "pair_idx": int(idx),
                "case_num": int(case_num),
                "slice_curr": int(slice_curr[idx]),
                "slice_next": int(slice_next[idx]),
            }
        )
        seen.add(int(case_num))
        if len(selected) >= int(n_examples):
            break
    return selected


def _plot_segmented_cp(ax, airfoil_xy, cp_xy, title: str):
    ax.plot(airfoil_xy[0], airfoil_xy[1], color="#555555", linewidth=1.2, alpha=0.9, label="airfoil contour")
    segment_idx = model._surface_segment_indices(int(cp_xy.shape[1]))
    for region_name, color in SEGMENT_COLORS.items():
        idx = segment_idx.get(region_name)
        if idx is None or len(idx) == 0:
            continue
        pts = cp_xy[:, idx]
        ax.plot(pts[0], pts[1], color=color, linewidth=1.6, alpha=0.95, label=region_name)
        ax.scatter(pts[0], pts[1], color=color, s=22, zorder=3)
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.18, 0.18)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_latent_segment_examples(current_xy, current_cp, target_xy, target_cp, examples, plot_dir: Path):
    ensure_dir(plot_dir)
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 3.6 * len(examples)))
    if len(examples) == 1:
        axes = np.asarray([axes])

    for row, example in enumerate(examples):
        _plot_segmented_cp(
            axes[row, 0],
            current_xy[row],
            current_cp[row],
            title=f"case {example['case_num']} current s{example['slice_curr']}",
        )
        _plot_segmented_cp(
            axes[row, 1],
            target_xy[row],
            target_cp[row],
            title=f"case {example['case_num']} target next s{example['slice_next']}",
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axes[0, 1].legend(unique.values(), unique.keys(), loc="lower left", frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / PLOT_FILENAME, dpi=220)
    plt.close(fig)


def run_visualization(prepared: dict, fraction: int = FRACTION) -> Path:
    model.set_seed(data_pipeline.seed)
    device = model.resolve_device()
    output_dir = ensure_dir(Path(model.OUTPUT_DIR) if model.OUTPUT_DIR else (data_pipeline.local_root / "outputs" / f"frac{fraction}"))
    plot_dir = ensure_dir(output_dir / "segment_viz")

    bae_model = model.build_ae(device)
    bae_model, _, _, _ = model.train_or_load_ae(
        bae_model,
        np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        device,
    )

    trajectory = prepared["test_trajectory"]
    examples = select_examples(trajectory, n_examples=N_EXAMPLES)
    if not examples:
        raise RuntimeError("No test trajectory examples available for latent segment visualization.")

    pair_indices = [example["pair_idx"] for example in examples]
    current_xy = np.asarray(trajectory["pair_curr_airfoils_np"][pair_indices], dtype=np.float32)
    target_xy = np.asarray(trajectory["pair_next_airfoils_np"][pair_indices], dtype=np.float32)
    current_cp, _ = encode_control_points(bae_model, current_xy, device=device)
    target_cp, _ = encode_control_points(bae_model, target_xy, device=device)

    plot_latent_segment_examples(current_xy, current_cp, target_xy, target_cp, examples, plot_dir)

    metadata = {
        "plot": PLOT_FILENAME,
        "n_examples": int(len(examples)),
        "segment_colors": dict(SEGMENT_COLORS),
        "segment_conditions_currently_used": [
            "mach_curr",
            "reynolds_curr",
            "cl_target_curr",
            "min_area_curr",
            "mach_next",
            "reynolds_next",
            "cl_target_next",
            "min_area_next",
        ],
        "local_segment_feature_names": list(model.LOCAL_SEGMENT_FEATURE_NAMES),
        "examples": examples,
    }
    with open(plot_dir / METADATA_FILENAME, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return plot_dir


def main(fraction: int = FRACTION):
    prepared = data_pipeline.prepare_data_b()
    fraction = 100
    model.DATA_DIR = str(data_pipeline.data_dir_b)
    model.TRAIN_FRACTION = fraction
    model.OUTPUT_DIR = str(data_pipeline.output_root_b / "frac100")
    model.SEED = data_pipeline.seed
    model.BATCH_SIZE = data_pipeline.batch_size
    output_path = run_visualization(prepared, fraction=fraction)
    print(f"latent segment visualization: {output_path}")


if __name__ == "__main__":
    main()
