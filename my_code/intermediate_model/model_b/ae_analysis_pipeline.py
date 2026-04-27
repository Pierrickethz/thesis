from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    if __package__:
        from . import model
        from . import pipeline as data_pipeline
        from ..model_a.model import evaluate_bezier_autoencoder
        from ..model_a.plotting.plotting_a import (
            plot_bezier_autoencoder_reconstructions,
            plot_bezier_target_control_points,
            plot_bezier_test_samples,
        )
    else:
        raise ImportError
except Exception:
    _THIS_DIR = Path(__file__).resolve().parent
    _PARENT = _THIS_DIR.parent
    if str(_PARENT) not in sys.path:
        sys.path.insert(0, str(_PARENT))

    model_spec = importlib.util.spec_from_file_location("model_b_model", _THIS_DIR / "model.py")
    model = importlib.util.module_from_spec(model_spec)
    assert model_spec.loader is not None
    model_spec.loader.exec_module(model)

    pipeline_spec = importlib.util.spec_from_file_location("model_b_pipeline", _THIS_DIR / "pipeline.py")
    data_pipeline = importlib.util.module_from_spec(pipeline_spec)
    assert pipeline_spec.loader is not None
    pipeline_spec.loader.exec_module(data_pipeline)

    from model_a.model import evaluate_bezier_autoencoder
    from model_a.plotting.plotting_a import (
        plot_bezier_autoencoder_reconstructions,
        plot_bezier_target_control_points,
        plot_bezier_test_samples,
    )


FRACTION = 100
AE_TEST_DIRNAME = "AE_test"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _serialize_stats(stats):
    if isinstance(stats, dict):
        return {k: _serialize_stats(v) for k, v in stats.items()}
    if isinstance(stats, np.ndarray):
        return stats.tolist()
    if isinstance(stats, (np.floating,)):
        return float(stats)
    if isinstance(stats, (np.integer,)):
        return int(stats)
    return stats


def _default_selected_indices(n_items: int) -> list[int]:
    preferred = [108, 67, 119, 42, 12]
    chosen = [idx for idx in preferred if idx < n_items]
    if chosen:
        return chosen
    return list(range(min(5, n_items)))


def _plot_airfoil(ax, xy, color="black", linewidth=1.4):
    pts = np.asarray(xy, dtype=np.float32)
    if pts.ndim == 2 and pts.shape[1] == 2:
        pts = pts.T
    if pts.ndim != 2 or pts.shape[0] != 2:
        ax.text(0.5, 0.5, "none", transform=ax.transAxes, ha="center", va="center")
    else:
        ax.plot(pts[0], pts[1], color=color, linewidth=linewidth)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.18, 0.18)
    ax.set_aspect("equal")
    ax.axis("off")


def load_case_slice_airfoils(split_name: str, case_index: int, slices: list[int]) -> tuple[np.ndarray, list[int], int]:
    df_train, df_test, df_val = pd.read_pickle(data_pipeline.data_dir_b / "train_test_val.pkl")
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(data_pipeline.data_dir_b / "train_test_val_airfoils.pkl")
    split_map = {
        "train": (df_train, airfoils_train),
        "val": (df_val, airfoils_val),
        "test": (df_test, airfoils_test),
    }
    if split_name not in split_map:
        raise ValueError(f"Unknown split_name={split_name}")
    df_split, airfoils_split = split_map[split_name]

    df_split = df_split.reset_index(drop=True).copy()
    df_split["_row_idx"] = np.arange(len(df_split), dtype=np.int64)
    case_nums_sorted = sorted(df_split["case_num"].unique().tolist())
    if case_index < 0 or case_index >= len(case_nums_sorted):
        raise IndexError(f"case_index={case_index} out of range for split '{split_name}' with {len(case_nums_sorted)} cases")
    case_num = int(case_nums_sorted[case_index])

    case_df = df_split.loc[df_split["case_num"] == case_num].sort_values("slice_num")
    selected_rows = case_df.loc[case_df["slice_num"].isin([int(s) for s in slices])]
    available_slices = selected_rows["slice_num"].astype(int).tolist()
    if selected_rows.empty:
        raise RuntimeError(f"No requested slices {slices} found for case_index={case_index} (case_num={case_num}) in split '{split_name}'")

    row_indices = selected_rows["_row_idx"].to_numpy(dtype=np.int64)
    return np.asarray(airfoils_split, dtype=np.float32)[row_indices], available_slices, case_num


def plot_case_slice_reconstructions(
    x_np: np.ndarray,
    slices: list[int],
    case_num: int,
    bae_model,
    device: str,
    plot_dir: Path,
    filename: str,
) -> None:
    if len(x_np) == 0:
        return

    x_tensor = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(device)
    with torch.no_grad():
        old_auto_batch = getattr(bae_model, "auto_batch", False)
        try:
            bae_model.change_auto_batch(True)
        except Exception:
            pass
        z = bae_model.encode(x_tensor, z_ae_mode=True, scale_input=True)
        recon_xy, _, _ = bae_model.decode_z(z, z_ae_mode=True, denormalize_output=True, normalized_data=False)
        try:
            bae_model.change_auto_batch(old_auto_batch)
        except Exception:
            pass
    recon_np = recon_xy.detach().cpu().numpy().astype(np.float32)

    fig, ax = plt.subplots(len(x_np), 2, figsize=(8.5, 2.6 * len(x_np)))
    if len(x_np) == 1:
        ax = np.asarray([ax])

    for row, slice_num in enumerate(slices):
        _plot_airfoil(ax[row, 0], x_np[row], color="black")
        ax[row, 0].set_title(f"case {case_num} slice {int(slice_num)}")
        _plot_airfoil(ax[row, 1], recon_np[row], color="#9467bd")
        ax[row, 1].set_title("xy -> AE -> xy")

    plt.tight_layout()
    plt.savefig(plot_dir / filename, dpi=220)
    plt.close(fig)


def build_ae_analysis_splits(prepared: dict) -> dict:
    return {
        "train_np": np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        "val_np": np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        "test_np": np.asarray(prepared["airfoils_test_np"], dtype=np.float32),
    }


def train_or_load_ae_for_analysis(bae_model, prepared: dict, device: str, output_dir: Path):
    ae_test_checkpoint = ensure_dir(output_dir / "checkpoint_ae")
    ae_test_state_path = ae_test_checkpoint / "ae_state_dict.pt"
    ae_test_stats_path = ae_test_checkpoint / "ae_stats.json"

    candidate_checkpoints = [
        model.AE_STATE_PATH,
        model.MODEL_A_AE_STATE_PATH,
    ]
    candidate_stats = [
        model.AE_STATS_PATH,
        model.MODEL_A_AE_STATS_PATH,
    ]

    checkpoint_path = None
    stats_path = None
    for cp_path, st_path in zip(candidate_checkpoints, candidate_stats):
        if Path(cp_path).exists():
            checkpoint_path = Path(cp_path)
            stats_path = Path(st_path) if Path(st_path).exists() else None
            break

    if checkpoint_path is not None:
        print(f"Loading Bezier Model B AE for analysis from: {checkpoint_path}")
        bae_model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=False))
        ae_stats = {}
        if stats_path is not None:
            try:
                ae_stats = torch.load(stats_path, map_location="cpu", weights_only=False)
            except Exception:
                ae_stats = {}
        torch.save(bae_model.state_dict(), ae_test_state_path)
        save_json(_serialize_stats(ae_stats), ae_test_stats_path)
        for param in bae_model.parameters():
            param.requires_grad_(False)
        bae_model.eval()
        return bae_model, ae_stats, True, checkpoint_path

    print("No existing AE checkpoint found. Training Bezier Model B AE for analysis without writing to model_data.")
    train_airfoils = np.concatenate(
        [
            np.asarray(prepared["train_trajectory"]["pair_curr_airfoils_np"], dtype=np.float32),
            np.asarray(prepared["train_trajectory"]["pair_next_airfoils_np"], dtype=np.float32),
        ],
        axis=0,
    )
    val_airfoils = np.concatenate(
        [
            np.asarray(prepared["val_trajectory"]["pair_curr_airfoils_np"], dtype=np.float32),
            np.asarray(prepared["val_trajectory"]["pair_next_airfoils_np"], dtype=np.float32),
        ],
        axis=0,
    )
    ae_stats = model.train_ae(
        bae_model,
        train_airfoils,
        val_airfoils,
        device=device,
        save_autoencoder=False,
        bezier_save_name="ae_test_unused",
        bae_stats_save_name="ae_test_unused_stats",
    )
    torch.save(bae_model.state_dict(), ae_test_state_path)
    save_json(_serialize_stats(ae_stats), ae_test_stats_path)
    for param in bae_model.parameters():
        param.requires_grad_(False)
    bae_model.eval()
    return bae_model, ae_stats, False, ae_test_state_path


def run_ae_analysis(prepared: dict, fraction: int = FRACTION) -> Path:
    model.set_seed(data_pipeline.seed)
    device = model.resolve_device()

    output_dir = ensure_dir(Path(model.OUTPUT_DIR) if model.OUTPUT_DIR else (data_pipeline.local_root / AE_TEST_DIRNAME))
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")

    splits = build_ae_analysis_splits(prepared)
    bae_model = model.build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint, ae_checkpoint_path = train_or_load_ae_for_analysis(
        bae_model,
        prepared,
        device,
        output_dir,
    )

    train_metrics = evaluate_bezier_autoencoder(bae_model, splits["train_np"], device=device)
    val_metrics = evaluate_bezier_autoencoder(bae_model, splits["val_np"], device=device)
    test_metrics = evaluate_bezier_autoencoder(bae_model, splits["test_np"], device=device)

    selected_indices = _default_selected_indices(len(splits["test_np"]))
    plot_bezier_autoencoder_reconstructions(
        x_batch=splits["test_np"],
        bae_model=bae_model,
        plot_dir=plot_dir,
        device=device,
        filename="bezier_model_b_ae_reconstructions.png",
        seed=model.SEED,
    )
    plot_bezier_test_samples(
        x_batch=splits["test_np"],
        plot_dir=plot_dir,
        n_samples=5,
        seed=model.SEED,
        prefix="bezier_model_b_test_samples",
    )
    plot_bezier_target_control_points(
        x_batch=splits["test_np"],
        bae_model=bae_model,
        plot_dir=plot_dir,
        device=device,
        filename="bezier_model_b_target_control_points.png",
        seed=model.SEED,
        selected_indices=selected_indices,
    )
    case_xy_np, case_slices, case_num = load_case_slice_airfoils(
        split_name="test",
        case_index=3,
        slices=[1, 3, 4, 5, 6],
    )
    plot_case_slice_reconstructions(
        x_np=case_xy_np,
        slices=case_slices,
        case_num=case_num,
        bae_model=bae_model,
        device=device,
        plot_dir=plot_dir,
        filename="bezier_model_b_ae_caseidx003_selected_slices.png",
    )

    summary = {
        "AE": {
            "model": model.MODEL_ALIAS,
            "shared_from": model.SHARED_AE_SOURCE_ALIAS,
            "shared_model_a_ae": True,
            "checkpoint": str(ae_checkpoint_path),
            "ae_test_dir": str(output_dir),
            "loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "history": _serialize_stats(ae_stats),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "slice_plot_case_index": 3,
            "slice_plot_case_num": int(case_num),
            "slice_plot_requested_slices": [1, 3, 4, 5, 6],
            "slice_plot_available_slices": [int(s) for s in case_slices],
            "n_train": int(len(splits["train_np"])),
            "n_val": int(len(splits["val_np"])),
            "n_test": int(len(splits["test_np"])),
        }
    }

    save_json(summary, metrics_dir / "metrics_summary.json")
    print(f"Bezier Model B AE analysis: {metrics_dir / 'metrics_summary.json'}")
    return output_dir


def main(fraction: int = FRACTION) -> None:
    prepared_b = data_pipeline.prepare_data_b()
    model.DATA_DIR = str(data_pipeline.data_dir_b)
    model.TRAIN_FRACTION = fraction
    model.OUTPUT_DIR = str(data_pipeline.local_root / AE_TEST_DIRNAME)
    model.SEED = data_pipeline.seed
    model.BATCH_SIZE = data_pipeline.batch_size
    output_dir = run_ae_analysis(prepared_b, fraction=fraction)
    print(f"model_b ae_analysis output: {output_dir}")


if __name__ == "__main__":
    main()
