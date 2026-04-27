from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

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


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _default_selected_indices(n_items: int) -> list[int]:
    preferred = [108, 67, 119, 42, 12]
    chosen = [idx for idx in preferred if idx < n_items]
    if chosen:
        return chosen
    return list(range(min(5, n_items)))


def build_ae_analysis_splits(prepared: dict) -> dict:
    return {
        "train_np": np.asarray(prepared["airfoils_train_np"], dtype=np.float32),
        "val_np": np.asarray(prepared["airfoils_val_np"], dtype=np.float32),
        "test_np": np.asarray(prepared["airfoils_test_np"], dtype=np.float32),
    }


def run_ae_analysis(prepared: dict, fraction: int = FRACTION) -> Path:
    model.set_seed(data_pipeline.seed)
    device = model.resolve_device()

    output_dir = ensure_dir(Path(model.OUTPUT_DIR) if model.OUTPUT_DIR else data_pipeline.output_root_b / f"frac{fraction}" / "ae_analysis")
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")

    splits = build_ae_analysis_splits(prepared)
    bae_model = model.build_ae(device)
    bae_model, ae_stats, ae_loaded_from_checkpoint = model.train_or_load_ae(
        bae_model,
        prepared["train_trajectory"],
        prepared["val_trajectory"],
        device,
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

    summary = {
        "AE": {
            "model": model.MODEL_ALIAS,
            "shared_from": model.SHARED_AE_SOURCE_ALIAS,
            "shared_model_a_ae": True,
            "checkpoint": str(model.AE_STATE_PATH),
            "source_checkpoint": str(model.MODEL_A_AE_STATE_PATH),
            "loaded_from_checkpoint": bool(ae_loaded_from_checkpoint),
            "history": ae_stats,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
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
    model.OUTPUT_DIR = str(data_pipeline.output_root_b / f"frac{fraction}" / "ae_analysis")
    model.SEED = data_pipeline.seed
    model.BATCH_SIZE = data_pipeline.batch_size
    output_dir = run_ae_analysis(prepared_b, fraction=fraction)
    print(f"model_b ae_analysis output: {output_dir}")


if __name__ == "__main__":
    main()
