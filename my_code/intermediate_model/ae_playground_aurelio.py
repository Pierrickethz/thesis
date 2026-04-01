from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import ae_sweeping as sweep
from components import SDF as SDF_copy
from components import SDF_aurelio
import pipeline_aurelio as base
from plotting.plotting_a import plot_sdf_autoencoder_reconstructions


repo_root = Path(__file__).resolve().parent.parent.parent

AURELIO_CONFIG = {
    "train_fraction": 100.0,
    "epochs": 269,
    "batch_size": 83,
    "lr": 0.00013927497644459897,
    "resolution": 64,
    "data_h": 64,
    "data_w": 64,
    "model_h": 64,
    "model_w": 64,
    "clamp": 0.04354117523088964,
    "pad_x_frac": 0.10084155936713508,
    "pad_y_frac": 0.0672240776363547,
    "near_zero_threshold": 0.014203394844385538,
    "near_zero_weight": 5.341493053925484,
    "latent_channels": 14,
    "latent_h": 8,
    "latent_w": 8,
    "channels": [15, 117, 241],
    "grad_clip": 4.650259781302238,
    "verbose_every": 10,
    "seed": 47457,
    "objective": "xy_mse",
    "device": "cuda",
    "checkpoint_tag": "ae_data64x64_model64x64_lat8x8x14_ch15-117-241_lr1_39e-04_bs83_nz5_341_5sa55gvf",
    "checkpoint_path": "/cluster/home/pdeboer/thesis/checkpoints/ae_sweeping/sdf_ae_ae_data64x64_model64x64_lat8x8x14_ch15-117-241_lr1_39e-04_bs83_nz5_341_5sa55gvf.pt",
}

def parse_args():
    parser = argparse.ArgumentParser(description="Aurelio AE playground aligned 1:1 with ae_sweeping.")
    parser.add_argument("--output-name", default="ae_playground_aurelio")
    parser.add_argument("--device", default=AURELIO_CONFIG["device"])
    parser.add_argument("--load-checkpoint", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--checkpoint-path", default=None)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def resolve_inner_nopath_paths():
    data_root = Path(base.data_dir_a)
    return (
        data_root / "train_test_val_inner_shuffled_nopath.pkl",
        data_root / "train_test_val_airfoils_inner_shuffled_nopath.pkl",
        data_root / "train_test_val_inner_shuffled_nopath_summary.json",
    )


def ensure_inner_nopath_dataset(seed: int):
    import pandas as pd

    df_path, airfoils_path, summary_path = resolve_inner_nopath_paths()
    if df_path.exists() and airfoils_path.exists():
        return df_path, airfoils_path, summary_path

    source_df_path = Path(base.data_dir_a) / "train_test_val.pkl"
    source_airfoils_path = Path(base.data_dir_a) / "train_test_val_airfoils.pkl"

    df_train, df_test, df_val = pd.read_pickle(source_df_path)
    a_train, a_test, a_val = pd.read_pickle(source_airfoils_path)

    splits = [
        ("train", df_train, a_train),
        ("test", df_test, a_test),
        ("val", df_val, a_val),
    ]
    filtered_dfs = []
    filtered_airfoils = []
    summary = {
        "seed": int(seed),
        "dropped_columns": ["initial", "final", "slice_num"],
        "filter": "initial==0 and final==0",
        "splits": {},
    }

    for offset, (name, df, airfoils) in enumerate(splits):
        mask = (df["initial"].to_numpy() == 0) & (df["final"].to_numpy() == 0)
        inner_df = df.loc[mask].copy()
        inner_airfoils = airfoils[mask]
        perm = np.random.default_rng(seed + offset).permutation(len(inner_df))
        shuffled_df = inner_df.iloc[perm].reset_index(drop=True).copy()
        shuffled_airfoils = inner_airfoils[perm]
        shuffled_df = shuffled_df.drop(columns=["initial", "final", "slice_num"])

        filtered_dfs.append(shuffled_df)
        filtered_airfoils.append(shuffled_airfoils)
        summary["splits"][name] = {
            "original_rows": int(len(df)),
            "filtered_rows": int(len(shuffled_df)),
            "removed_rows": int(len(df) - len(shuffled_df)),
            "unique_cases": int(shuffled_df["case_num"].nunique()),
            "columns": list(shuffled_df.columns),
        }

    pd.to_pickle(tuple(filtered_dfs), df_path)
    pd.to_pickle(tuple(filtered_airfoils), airfoils_path)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df_path, airfoils_path, summary_path


def load_inner_nopath_airfoils():
    import pandas as pd

    df_path, airfoils_path, _ = ensure_inner_nopath_dataset(AURELIO_CONFIG["seed"])

    df_train, df_test, df_val = pd.read_pickle(df_path)
    airfoils_train, airfoils_test, airfoils_val = pd.read_pickle(airfoils_path)

    return {
        "train_df": df_train,
        "test_df": df_test,
        "val_df": df_val,
        "train_airfoils_np": np.asarray(airfoils_train, dtype=np.float32),
        "test_airfoils_np": np.asarray(airfoils_test, dtype=np.float32),
        "val_airfoils_np": np.asarray(airfoils_val, dtype=np.float32),
    }


def inner_cache_dir() -> Path:
    return ensure_dir(repo_root / "my_code" / "cache" / "ae_aurelio_inner_shuffled_nopath")


def inner_spec_cache_key(spec) -> str:
    spec_dict = {
        "H": int(spec.H),
        "W": int(spec.W),
        "clamp": float(spec.clamp),
        "x_min": float(spec.x_min),
        "x_max": float(spec.x_max),
        "y_min": float(spec.y_min),
        "y_max": float(spec.y_max),
    }
    payload = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
    return hashlib.md5(payload).hexdigest()[:12]


def load_or_create_inner_sdf_cache(split_name: str, airfoils_np: np.ndarray, spec) -> Path:
    cache_path = inner_cache_dir() / (
        f"sdf_inner_shuffled_nopath_{split_name}_{int(spec.H)}x{int(spec.W)}_"
        f"cl{float(spec.clamp)}_{inner_spec_cache_key(spec)}.npy"
    )
    if cache_path.exists():
        return cache_path

    n_samples = int(airfoils_np.shape[0])
    sdf_np = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_samples, 1, spec.H, spec.W),
    )
    chunk_size = int(base.sdf_cache_chunk_size)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        sdf_np[start:end] = SDF_aurelio.batch_airfoils_to_sdf(airfoils_np[start:end], spec, verbose=False)
        sdf_np.flush()
    return cache_path


def get_inner_dataset_cache(config: dict):
    base.H = int(config["data_h"])
    base.W = int(config["data_w"])
    base.clamp = float(config["clamp"])
    base.pad_x_frac = float(config["pad_x_frac"])
    base.pad_y_frac = float(config["pad_y_frac"])

    loaded = load_inner_nopath_airfoils()
    spec, spec_dict, _ = base.build_sdf_spec(loaded["train_airfoils_np"])

    cache_train = load_or_create_inner_sdf_cache("train", loaded["train_airfoils_np"], spec)
    cache_val = load_or_create_inner_sdf_cache("val", loaded["val_airfoils_np"], spec)
    cache_test = load_or_create_inner_sdf_cache("test", loaded["test_airfoils_np"], spec)

    return {
        "spec": spec,
        "spec_dict": spec_dict,
        "train_df": loaded["train_df"],
        "test_df": loaded["test_df"],
        "val_df": loaded["val_df"],
        "train_airfoils_np": loaded["train_airfoils_np"],
        "val_airfoils_np": loaded["val_airfoils_np"],
        "test_airfoils_np": loaded["test_airfoils_np"],
        "target_sdf_train_np": np.load(cache_train, mmap_mode="r"),
        "target_sdf_val_np": np.asarray(np.load(cache_val, mmap_mode="r"), dtype=np.float32),
        "target_sdf_test_np": np.asarray(np.load(cache_test, mmap_mode="r"), dtype=np.float32),
    }


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    config = dict(AURELIO_CONFIG)
    config["device"] = device

    sweep.base.seed = int(config["seed"])
    sweep.model_a.set_seed(int(config["seed"]))

    dataset_cache = get_inner_dataset_cache(config)

    train_sdf_np, train_idx = sweep.subset_sdf(
        dataset_cache["target_sdf_train_np"],
        config["train_fraction"],
        config["seed"],
    )
    val_sdf_np = dataset_cache["target_sdf_val_np"]
    test_sdf_np = dataset_cache["target_sdf_test_np"]
    train_target_airfoils_np = dataset_cache["train_airfoils_np"]
    val_target_airfoils_np = dataset_cache["val_airfoils_np"]
    test_target_airfoils_np = dataset_cache["test_airfoils_np"]

    train_model_sdf_np = sweep.resize_sdf_np(train_sdf_np, config["model_h"], config["model_w"])
    val_model_sdf_np = sweep.resize_sdf_np(val_sdf_np, config["model_h"], config["model_w"])
    test_model_sdf_np = sweep.resize_sdf_np(test_sdf_np, config["model_h"], config["model_w"])

    ae = SDF_aurelio.SpatialSDFAutoencoder(
        H=config["model_h"],
        W=config["model_w"],
        latent_channels=config["latent_channels"],
        latent_h=config["latent_h"],
        latent_w=config["latent_w"],
        channels=tuple(config["channels"]),
    ).to(device)

    output_dir = ensure_dir(repo_root / "outputs" / args.output_name)
    plot_dir = ensure_dir(output_dir / "plots")
    metrics_dir = ensure_dir(output_dir / "metrics")
    checkpoint_dir = ensure_dir(repo_root / "checkpoints" / args.output_name)

    checkpoint_path = (
        Path(args.checkpoint_path).expanduser()
        if args.checkpoint_path
        else Path(config["checkpoint_path"]).expanduser()
    )
    history_path = checkpoint_dir / f"sdf_ae_history_{config['checkpoint_tag']}.json"

    history = {
        "train": [],
        "val": [],
        "train_base": [],
        "train_near_zero": [],
        "val_base": [],
        "val_near_zero": [],
    }

    if args.load_checkpoint and checkpoint_path.exists():
        ae.load_state_dict(torch.load(checkpoint_path, map_location=device))
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)

    if not args.skip_train:
        ae, history, _ = SDF_aurelio.SpatialSDFAutoencoder.train_model(
            model=ae,
            sdf_train_np=train_model_sdf_np,
            sdf_val_np=val_model_sdf_np,
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            lr=config["lr"],
            device=device,
            grad_clip=config["grad_clip"],
            verbose_every=config["verbose_every"],
            near_zero_threshold=config["near_zero_threshold"],
            near_zero_weight=config["near_zero_weight"],
        )
        if args.save_checkpoint:
            torch.save(ae.state_dict(), checkpoint_path)
            save_json(history, history_path)

    train_metrics = sweep.evaluate_sdf_autoencoder(
        ae,
        train_sdf_np,
        device=device,
        batch_size=config["batch_size"],
        near_zero_sigma=config["near_zero_threshold"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    val_metrics = sweep.evaluate_sdf_autoencoder(
        ae,
        val_sdf_np,
        device=device,
        batch_size=config["batch_size"],
        near_zero_sigma=config["near_zero_threshold"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    test_metrics = sweep.evaluate_sdf_autoencoder(
        ae,
        test_sdf_np,
        device=device,
        batch_size=config["batch_size"],
        near_zero_sigma=config["near_zero_threshold"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    train_xy_metrics = sweep.evaluate_xy_reconstruction(
        ae,
        train_sdf_np,
        train_target_airfoils_np[train_idx],
        spec=dataset_cache["spec"],
        device=device,
        batch_size=config["batch_size"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    val_xy_metrics = sweep.evaluate_xy_reconstruction(
        ae,
        val_sdf_np,
        val_target_airfoils_np,
        spec=dataset_cache["spec"],
        device=device,
        batch_size=config["batch_size"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    test_xy_metrics = sweep.evaluate_xy_reconstruction(
        ae,
        test_sdf_np,
        test_target_airfoils_np,
        spec=dataset_cache["spec"],
        device=device,
        batch_size=config["batch_size"],
        compare_h=config["data_h"],
        compare_w=config["data_w"],
    )
    latent_stats = sweep.evaluate_latent_stats(ae, test_model_sdf_np, device=device)

    best_val_idx = int(np.nanargmin(np.asarray(history["val"], dtype=np.float64))) if history["val"] else -1
    summary_metrics = {
        "best_epoch": best_val_idx + 1 if best_val_idx >= 0 else None,
        "best_val_loss": float(history["val"][best_val_idx]) if best_val_idx >= 0 else float("nan"),
        "best_val_recon_mse": float(val_metrics["recon_mse"]),
        "best_val_near_zero_sdf_mse": float(val_metrics["near_zero_sdf_mse"]),
        "best_val_xy_mse": float(val_xy_metrics["xy_mse"]),
        "best_val_xy_chamfer_l2": float(val_xy_metrics["xy_chamfer_l2"]),
        "best_val_base_loss": float(history["val_base"][best_val_idx]) if best_val_idx >= 0 else float("nan"),
        "best_val_near_zero_loss": float(history["val_near_zero"][best_val_idx]) if best_val_idx >= 0 else float("nan"),
        "final_train_loss": float(history["train"][-1]) if history["train"] else float("nan"),
        "final_val_loss": float(history["val"][-1]) if history["val"] else float("nan"),
        **{f"train_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in train_metrics.items() if k != "n_test"},
        **{f"val_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in val_metrics.items() if k != "n_test"},
        **{f"test_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in test_metrics.items() if k != "n_test"},
        **{f"train_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in train_xy_metrics.items()},
        **{f"val_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in val_xy_metrics.items()},
        **{f"test_{k}": float(v) if isinstance(v, (int, float)) else v for k, v in test_xy_metrics.items()},
        **latent_stats,
    }

    plot_sdf_autoencoder_reconstructions(
        sdf_batch=test_sdf_np,
        sdf_model=ae,
        spec=dataset_cache["spec"],
        sdf_to_airfoil_points_xy=SDF_copy.sdf_to_airfoil_points_xy,
        plot_dir=plot_dir,
        device=device,
        filename="sdf_ae_reconstructions_playground.png",
        seed=config["seed"],
    )

    config_out = {
        **config,
        "checkpoint_path": str(checkpoint_path),
        "train_indices_count": int(len(train_idx)),
        "train_full_slice_count": int(len(dataset_cache["train_airfoils_np"])),
        "val_full_slice_count": int(len(dataset_cache["val_airfoils_np"])),
        "test_full_slice_count": int(len(dataset_cache["test_airfoils_np"])),
        "output_dir": str(output_dir),
        "data_df_path": str(resolve_inner_nopath_paths()[0]),
        "data_airfoils_path": str(resolve_inner_nopath_paths()[1]),
    }

    save_json(config_out, metrics_dir / "ae_playground_config.json")
    save_json(history, metrics_dir / "ae_playground_history.json")
    save_json(summary_metrics, metrics_dir / "ae_playground_summary_metrics.json")
    save_json(train_metrics, metrics_dir / "ae_playground_train_metrics.json")
    save_json(val_metrics, metrics_dir / "ae_playground_val_metrics.json")
    save_json(test_metrics, metrics_dir / "ae_playground_test_metrics.json")
    save_json(train_xy_metrics, metrics_dir / "ae_playground_train_xy_metrics.json")
    save_json(val_xy_metrics, metrics_dir / "ae_playground_val_xy_metrics.json")
    save_json(test_xy_metrics, metrics_dir / "ae_playground_test_xy_metrics.json")
    save_json(latent_stats, metrics_dir / "ae_playground_latent_stats.json")

    print(f"Run outputs saved to: {output_dir}")
    print(f"Objective: {config['objective']}")
    print(f"Best val loss: {summary_metrics['best_val_loss']:.12f} at epoch {summary_metrics['best_epoch']}")
    print(f"Train recon_mse: {summary_metrics['train_recon_mse']:.12f}")
    print(f"Train near_zero_sdf_mse: {summary_metrics['train_near_zero_sdf_mse']:.12f}")
    print(f"Train xy_chamfer_l2_penalized: {summary_metrics['train_xy_chamfer_l2_penalized']:.12f}")
    print(f"Val xy_chamfer_l2_penalized: {summary_metrics['val_xy_chamfer_l2_penalized']:.12f}")
    print(f"Val xy_contour_success_rate: {summary_metrics['val_xy_contour_success_rate']:.6f}")
    print(f"Val recon_mse: {summary_metrics['val_recon_mse']:.12f}")
    print(f"Val near_zero_sdf_mse: {summary_metrics['val_near_zero_sdf_mse']:.12f}")
    print(f"Test xy_chamfer_l2_penalized: {summary_metrics['test_xy_chamfer_l2_penalized']:.12f}")
    print(f"Test xy_contour_success_rate: {summary_metrics['test_xy_contour_success_rate']:.6f}")
    print(f"Test recon_mse: {summary_metrics['test_recon_mse']:.12f}")
    print(f"Test near_zero_sdf_mse: {summary_metrics['test_near_zero_sdf_mse']:.12f}")
    print(f"Test valid SDF rate: {summary_metrics['test_recon_valid_sdf_rate']:.6f}")
    print(f"Latent std: {summary_metrics['latent_std']:.6f}")


if __name__ == "__main__":
    main()
