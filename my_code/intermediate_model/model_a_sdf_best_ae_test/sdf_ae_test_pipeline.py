from pathlib import Path

import numpy as np
import pandas as pd
import torch

import model
import pipeline
from components import SDF
from plotting.plotting import plot_sdf_ae_reconstruction_triptych


def main():
    prepared = pipeline.prepare_data_a()
    output_dir = Path(model.OUTPUT_DIR) if model.OUTPUT_DIR else (Path(__file__).resolve().parent / "outputs" / "ae_test")
    plot_dir = model.ensure_dir(output_dir / "plots")
    metrics_dir = model.ensure_dir(output_dir / "metrics")
    csv_dir = model.ensure_dir(metrics_dir / "csv")
    ae_checkpoint_dir = model.ensure_dir(Path(model.AE_CHECKPOINT_DIR) if model.AE_CHECKPOINT_DIR else (Path(__file__).resolve().parent / "checkpoint_ae"))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

    sdf_train_np = np.asarray(np.load(prepared["cache_train"], mmap_mode="r"), dtype=np.float32)
    sdf_val_np = np.asarray(np.load(prepared["cache_val"], mmap_mode="r"), dtype=np.float32)
    sdf_test_np = np.asarray(np.load(prepared["cache_test"], mmap_mode="r"), dtype=np.float32)

    ae_model = SDF.SpatialSDFAutoencoder(
        H=model.H,
        W=model.W,
        latent_channels=model.AE_LATENT_CHANNELS,
        latent_h=model.AE_LATENT_H,
        latent_w=model.AE_LATENT_W,
        channels=model.AE_CHANNELS,
        activation=model.AE_ACTIVATION,
        norm_type=model.AE_NORM_TYPE,
        dropout=model.AE_DROPOUT,
        upsample_mode=model.AE_UPSAMPLE_MODE,
    ).to(device)

    ae_model, ae_stats = model.train_or_load_sdf_ae(
        ae_model=ae_model,
        sdf_train_np=sdf_train_np,
        sdf_val_np=sdf_val_np,
        checkpoint_path=ae_checkpoint_dir / "ae_state_dict.pt",
        stats_path=ae_checkpoint_dir / "ae_stats.json",
        device=device,
    )
    metrics, sample_df, recon_sdf_test_np = model.evaluate_sdf_ae_xy_reconstruction(
        ae_model=ae_model,
        airfoils_np=prepared["airfoils_test_np"],
        sdf_np=sdf_test_np,
        device=device,
        spec=prepared["spec"],
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
    )

    model.save_json(ae_stats, metrics_dir / "ae_training_history.json")
    model.save_json(metrics, metrics_dir / "sdf_ae_test_metrics.json")
    sample_df.to_csv(csv_dir / "sdf_ae_xy_reconstruction_per_sample.csv", index=False)
    plot_sdf_ae_reconstruction_triptych(
        airfoils_xy=prepared["airfoils_test_np"],
        sdf_batch=sdf_test_np,
        recon_sdf_batch=recon_sdf_test_np,
        spec=prepared["spec"],
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        plot_dir=plot_dir,
        filename="sdf_ae_xy_reconstruction_triptych.png",
        selected_indices=model.filtered_plot_indices(len(prepared["airfoils_test_np"])),
    )
    print(f"sdf ae test output: {output_dir}")


if __name__ == "__main__":
    main()
