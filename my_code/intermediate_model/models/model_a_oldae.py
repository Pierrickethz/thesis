from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from components import SDF
from components import sampler1D_a_oldae, unet1D_a_oldae
from metrics.model_a_oldae_metrics import evaluate_block_a_oldae, test_evaluation_oldae
from models import model_a_new


DATA_DIR = None
OUTPUT_DIR = None
CHECKPOINT_DIR = None
CACHE_DIR = None

TRAIN_FRACTION = 100.0
SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LR = 1e-4
H = 64
W = 64
T = 1000
N_DIM = 32
FORWARD_PLOT_IDX = 222
FORCE_TRAIN = False
SAVE_TRAINING_PLOTS = True
SAVE_DIFFUSION_PLOTS = True
SAVE_AE_CHECKPOINT = True
SAVE_DIFFUSION_CHECKPOINT = True

A_OLDAE_START_X = 1e-5
A_OLDAE_END_X = 5e-3
A_OLDAE_START_ALPHA = 1e-5
A_OLDAE_END_ALPHA = 5e-3

SDF_AE_LATENT_IMG_DIM = 64
SDF_AE_BOTTLENECK_DIM = 3
SDF_AE_CHANNELS = (16, 32, 64)
SDF_AE_EPOCHS = 80
SDF_AE_BATCH_SIZE = 64
SDF_AE_LR = 1e-3
SDF_AE_CHECKPOINT_TAG = "oldae_like_64x64_latent64_b3"
SDF_AE_NEAR_ZERO_THRESHOLD = 0.010
SDF_AE_NEAR_ZERO_WEIGHT = 0.0
MODEL_A_OLDAE_CHECKPOINT_TAG = "oldae_like_t1000_e100_n32"


def _repeat_latent(latent_vec):
    return latent_vec.unsqueeze(-1).repeat(1, 1, N_DIM)


def train_or_load_model_oldae(
    unet,
    sampler,
    sdf_model,
    train_loader,
    val_loader,
    checkpoint_path: Path,
    history_path: Path,
    device: str,
    save_checkpoint: bool = True,
):
    history = {
        "train_total": [],
        "train_latent": [],
        "train_alpha": [],
        "val_total": [],
        "val_latent": [],
        "val_alpha": [],
    }

    if save_checkpoint and checkpoint_path.exists():
        unet.load_state_dict(torch.load(checkpoint_path, map_location=device))
        unet.eval()
        if history_path.exists():
            history = pd.read_json(history_path).to_dict(orient="list")
        return history

    opt = torch.optim.Adam(unet.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        print(epoch if epoch == 1 else f",{epoch}", end="")
        sys.stdout.flush()
        unet.train()

        train_total = 0.0
        train_x = 0.0
        train_alpha = 0.0
        n_train = 0

        for _, _, c_batch, init_sdf_batch, target_sdf_batch in train_loader:
            c_batch = c_batch.to(device).float()
            init_sdf_batch = init_sdf_batch.to(device).float()
            target_sdf_batch = target_sdf_batch.to(device).float()

            with torch.no_grad():
                init_latent = sdf_model.encode_sdf(init_sdf_batch)
                target_latent = sdf_model.encode_sdf(target_sdf_batch)
                x0_cond = _repeat_latent(init_latent)
                x_0 = _repeat_latent(target_latent)

            alpha_0 = c_batch[:, 3:4]
            bs = c_batch.shape[0]
            t = torch.randint(0, T, (bs,), device=device).long()

            x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
            alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
            alpha_noisy = alpha_noisy.view(bs, 1)
            alpha_noise = alpha_noise.view(bs, 1)

            x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
            total_loss, loss_x, loss_alpha = sampler.loss(
                x_noise=x_noise,
                x_noise_pred=x_noise_pred,
                alpha_noise=alpha_noise,
                alpha_noise_pred=alpha_noise_pred,
                return_components=True,
            )

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()

            train_total += total_loss.item() * bs
            train_x += loss_x.item() * bs
            train_alpha += loss_alpha.item() * bs
            n_train += bs

        history["train_total"].append(train_total / n_train)
        history["train_latent"].append(train_x / n_train)
        history["train_alpha"].append(train_alpha / n_train)

        unet.eval()
        val_total = 0.0
        val_x = 0.0
        val_alpha = 0.0
        n_val = 0

        with torch.no_grad():
            for _, _, c_batch, init_sdf_batch, target_sdf_batch in val_loader:
                c_batch = c_batch.to(device).float()
                init_sdf_batch = init_sdf_batch.to(device).float()
                target_sdf_batch = target_sdf_batch.to(device).float()

                init_latent = sdf_model.encode_sdf(init_sdf_batch)
                target_latent = sdf_model.encode_sdf(target_sdf_batch)
                x0_cond = _repeat_latent(init_latent)
                x_0 = _repeat_latent(target_latent)

                alpha_0 = c_batch[:, 3:4]
                bs = c_batch.shape[0]
                t = torch.randint(0, T, (bs,), device=device).long()

                x_noisy, x_noise = sampler.schedule_x.forward_diffusion_sample(x_0, t)
                alpha_noisy, alpha_noise = sampler.schedule_alpha.forward_diffusion_sample(alpha_0, t)
                alpha_noisy = alpha_noisy.view(bs, 1)
                alpha_noise = alpha_noise.view(bs, 1)

                x_noise_pred, alpha_noise_pred = unet(x_noisy, alpha_noisy, c_batch, x0_cond, t)
                total_loss, loss_x, loss_alpha = sampler.loss(
                    x_noise=x_noise,
                    x_noise_pred=x_noise_pred,
                    alpha_noise=alpha_noise,
                    alpha_noise_pred=alpha_noise_pred,
                    return_components=True,
                )

                val_total += total_loss.item() * bs
                val_x += loss_x.item() * bs
                val_alpha += loss_alpha.item() * bs
                n_val += bs

        history["val_total"].append(val_total / n_val)
        history["val_latent"].append(val_x / n_val)
        history["val_alpha"].append(val_alpha / n_val)

    print()

    if save_checkpoint:
        torch.save(unet.state_dict(), checkpoint_path)
        pd.DataFrame(history).to_json(history_path)
    return history


def plot_true_vs_generated_airfoils_oldae(
    init_sdf_test,
    target_sdf_test,
    c_test,
    sdf_model,
    sampler,
    unet,
    spec,
    sdf_to_airfoil_points_xy,
    plot_dir: Path,
    device: str,
    filename: str,
    n_samples: int = 5,
    seed: int = 42,
):
    from plotting.plotting import _plot_airfoil_columns

    n_samples = max(1, min(n_samples, len(target_sdf_test)))
    idx = np.random.RandomState(seed).choice(len(target_sdf_test), size=n_samples, replace=False)
    init_sample = np.asarray(init_sdf_test[idx], dtype=np.float32)
    target_sample = np.asarray(target_sdf_test[idx], dtype=np.float32)
    c_sample = np.asarray(c_test[idx], dtype=np.float32)

    x0_sdf = torch.from_numpy(init_sample).to(device).float()
    c_tensor = torch.from_numpy(c_sample).to(device).float()
    with torch.no_grad():
        init_latent = sdf_model.encode_sdf(x0_sdf)
        x0_cond = _repeat_latent(init_latent)
        gen_latent_grid, alpha_final = sampler.sample(model=unet, x0_cond=x0_cond, c=c_tensor)
        gen_latent = gen_latent_grid.mean(dim=-1)
        gen_sdf, _, _ = sdf_model.decode_z(gen_latent)

    gen_sdf_np = gen_sdf.detach().cpu().numpy()
    alpha_final_np = alpha_final.detach().cpu().view(-1).numpy()
    text_overlays = []
    for row in range(n_samples):
        text_overlays.append([
            "",
            "",
            f"alpha true={c_sample[row, 3]:.3f}\nalpha gen={alpha_final_np[row]:.3f}",
        ])

    _plot_airfoil_columns(
        columns=[init_sample, target_sample, gen_sdf_np],
        titles=["initial", "target final", "generated final"],
        plot_dir=plot_dir,
        filename=filename,
        spec=spec,
        sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
        indices=idx,
        text_overlays=text_overlays,
    )


def main(prepared):
    from plotting.plotting import plot_sdf_autoencoder_reconstructions, plot_training_curves

    script_path = Path(__file__).resolve()
    module_root = script_path.parent.parent.resolve()
    repo_root = module_root.parent.resolve()
    data_dir = model_a_new.resolve_data_dir(repo_root, DATA_DIR)
    output_dir = model_a_new.ensure_dir(model_a_new.resolve_path_arg(OUTPUT_DIR, repo_root) if OUTPUT_DIR else repo_root / "outputs" / "model_a_oldae")
    checkpoint_dir = model_a_new.ensure_dir(model_a_new.resolve_path_arg(CHECKPOINT_DIR, repo_root) if CHECKPOINT_DIR else repo_root / "checkpoints" / "model_a_oldae")
    plot_dir = model_a_new.ensure_dir(output_dir / "plots")
    metrics_dir = model_a_new.ensure_dir(output_dir / "metrics")
    log_path = output_dir / "run.log"

    log_file = open(log_path, "w", encoding="utf-8")
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = model_a_new.Tee(sys.__stdout__, log_file)
    sys.stderr = model_a_new.Tee(sys.__stderr__, log_file)

    try:
        model_a_new.set_seed(SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sdf_to_airfoil_points_xy = SDF.sdf_to_airfoil_points_xy

        c_train_np = prepared["c_train_np"]
        c_val_np = prepared["c_val_np"]
        c_test_np = prepared["c_test_np"]
        spec = prepared["spec"]
        spec_dict = prepared["spec_dict"]
        cache_init_train = prepared["cache_init_train"]
        cache_target_train = prepared["cache_target_train"]
        cache_init_val = prepared["cache_init_val"]
        cache_target_val = prepared["cache_target_val"]
        cache_init_test = prepared["cache_init_test"]
        cache_target_test = prepared["cache_target_test"]
        pair_counts = prepared.get("pair_counts", {})

        model_a_new.save_json(spec_dict, metrics_dir / "sdf_spec_a_oldae.json")

        train_dataset = model_a_new.AirfoilPairConditionSDFDataset(
            prepared["init_airfoils_train_np"],
            prepared["target_airfoils_train_np"],
            c_train_np,
            cache_init_train,
            cache_target_train,
        )
        val_dataset = model_a_new.AirfoilPairConditionSDFDataset(
            prepared["init_airfoils_val_np"],
            prepared["target_airfoils_val_np"],
            c_val_np,
            cache_init_val,
            cache_target_val,
        )
        test_dataset = model_a_new.AirfoilPairConditionSDFDataset(
            prepared["init_airfoils_test_np"],
            prepared["target_airfoils_test_np"],
            c_test_np,
            cache_init_test,
            cache_target_test,
        )

        n_train_total = len(train_dataset)
        n_train_fraction = int(round(n_train_total * TRAIN_FRACTION / 100.0))
        n_train_fraction = max(1, min(n_train_total, n_train_fraction))
        train_idx = np.random.RandomState(SEED).permutation(n_train_total)[:n_train_fraction].tolist()
        train_subset = Subset(train_dataset, train_idx)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(train_subset) >= BATCH_SIZE)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        sdf_model = SDF.SDFAutoencoder(
            H=H,
            W=W,
            latent_img_dim=SDF_AE_LATENT_IMG_DIM,
            bottleneck_dim=SDF_AE_BOTTLENECK_DIM,
            channels=SDF_AE_CHANNELS,
            compress_latent=True,
        ).to(device)
        ae_checkpoint_path = checkpoint_dir / f"sdf_ae_{SDF_AE_CHECKPOINT_TAG}.pt"
        ae_history_path = checkpoint_dir / f"sdf_ae_history_{SDF_AE_CHECKPOINT_TAG}.json"

        target_sdf_train_np = np.load(cache_target_train, mmap_mode="r")
        target_sdf_val_np = np.load(cache_target_val, mmap_mode="r")
        target_sdf_test_np = np.load(cache_target_test, mmap_mode="r")

        model_a_new.SDF_AE_EPOCHS = SDF_AE_EPOCHS
        model_a_new.SDF_AE_BATCH_SIZE = SDF_AE_BATCH_SIZE
        model_a_new.SDF_AE_LR = SDF_AE_LR
        model_a_new.SDF_AE_NEAR_ZERO_THRESHOLD = SDF_AE_NEAR_ZERO_THRESHOLD
        model_a_new.SDF_AE_NEAR_ZERO_WEIGHT = SDF_AE_NEAR_ZERO_WEIGHT

        sdf_model, ae_history = model_a_new.train_or_load_sdf_autoencoder(
            sdf_model=sdf_model,
            train_sdf_np=target_sdf_train_np,
            val_sdf_np=target_sdf_val_np,
            checkpoint_path=ae_checkpoint_path,
            history_path=ae_history_path,
            device=device,
            save_checkpoint=SAVE_AE_CHECKPOINT,
        )
        model_a_new.save_json(ae_history, metrics_dir / "sdf_ae_history_a_oldae.json")

        ae_test_metrics = model_a_new.evaluate_sdf_autoencoder(sdf_model, target_sdf_test_np, device=device)
        model_a_new.save_json(ae_test_metrics, metrics_dir / "sdf_ae_test_metrics_a_oldae.json")

        unet = unet1D_a_oldae.SimpleUNetAoAInitOldAE(
            n_dim=N_DIM,
            x_channels=SDF_AE_BOTTLENECK_DIM,
            c_dim=4,
            hidden_dim=64,
            time_dim=64,
            cond_dim=32,
        ).to(device)
        sampler = sampler1D_a_oldae.SimpleSamplerAoAOldAE(
            T=T,
            start_x=A_OLDAE_START_X,
            end_x=A_OLDAE_END_X,
            start_alpha=A_OLDAE_START_ALPHA,
            end_alpha=A_OLDAE_END_ALPHA,
            device=device,
        )

        checkpoint_path = checkpoint_dir / f"model_a_oldae_unet_{MODEL_A_OLDAE_CHECKPOINT_TAG}.pt"
        history_path = checkpoint_dir / f"model_a_oldae_unet_history_{MODEL_A_OLDAE_CHECKPOINT_TAG}.json"
        if FORCE_TRAIN and checkpoint_path.exists():
            checkpoint_path.unlink()
            if history_path.exists():
                history_path.unlink()

        history = train_or_load_model_oldae(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
            device=device,
            save_checkpoint=SAVE_DIFFUSION_CHECKPOINT,
        )
        pd.DataFrame(history).to_csv(metrics_dir / "training_history_a_oldae.csv", index=False)
        model_a_new.save_json(history, metrics_dir / "training_history_a_oldae.json")

        test_metrics = test_evaluation_oldae(unet, sampler, sdf_model, test_loader, device, T, N_DIM)
        model_a_new.save_json(test_metrics, metrics_dir / "test_noise_metrics_a_oldae.json")

        history_for_plot = {
            "train_total": history["train_total"],
            "val_total": history["val_total"],
        }
        if SAVE_TRAINING_PLOTS:
            plot_training_curves(history_for_plot, test_metrics["test_total_loss"], plot_dir, filename="train_val_test_log_a_oldae.png")

        block_metrics, airfoil_stats_df = evaluate_block_a_oldae(
            unet=unet,
            sampler=sampler,
            sdf_model=sdf_model,
            test_loader=test_loader,
            device=device,
            spec=spec,
            sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
            n_dim=N_DIM,
        )
        model_a_new.save_json(block_metrics, metrics_dir / "generation_metrics_a_oldae.json")
        airfoil_stats_df.to_csv(metrics_dir / "block_a_airfoil_statistics_per_sample_a_oldae.csv", index=False)

        if SAVE_DIFFUSION_PLOTS:
            plot_sdf_autoencoder_reconstructions(
                sdf_batch=target_sdf_test_np,
                sdf_model=sdf_model,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="sdf_ae_reconstructions_a_oldae.png",
                seed=SEED,
            )
            plot_true_vs_generated_airfoils_oldae(
                init_sdf_test=np.load(cache_init_test, mmap_mode="r"),
                target_sdf_test=target_sdf_test_np,
                c_test=c_test_np,
                sdf_model=sdf_model,
                sampler=sampler,
                unet=unet,
                spec=spec,
                sdf_to_airfoil_points_xy=sdf_to_airfoil_points_xy,
                plot_dir=plot_dir,
                device=device,
                filename="true_vs_generated_airfoils_a_oldae.png",
                seed=SEED,
            )

        model_a_new.save_json(
            {
                "data_dir": str(data_dir),
                "train_fraction": TRAIN_FRACTION,
                "n_train_fraction": n_train_fraction,
                "checkpoint_path": str(checkpoint_path),
                "ae_checkpoint_path": str(ae_checkpoint_path),
                "pair_counts": pair_counts,
                "seed": SEED,
                "checkpoint_tag": MODEL_A_OLDAE_CHECKPOINT_TAG,
                "latent_dim": SDF_AE_BOTTLENECK_DIM,
                "latent_img_dim": SDF_AE_LATENT_IMG_DIM,
                "n_dim": N_DIM,
                "start_x": A_OLDAE_START_X,
                "end_x": A_OLDAE_END_X,
                "start_alpha": A_OLDAE_START_ALPHA,
                "end_alpha": A_OLDAE_END_ALPHA,
            },
            output_dir / "run_metadata.json",
        )
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        log_file.close()
