"""Quick diagnostic: raw delta L2 distribution vs shrinkage threshold."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model
import pipeline

def main():
    device = "cpu"
    model.set_seed(42)

    prepared = pipeline.prepare_data_b(step=5)
    traj_train = prepared["train_trajectory"]
    traj_val   = prepared["val_trajectory"]

    bae = model.build_ae(device)

    for split_name, traj in [("train", traj_train), ("val", traj_val)]:
        z_curr = model.encode_airfoils(bae, traj["pair_curr_airfoils_np"], device=device)
        z_next = model.encode_airfoils(bae, traj["pair_next_airfoils_np"], device=device)

        delta_raw = (z_next - z_curr).reshape(len(z_curr), -1)
        l2 = np.linalg.norm(delta_raw, axis=1)

        threshold = model.LATE_STEP_L1_SHRINK_THRESHOLD
        frac_below = float(np.mean(l2 < threshold))

        print(f"\n[{split_name}] raw delta L2 over {len(l2)} pairs:")
        print(f"  mean={np.mean(l2):.4f}  median={np.median(l2):.4f}")
        print(f"  p10={np.percentile(l2,10):.4f}  p25={np.percentile(l2,25):.4f}")
        print(f"  p75={np.percentile(l2,75):.4f}  p90={np.percentile(l2,90):.4f}  max={np.max(l2):.4f}")
        print(f"  LATE_STEP_L1_SHRINK_THRESHOLD={threshold:.3f}  → {frac_below:.1%} of pairs are below threshold (shrink aktiv)")

    # Also print delta normalization stats
    traj_train_latent = model.build_latent_split(bae, traj_train, device, filter_small_steps=False)
    delta_mean, delta_scale = model.compute_delta_normalization(
        traj_train_latent["z_curr"], traj_train_latent["z_next"]
    )
    print(f"\ndelta_scale: min={delta_scale.min():.4f}  mean={delta_scale.mean():.4f}  max={delta_scale.max():.4f}")
    print(f"delta_mean:  min={delta_mean.min():.4f}   mean={delta_mean.mean():.4f}   max={delta_mean.max():.4f}")
    print(f"latent shape: {traj_train_latent['z_curr'].shape[1:]}")

if __name__ == "__main__":
    main()
