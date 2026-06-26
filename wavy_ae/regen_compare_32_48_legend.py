"""Regenerate the 32CP-vs-48CP waviest-contour reconstruction comparison,
with the legend (target / 32CP / 48CP) shown on the mid-chord panel.

Reuses load_ae / per_xy_mse from compare_aes.py. Run from the wavy_ae/ dir.
"""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_aes import load_ae, per_xy_mse
from wavy_ae.data import load_raw_splits, renorm_batch, waviness_scores
from wavy_ae.metrics import ae_roundtrip

DATA_DIR = "/Users/pierrickdeboer/Desktop/Bachelor Thesis/OptimizingDiffusionSciTech2024-main/data/biased_data"
CKPT_A = "outputs/wavy_ae/wavy_ae_best.pt"          # 32 CP
CKPT_B = "outputs/wavy_ae_cp48/wavy_ae_best.pt"     # 48 CP
LABEL_A, LABEL_B = "32CP", "48CP"
N = 10
OUT = "outputs/compare_32cp_vs_48cp_waviest_legend.png"


def main():
    device = torch.device("cpu")
    _, _, af_test = load_raw_splits(DATA_DIR)
    te = renorm_batch(np.asarray(af_test, dtype=np.float32))
    wav = waviness_scores(te)

    ae_a, ncp_a = load_ae(CKPT_A, device)
    ae_b, ncp_b = load_ae(CKPT_B, device)
    ra = ae_roundtrip(ae_a, te, device)
    rb = ae_roundtrip(ae_b, te, device)
    mse_a = per_xy_mse(te, ra)
    mse_b = per_xy_mse(te, rb)

    order = np.argsort(-wav)[:N]
    print(f"all-test mean: {LABEL_A}({ncp_a}CP)={np.nanmean(mse_a):.3e}  "
          f"{LABEL_B}({ncp_b}CP)={np.nanmean(mse_b):.3e}")

    rows = len(order)
    fig, ax = plt.subplots(rows, 2, figsize=(11, 2.4 * rows))
    if rows == 1:
        ax = np.asarray([ax])
    la = f"{LABEL_A} ({ncp_a}CP)"
    lb = f"{LABEL_B} ({ncp_b}CP)"
    for r, idx in enumerate(order):
        t = te[idx]
        for col, zoom in enumerate((False, True)):
            a = ax[r, col]
            a.plot(t[0], t[1], color="black", lw=1.5, label="target")
            a.plot(ra[idx][0], ra[idx][1], color="#ff7f0e", lw=1.1, label=la)
            a.plot(rb[idx][0], rb[idx][1], color="#9467bd", lw=1.1, label=lb)
            if zoom:
                a.set_xlim(0.2, 0.8)
                m = (t[0] >= 0.2) & (t[0] <= 0.8)
                if np.any(m):
                    ym = t[1][m]
                    a.set_ylim(float(ym.min()) - 0.02, float(ym.max()) + 0.02)
                a.set_xticks([]); a.set_yticks([]); a.grid(alpha=0.25)
                a.set_title(f"mid-chord  |  shape_mse {mse_a[idx]:.2e} → {mse_b[idx]:.2e}", fontsize=8)
                # legend on the mid-chord panel (matches the 96-vs-128 figure)
                if r == 0:
                    a.legend(loc="upper right", fontsize=7)
            else:
                a.set_aspect("equal"); a.axis("off")
                a.set_title(f"idx {idx}  (waviness {wav[idx]:.3f})", fontsize=9)
    plt.tight_layout()
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
