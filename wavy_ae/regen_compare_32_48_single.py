"""Single mid-chord 32CP-vs-48CP reconstruction panel with legend
(target / 32CP / 48CP), picking the wavy contour where 32CP is most clearly
worse than 48CP. Matches the style of the 96-vs-128 panel.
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
OUT = "outputs/compare_32cp_vs_48cp_single_legend.png"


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

    # among the 40 waviest, pick the contour where 32CP is most worse than 48CP
    cand = np.argsort(-wav)[:40]
    gap = mse_a[cand] - mse_b[cand]
    idx = int(cand[int(np.nanargmax(gap))])
    print(f"chosen idx={idx}  waviness={wav[idx]:.3f}  "
          f"32CP shape_mse={mse_a[idx]:.2e}  48CP shape_mse={mse_b[idx]:.2e}")

    t = te[idx]
    fig, a = plt.subplots(figsize=(8.4, 3.1))
    a.plot(t[0], t[1], color="black", lw=1.8, label="target")
    a.plot(ra[idx][0], ra[idx][1], color="#ff7f0e", lw=1.3, label=f"32CP ({ncp_a}CP)")
    a.plot(rb[idx][0], rb[idx][1], color="#9467bd", lw=1.3, label=f"48CP ({ncp_b}CP)")
    a.set_xlim(0.2, 0.8)
    m = (t[0] >= 0.2) & (t[0] <= 0.8)
    if np.any(m):
        ym = t[1][m]
        a.set_ylim(float(ym.min()) - 0.02, float(ym.max()) + 0.02)
    a.set_xticks([]); a.set_yticks([]); a.grid(alpha=0.25)
    a.set_title(f"mid-chord  |  shape_mse {mse_a[idx]:.2e} → {mse_b[idx]:.2e}", fontsize=11)
    a.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
