"""Visual rollout overview for model_b_newAE_kopie_96."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diag_common import prepare_loaded_context, save_json
import model as m

OUT = Path(__file__).resolve().parent / "outputs" / "diag_rollout_trajectory"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    ctx = prepare_loaded_context("cpu")
    traj = ctx["prepared"]["test_trajectory"]
    gen_xy, _, _ = m.rollout_cases(
        ctx["bae"], ctx["unet"], ctx["sampler"], traj, ctx["norm_stats"], ctx["device"],
        geometry_sampling_mode=m.ROLLOUT_GEOMETRY_SAMPLING_MODE,
        geometry_delta_gain=m.ROLLOUT_GEOMETRY_DELTA_GAIN,
        ddim_steps=m.ROLLOUT_GEOMETRY_DDIM_STEPS,
        aoa_sampling_mode=m.ROLLOUT_AOA_SAMPLING_MODE,
    )
    target_xy = np.asarray(traj["case_final_airfoils_np"], dtype=np.float32)
    init_xy = np.asarray(traj["case_init_airfoils_np"], dtype=np.float32)
    case_nums = np.asarray(traj["case_nums_np"], dtype=np.int64)
    mse = np.mean((gen_xy - target_xy) ** 2, axis=(1, 2))
    order = np.argsort(mse)
    picks = np.unique(np.concatenate([order[:3], order[len(order)//2:len(order)//2+3], order[-3:]]))

    n = len(picks)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    for ax, idx in zip(axes.ravel(), picks):
        ax.plot(target_xy[idx, 0], target_xy[idx, 1], color="black", lw=1.4, label="target")
        ax.plot(init_xy[idx, 0], init_xy[idx, 1], color="gray", lw=1.0, alpha=0.7, label="init")
        ax.plot(gen_xy[idx, 0], gen_xy[idx, 1], color="#b85c5c", lw=1.2, label="generated")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"case {int(case_nums[idx])}  mse={mse[idx]:.2e}")
        ax.axis("off")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Rollout overview: init / generated / target")
    fig.tight_layout()
    fig.savefig(OUT / "rollout_overview_all_cases.png", dpi=150)
    plt.close(fig)
    save_json(
        {
            "n_cases": int(len(case_nums)),
            "xy_mse_mean": float(np.mean(mse)),
            "xy_rmse": float(np.sqrt(np.mean(mse))),
            "selected_cases": [int(case_nums[i]) for i in picks],
        },
        OUT / "rollout_trajectory_summary.json",
    )
    print(f"Rollout overview: {OUT / 'rollout_overview_all_cases.png'}")


if __name__ == "__main__":
    main()
