"""Robust AE-floor diagnostic for model_b_newAE_kopie_96."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from diag_common import LOCAL, save_json
import model as model_new
import pipeline as pipe_new

OUT = LOCAL / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def rmse(mse):
    return float(mse) ** 0.5


def main():
    prepared = pipe_new.prepare_data_b(step=5)
    final_xy = np.asarray(prepared["test_trajectory"]["case_final_airfoils_np"], dtype=np.float32)
    init_xy = np.asarray(prepared["test_trajectory"]["case_init_airfoils_np"], dtype=np.float32)
    all_test = np.asarray(prepared["airfoils_test_np"], dtype=np.float32)
    device = "cpu"

    new_bae = model_new.build_ae(device)
    new_final = model_new.evaluate_bezier_autoencoder_b(new_bae, final_xy, device)
    new_init = model_new.evaluate_bezier_autoencoder_b(new_bae, init_xy, device)
    new_global = model_new.evaluate_bezier_autoencoder_b(new_bae, all_test, device)

    summary = {
        "new_ae": {
            "global_n": int(len(all_test)),
            "global_xy_recon_mse": new_global["xy_recon_mse"],
            "global_xy_recon_rmse": rmse(new_global["xy_recon_mse"]),
            "final_n": int(len(final_xy)),
            "final_xy_recon_mse": new_final["xy_recon_mse"],
            "final_xy_recon_rmse": rmse(new_final["xy_recon_mse"]),
            "init_n": int(len(init_xy)),
            "init_xy_recon_mse": new_init["xy_recon_mse"],
            "init_xy_recon_rmse": rmse(new_init["xy_recon_mse"]),
        },
        "old_ae": {"available": False, "reason": "Not required for kopie pipeline; old model_b import is optional."},
    }
    save_json(summary, OUT / "ae_floor_comparison.json")
    print("AE floor comparison")
    print(f"  global rmse={summary['new_ae']['global_xy_recon_rmse']:.5f}")
    print(f"  final  rmse={summary['new_ae']['final_xy_recon_rmse']:.5f}")
    print(f"  init   rmse={summary['new_ae']['init_xy_recon_rmse']:.5f}")
    print(f"  JSON: {OUT / 'ae_floor_comparison.json'}")


if __name__ == "__main__":
    main()
