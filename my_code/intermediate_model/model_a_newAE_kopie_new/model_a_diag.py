"""Load model_a's SAVED DDM checkpoint (checkpoint_ddm/) + the shared AE and run ONLY inference
on the test set -> writes diag_predictions_a.npz for Model_Diagnose.

NO training, NO run_pipeline, NO fraction loop, NO AoA-head training. It just reloads the
already-trained weights from
    model_a_newAE_kopie_new/checkpoint_ddm/{ddm_unet_state_dict.pt, ddm_stats.pt}
(the most recent model_a run = full-data n748) and reuses model_a's own evaluate_generation().

    python -u model_a_diag.py --out <dir for the npz> --device auto
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch

if __package__:
    from . import model, pipeline
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import model
    import pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="dir to write diag_predictions_a.npz (default: dataefficiency/.../_n748)")
    ap.add_argument("--ddm_dir", default=None,
                    help="override the checkpoint dir (default: model_a's checkpoint_ddm/)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    ddm_state = model.DDM_STATE_PATH
    ddm_stats_p = model.DDM_STATS_PATH
    if args.ddm_dir:
        ddm_state = Path(args.ddm_dir) / "ddm_unet_state_dict.pt"
        ddm_stats_p = Path(args.ddm_dir) / "ddm_stats.pt"
    if not ddm_state.exists() or not ddm_stats_p.exists():
        raise SystemExit(f"[model_a_diag] no DDM checkpoint at {ddm_state.parent} -> nothing to load "
                         f"(this script does NOT train).")

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "dataefficiency" / "outputs" / "model_a_newAE_kopie_new_n748")
    out.mkdir(parents=True, exist_ok=True)
    model.OUTPUT_DIR = str(out)            # evaluate_generation writes diag_predictions_a.npz here
    model.DATA_DIR = str(pipeline.data_dir_a)
    model.LOADING_AE = True                # load the shared wavy AE (do NOT train it)

    prepared = pipeline.prepare_data_a()
    bae = model.build_ae()
    bae, _ae_stats, ae_loaded = model.train_or_load_ae(
        bae, prepared["all_airfoils_train_np"], prepared["all_airfoils_test_np"], device=device)
    print(f"[model_a_diag] AE loaded_from_checkpoint={ae_loaded}")

    ddm_stats = torch.load(ddm_stats_p, map_location=device, weights_only=False)
    unet = model.build_unet().to(device)
    unet.load_state_dict(torch.load(ddm_state, map_location=device, weights_only=False))
    unet.eval()
    sampler = model.build_sampler()
    lms = model.latent_mean_std_from_ddm_stats(ddm_stats)
    pm = ddm_stats.get("pred_mode") if isinstance(ddm_stats, dict) else "?"
    print(f"[model_a_diag] DDM loaded: {ddm_state}  pred_mode={pm}  (NO training performed)")

    # full test set; evaluate_generation scales c/alpha internally and writes the npz export
    model.evaluate_generation(
        bae, unet, sampler,
        prepared["init_airfoils_test_np"], prepared["target_airfoils_test_np"],
        prepared["c_test_np"], prepared["alpha_test_np"], device,
        case_nums_np=prepared.get("case_nums_test_np"), latent_mean_std=lms,
    )
    npz = out / "diag_predictions_a.npz"
    print(f"[model_a_diag] DONE -> {npz}  exists={npz.exists()}")


if __name__ == "__main__":
    main()
