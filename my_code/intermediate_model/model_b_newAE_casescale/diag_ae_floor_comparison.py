"""
Vergleiche AE-Floor (alter AE vs neuer AE) auf den 140 Test-Trajectory-Endpunkten.
Damit wissen wir, ob model_b's 0.0061 tatsaechlich unter oder ueber dem Floor lag.
"""
import sys
import numpy as np
import torch
from pathlib import Path

# Pfade
ROOT = Path(__file__).resolve().parents[3]
NEW_AE_DIR = Path(__file__).resolve().parent
OLD_AE_DIR = Path(__file__).resolve().parent.parent / "model_b"

sys.path.insert(0, str(NEW_AE_DIR))
import pipeline as pipe_new
import model as model_new

# --- 1. Lade die 140 Test-Final/Init-Airfoils ---
prepared = pipe_new.prepare_data_b(step=5)
final_xy = np.asarray(prepared["test_trajectory"]["case_final_airfoils_np"], dtype=np.float32)
init_xy  = np.asarray(prepared["test_trajectory"]["case_init_airfoils_np"],  dtype=np.float32)
all_test  = np.asarray(prepared["airfoils_test_np"], dtype=np.float32)
print(f"Test airfoils: {len(all_test)} global, {len(final_xy)} final cases, {len(init_xy)} init cases")

device = "cpu"

# --- 2. Neuer AE (newAE_kopie) ---
new_bae = model_new.build_ae(device)
new_metrics_final = model_new.evaluate_bezier_autoencoder_b(new_bae, final_xy, device)
new_metrics_global = model_new.evaluate_bezier_autoencoder_b(new_bae, all_test, device)

print(f"\n=== Neuer AE (newAE_kopie) ===")
print(f"  Global  (n={len(all_test)}):  xy_recon_mse={new_metrics_global['xy_recon_mse']:.3e}  rmse={new_metrics_global['xy_recon_mse']**0.5:.5f}")
print(f"  Final   (n={len(final_xy)}): xy_recon_mse={new_metrics_final['xy_recon_mse']:.3e}  rmse={new_metrics_final['xy_recon_mse']**0.5:.5f}")

# --- 3. Alter AE (model_b) ---
sys.path.insert(0, str(OLD_AE_DIR))
# model_b braucht seinen eigenen bezier_ae — alten Pfad vorne einfügen
if str(NEW_AE_DIR) in sys.path:
    sys.path.remove(str(NEW_AE_DIR))
import importlib.util
spec = importlib.util.spec_from_file_location("model_b_orig", str(OLD_AE_DIR / "model.py"))
mb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mb)

old_bae = mb.build_ae(device)
old_metrics_final  = mb.evaluate_bezier_autoencoder_b(old_bae, final_xy,  device)
old_metrics_global = mb.evaluate_bezier_autoencoder_b(old_bae, all_test,  device)

print(f"\n=== Alter AE (model_b) ===")
print(f"  Global  (n={len(all_test)}):  xy_recon_mse={old_metrics_global['xy_recon_mse']:.3e}  rmse={old_metrics_global['xy_recon_mse']**0.5:.5f}")
print(f"  Final   (n={len(final_xy)}): xy_recon_mse={old_metrics_final['xy_recon_mse']:.3e}  rmse={old_metrics_final['xy_recon_mse']**0.5:.5f}")

# --- 4. DDM-Index Vergleich ---
old_ddm_rmse = 0.00611   # model_b bestes Ergebnis
new_ddm_rmse = 0.00850   # model_b_newAE_kopie aktuell (GroupNorm run)

old_floor = old_metrics_final["xy_recon_mse"] ** 0.5
new_floor = new_metrics_final["xy_recon_mse"] ** 0.5

print(f"\n=== DDM-Index Vergleich (auf 140 finalen Cases) ===")
print(f"  Alter AE: floor={old_floor:.5f}  DDM={old_ddm_rmse:.5f}  Index={old_ddm_rmse/old_floor:.2f}x")
print(f"  Neuer AE: floor={new_floor:.5f}  DDM={new_ddm_rmse:.5f}  Index={new_ddm_rmse/new_floor:.2f}x")
print(f"\n  -> War model_b unter seinem Floor? {'JA' if old_ddm_rmse < old_floor else 'NEIN'}")
print(f"  -> Wieviel besser muss newAE DDM werden um Index=2.0 zu erreichen: rmse={new_floor*2.0:.5f}")
