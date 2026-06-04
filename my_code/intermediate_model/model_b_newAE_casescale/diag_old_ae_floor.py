"""
Evaluiert den alten AE (model_b, 80CP) auf den 140 Test-Trajectory-Endpunkten.
Vergleich mit neuem AE um den fairen DDM-Index zu berechnen.

Run: python3 diag_old_ae_floor.py
"""
import sys
import numpy as np
import torch
from pathlib import Path

LOCAL  = Path(__file__).resolve().parent          # model_b_newAE_kopie
OLD_B  = LOCAL.parent / "model_b"                 # model_b (alter AE)

# --- neuer AE laden (fuer Vergleich) ---
sys.path.insert(0, str(LOCAL))
import pipeline as pipe_new
import model as model_new

prepared = pipe_new.prepare_data_b(step=5)
final_xy  = np.asarray(prepared["test_trajectory"]["case_final_airfoils_np"], dtype=np.float32)
init_xy   = np.asarray(prepared["test_trajectory"]["case_init_airfoils_np"],  dtype=np.float32)
all_test  = np.asarray(prepared["airfoils_test_np"], dtype=np.float32)

device = "cpu"

# Neuer AE
new_bae = model_new.build_ae(device)
mf_new  = model_new.evaluate_bezier_autoencoder_b(new_bae, final_xy, device)
mg_new  = model_new.evaluate_bezier_autoencoder_b(new_bae, all_test, device)

# --- alter AE laden ---
# model_b braucht seinen eigenen bezier_ae — temporaer sys.path tauschen
sys.path = [p for p in sys.path if str(LOCAL) not in p]
sys.path.insert(0, str(OLD_B))

import importlib.util, importlib
spec = importlib.util.spec_from_file_location("model_b_orig", str(OLD_B / "model.py"))
mb_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mb_mod)

old_bae = mb_mod.build_ae(device)
mf_old  = mb_mod.evaluate_bezier_autoencoder_b(old_bae, final_xy, device)
mg_old  = mb_mod.evaluate_bezier_autoencoder_b(old_bae, all_test, device)

# --- Resultate ---
rmse = lambda mse: float(mse) ** 0.5

print("\n" + "="*65)
print("AE-FLOOR VERGLEICH: alter AE (model_b) vs neuer AE (newAE)")
print("="*65)
print(f"\n{'':30s}  {'alter AE':>12}  {'neuer AE':>12}")
print(f"{'Global  (n=3364) recon RMSE':30s}  {rmse(mg_old['xy_recon_mse']):12.5f}  {rmse(mg_new['xy_recon_mse']):12.5f}")
print(f"{'Final   (n=140)  recon RMSE':30s}  {rmse(mf_old['xy_recon_mse']):12.5f}  {rmse(mf_new['xy_recon_mse']):12.5f}")
print(f"{'Global  (n=3364) recon MSE':30s}  {mg_old['xy_recon_mse']:12.3e}  {mg_new['xy_recon_mse']:12.3e}")
print(f"{'Final   (n=140)  recon MSE':30s}  {mf_old['xy_recon_mse']:12.3e}  {mf_new['xy_recon_mse']:12.3e}")

old_ddm = 0.00611
new_ddm = 0.00850   # GroupNorm run (bisher bestes)

old_floor_140 = rmse(mf_old["xy_recon_mse"])
new_floor_140 = rmse(mf_new["xy_recon_mse"])

print(f"\n{'DDM gen RMSE (bestes Ergebnis)':30s}  {old_ddm:12.5f}  {new_ddm:12.5f}")
print(f"{'DDM-Index (DDM / Floor_140)':30s}  {old_ddm/old_floor_140:12.2f}x  {new_ddm/new_floor_140:12.2f}x")
print(f"\nWar model_b unter seinem Floor (global)?  "
      f"{'JA' if old_ddm < rmse(mg_old['xy_recon_mse']) else 'NEIN'} "
      f"(DDM={old_ddm:.5f} vs global floor={rmse(mg_old['xy_recon_mse']):.5f})")
print(f"War model_b unter seinem Floor (140)?     "
      f"{'JA' if old_ddm < old_floor_140 else 'NEIN'} "
      f"(DDM={old_ddm:.5f} vs 140-floor={old_floor_140:.5f})")
print(f"\nZiel newAE bei Index=2.0: xy_rmse = {new_floor_140*2.0:.5f}")
print(f"Ziel newAE bei Index=1.5: xy_rmse = {new_floor_140*1.5:.5f}")
print("="*65)
