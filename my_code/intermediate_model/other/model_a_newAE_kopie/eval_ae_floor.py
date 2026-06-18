"""
AE-Floor Evaluation: neuer AE (newAE_kopie) vs alter AE (model_b)
auf den echten Test-Pairs von model_a (init→target, n≈140).

Beantwortet:
  1. Was ist der faire AE-Floor fuer den DDM-Vergleich?
  2. War model_b's DDM (0.00611) wirklich unter dem Floor des alten AE?

Run: python3 eval_ae_floor.py
"""
import sys
import numpy as np
from pathlib import Path

LOCAL   = Path(__file__).resolve().parent            # model_a_newAE_kopie
OLD_AE  = LOCAL.parent / "model_b"                   # alter AE (80 CP)

# ─── neuer AE laden ───────────────────────────────────────────────────────────
sys.path.insert(0, str(LOCAL))
import pipeline as pipe_a
import model    as model_a

prepared = pipe_a.prepare_data_a()
target_xy = np.asarray(prepared["target_airfoils_test_np"], dtype=np.float32)
init_xy   = np.asarray(prepared["init_airfoils_test_np"],   dtype=np.float32)
all_xy    = np.asarray(prepared["all_airfoils_test_np"],     dtype=np.float32)

device = "cpu"
print(f"Test shapes: all={len(all_xy)}, target={len(target_xy)}, init={len(init_xy)}")

# model_a: build_ae() hat kein device-Argument; Checkpoint wird separat geladen
import torch
new_bae = model_a.build_ae().to(device)
_ckpt_path = LOCAL / "checkpoint_ae" / "ae_state_dict.pt"
_ckpt = torch.load(_ckpt_path, map_location=device)
_state = _ckpt.get("model_state_dict", _ckpt) if isinstance(_ckpt, dict) else _ckpt
new_bae.load_state_dict(_state)
new_bae.eval()
print(f"  Checkpoint geladen: {_ckpt_path}")

print("\n[neuer AE] evaluiere ...")
m_new_all    = model_a.evaluate_bezier_autoencoder(new_bae, all_xy,    device)
m_new_target = model_a.evaluate_bezier_autoencoder(new_bae, target_xy, device)
m_new_init   = model_a.evaluate_bezier_autoencoder(new_bae, init_xy,   device)

# ─── alter AE laden ───────────────────────────────────────────────────────────
# model_b braucht seinen eigenen bezier_ae.
# 1. model_a-Pfade aus sys.path raus, model_b vorne rein
sys.path = [p for p in sys.path if str(LOCAL) not in p and "model_a" not in p]
sys.path.insert(0, str(OLD_AE))
# 2. gecachte Module aus model_a aus sys.modules entfernen damit Python neu laed
for _key in list(sys.modules.keys()):
    if _key in ("bezier_ae", "model", "pipeline", "metrics", "plotting", "ddm"):
        del sys.modules[_key]

import importlib.util
spec   = importlib.util.spec_from_file_location("model_b_orig", str(OLD_AE / "model.py"))
mb     = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mb)

old_bae = mb.build_ae(device)
print("[alter AE] evaluiere ...")
m_old_all    = mb.evaluate_bezier_autoencoder_b(old_bae, all_xy,    device)
m_old_target = mb.evaluate_bezier_autoencoder_b(old_bae, target_xy, device)
m_old_init   = mb.evaluate_bezier_autoencoder_b(old_bae, init_xy,   device)

# ─── Ausgabe ──────────────────────────────────────────────────────────────────
def rmse(mse): return float(mse) ** 0.5

print("\n" + "="*70)
print("AE-FLOOR VERGLEICH")
print("="*70)
print(f"\n{'Metrik':<35}  {'Alter AE (80CP)':>16}  {'Neuer AE (32CP)':>16}")
print("-"*70)
print(f"{'Global  all_test RMSE':35s}  {rmse(m_old_all['xy_recon_mse']):16.5f}  {rmse(m_new_all['xy_recon_mse']):16.5f}")
print(f"{'Target  (final) RMSE':35s}  {rmse(m_old_target['xy_recon_mse']):16.5f}  {rmse(m_new_target['xy_recon_mse']):16.5f}")
print(f"{'Init    (start) RMSE':35s}  {rmse(m_old_init['xy_recon_mse']):16.5f}  {rmse(m_new_init['xy_recon_mse']):16.5f}")
print(f"\n{'Global  all_test MSE':35s}  {m_old_all['xy_recon_mse']:16.3e}  {m_new_all['xy_recon_mse']:16.3e}")
print(f"{'Target  (final) MSE':35s}  {m_old_target['xy_recon_mse']:16.3e}  {m_new_target['xy_recon_mse']:16.3e}")

old_floor = rmse(m_old_target["xy_recon_mse"])
new_floor = rmse(m_new_target["xy_recon_mse"])

old_ddm = 0.00611   # model_b bestes Rollout-Ergebnis
new_ddm = 0.00850   # model_b_newAE_kopie (GroupNorm run, bisher bestes)

print("\n" + "="*70)
print("DDM-INDEX (DDM_gen_RMSE / AE_floor_target)")
print("="*70)
print(f"\n  Alter AE: floor={old_floor:.5f}  DDM={old_ddm:.5f}  Index={old_ddm/old_floor:.2f}x")
print(f"  Neuer AE: floor={new_floor:.5f}  DDM={new_ddm:.5f}  Index={new_ddm/new_floor:.2f}x")
print(f"\n  model_b DDM unter globalem Floor?  "
      f"{'JA' if old_ddm < rmse(m_old_all['xy_recon_mse']) else 'NEIN'}")
print(f"  model_b DDM unter target  Floor?   "
      f"{'JA' if old_ddm < old_floor else 'NEIN'}")
print(f"\n  Ziel newAE bei Index 2.0x: xy_rmse ≈ {new_floor * 2.0:.5f}")
print(f"  Ziel newAE bei Index 1.5x: xy_rmse ≈ {new_floor * 1.5:.5f}")
print("="*70)
