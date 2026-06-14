"""Load each FULL-training (n748) model and emit uniform per-case records.

Contract — each record is a dict with decoded airfoils + AoA (the shared endpoints):
    case_num, xy_init, xy_pred_final, xy_true_final   # (2,P) airfoils
    aoa_pred, aoa_true                                 # floats (nan if unavailable)
    step_xy, step_true_xy, progress                    # gradient only (rollout); None for model_a
    xy_samples                                         # optional K stochastic finals (diversity)

compare.py re-encodes xy_* with the SHARED AE -> one identical raw-latent space for both models,
so latent magnitude/direction are fair regardless of each pipeline's own normalization.

gradient: reloaded from its persisted best.pt + autoregressive rollout (fully controlled).
model_a : reads the diag_predictions_a.npz exported by evaluate_generation() (one-shot; no
          per-step trajectory). Falls back to None with a clear message if the npz is missing.
"""
from __future__ import annotations
import sys
import pathlib
import numpy as np
import torch

_GRAD = pathlib.Path(__file__).resolve().parent.parent / "gradient_diffusion_model"
if str(_GRAD) not in sys.path:
    sys.path.insert(0, str(_GRAD))


def _np(xy):
    return np.asarray(xy, dtype=np.float32)


# ----------------------------------------------------------------------------- gradient
def gradient_records(checkpoint, device="cuda", k_samples=0, delta_clip=0.075, ddim_steps=5):
    """Reload the gradient checkpoint, roll every test case out, return (records, ctx).
    ctx = {"ae", "cfg", "encode_raw"} so compare.py can re-encode in the shared AE space."""
    from gradient_diffusion_model.utils import pick_device
    from gradient_diffusion_model.diag_analyse import load_from_checkpoint
    from gradient_diffusion_model.rollout import _case_order, rollout_case
    from gradient_diffusion_model.plotting import _decode_z
    from gradient_diffusion_model.dataset import encode_airfoils

    dev = pick_device(device)
    cfg, ae, net, ddpm, stats, test_ds, test_pairs = load_from_checkpoint(checkpoint, dev, None)
    order = _case_order(test_pairs)

    def decode(lat):
        return _np(_decode_z(ae, lat, cfg)[0])

    def encode_raw(xy_list):
        arr = np.stack([_np(x) for x in xy_list], axis=0)
        return encode_airfoils(ae, arr, dev, cfg.batch_size, cfg.z_ae_mode, False)  # raw AE latents

    def recon(xy_list):
        """AE encode->decode round-trip (the reconstruction FLOOR), via the shared AE in the
        normalized space _decode_z expects. Returns the reconstructed airfoils."""
        arr = np.stack([_np(x) for x in xy_list], axis=0)
        z = encode_airfoils(ae, arr, dev, cfg.batch_size, cfg.z_ae_mode, True)  # normalized
        out = []
        for i in range(len(z)):
            lat = torch.as_tensor(z[i:i + 1], dtype=torch.float32, device=dev)
            out.append(_np(_decode_z(ae, lat, cfg)[0]))
        return out

    # optional decoupled AoA head (per-case final AoA via init + accumulated increments)
    aoa_by_case = {}
    try:
        from gradient_diffusion_model.aoa import load_aoa_head, _eval_aoa
        head_path = pathlib.Path(checkpoint).resolve().parent / "aoa_head.pt"
        if head_path.exists():
            anet, ast = load_aoa_head(str(head_path), dev)
            aoa_by_case = _gradient_aoa_percase(anet, ast, test_pairs, dev)
    except Exception as e:
        print(f"[adapters] gradient AoA head skipped ({type(e).__name__}: {e})")

    cur = test_pairs["current_airfoils_np"]; nxt = test_pairs["next_airfoils_np"]
    prog = np.asarray(test_pairs.get("progress_np", np.zeros(len(test_ds))))
    records = []
    for cn in order:
        seq = order[cn]
        latents, true_final = rollout_case(ae, net, ddpm, seq, test_pairs, test_ds, stats, dev,
                                           ddim_steps=ddim_steps, delta_clip=delta_clip)
        step_xy = [decode(l) for l in latents]
        step_true_xy = [_np(cur[int(i)]) for i in seq] + [_np(nxt[int(seq[-1])])]
        progress = [float(prog[int(i)]) for i in seq] + [1.0]
        samples = []
        for s in range(int(k_samples)):
            torch.manual_seed(1000 + s)
            lat_s, _ = rollout_case(ae, net, ddpm, seq, test_pairs, test_ds, stats, dev,
                                    ddim_steps=ddim_steps, delta_clip=delta_clip)
            samples.append(decode(lat_s[-1]))
        ap, at = aoa_by_case.get(int(cn), (float("nan"), float("nan")))
        records.append({
            "case_num": int(cn),
            "xy_init": step_xy[0], "xy_pred_final": step_xy[-1], "xy_true_final": _np(true_final),
            "aoa_pred": ap, "aoa_true": at,
            "step_xy": step_xy, "step_true_xy": step_true_xy, "progress": progress,
            "xy_samples": samples or None,
        })
    print(f"[adapters] gradient: {len(records)} cases rolled out (delta_clip={delta_clip}, "
          f"ddim={ddim_steps}, k_samples={k_samples})")
    return records, {"ae": ae, "cfg": cfg, "encode_raw": encode_raw, "recon": recon, "device": dev}


def _gradient_aoa_percase(anet, ast, pairs, device):
    """Per-case FINAL AoA (init alpha + accumulated predicted increments) from the decoupled head."""
    from gradient_diffusion_model.aoa import _raw_features
    import numpy as _np2
    case = _np2.asarray(pairs["case_nums_np"]); slc = _np2.asarray(pairs["slice_curr_np"])
    alpha_cur = _np2.asarray(pairs["alpha_current_np"]).reshape(-1)
    alpha_nxt = _np2.asarray(pairs["alpha_np"]).reshape(-1)
    X = _raw_features(pairs)
    with torch.no_grad():
        Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        d_pred = anet.sample(Xt, ast).detach().cpu().numpy().reshape(-1) if hasattr(anet, "sample") \
            else anet(Xt).detach().cpu().numpy().reshape(-1)
    out = {}
    for cn in _np2.unique(case):
        idx = _np2.where(case == cn)[0]
        idx = idx[_np2.argsort(slc[idx])]
        a0 = float(alpha_cur[idx[0]])
        pred_final = a0 + float(_np2.sum(d_pred[idx]))
        true_final = float(alpha_nxt[idx[-1]])
        out[int(cn)] = (pred_final, true_final)
    return out


# ----------------------------------------------------------------------------- model_a
def model_a_records(model_a_dir):
    """Read the diag_predictions_a.npz exported by model_a's evaluate_generation().
    Returns (records, None) — model_a is one-shot, so step_xy/progress are None."""
    d = pathlib.Path(model_a_dir)
    npz = d / "diag_predictions_a.npz"
    if not npz.exists():
        # also look one level down (in case the dir is the run root with a metrics/ child)
        cand = list(d.glob("**/diag_predictions_a.npz"))
        if cand:
            npz = cand[0]
    if not npz.exists():
        print(f"[adapters] model_a npz NOT found under {d} -> run (NO training):\n"
              f"    cd ../model_a_newAE_kopie_new && python -u model_a_diag.py --out {d}\n"
              f"  (loads checkpoint_ddm/ + shared AE, writes diag_predictions_a.npz).")
        return [], None
    z = np.load(npz)
    case_nums = z["case_nums"]
    records = []
    for i in range(len(case_nums)):
        records.append({
            "case_num": int(case_nums[i]),
            "xy_init": _np(z["xy_init"][i]),
            "xy_pred_final": _np(z["xy_pred_final"][i]),
            "xy_true_final": _np(z["xy_true_final"][i]),
            "aoa_pred": float(z["aoa_pred"][i]), "aoa_true": float(z["aoa_true"][i]),
            "step_xy": None, "step_true_xy": None, "progress": None, "xy_samples": None,
        })
    print(f"[adapters] model_a: {len(records)} cases from {npz}")
    return records, None
