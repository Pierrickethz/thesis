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

    # The AE's cp_loop_point_batch buffer is sized for a FIXED batch (= ae.batch_size, 32) and the
    # auto_batch path is unreliable here, so encode in chunks of EXACTLY that size and PAD the last
    # partial chunk up to it (then trim). Robust regardless of auto_batch.
    abs_ = int(getattr(ae, "batch_size", cfg.batch_size) or cfg.batch_size)

    def _encode_chunked(arr, normalize):
        out = []
        for i in range(0, len(arr), abs_):
            chunk = np.asarray(arr[i:i + abs_], dtype=np.float32); m = len(chunk)
            if m < abs_:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], abs_ - m, axis=0)], axis=0)
            z = np.asarray(encode_airfoils(ae, chunk, dev, abs_, cfg.z_ae_mode, normalize))
            out.append(z[:m])
        return np.concatenate(out, axis=0)

    def encode_raw(xy_list):
        return _encode_chunked(np.stack([_np(x) for x in xy_list], axis=0), False)  # raw AE latents

    def recon(xy_list):
        """AE encode->decode round-trip via gradient's z_ae_mode path. NOTE: this gives the
        gradient-pipeline floor (~2.8e-5) NOT the true AE floor (~7.5e-7), because cp_transform
        maps the encoder's raw NN output through a [-1,1]->bound transform that introduces error.
        Kept for reference; use recon_direct() for the true shared AE floor."""
        z = _encode_chunked(np.stack([_np(x) for x in xy_list], axis=0), True)  # normalized
        out = []
        for i in range(len(z)):
            lat = torch.as_tensor(z[i:i + 1], dtype=torch.float32, device=dev)
            out.append(_np(_decode_z(ae, lat, cfg)[0]))
        return out

    def recon_direct(xy_list):
        """True shared AE floor via ae.forward() — identical to model_a's evaluate_bezier_autoencoder.
        Bypasses z_ae_mode / cp_transform; gives ~7.5e-7 (same as model_a's own floor metric)."""
        arr = np.stack([_np(x) for x in xy_list], axis=0).astype(np.float32)
        out = []
        with torch.no_grad():
            for i0 in range(0, len(arr), abs_):
                chunk = arr[i0:i0 + abs_]; m = len(chunk)
                if m < abs_:
                    chunk = np.concatenate([chunk, np.repeat(chunk[-1:], abs_ - m, axis=0)], axis=0)
                xt = torch.as_tensor(chunk, dtype=torch.float32, device=dev)
                try:
                    ae.change_auto_batch(True)
                except Exception:
                    pass
                recon_xy, _, _, _, _ = ae(xt)  # ae.forward() = encode(z_ae_mode=False) -> decode
                try:
                    ae.change_auto_batch(False)
                except Exception:
                    pass
                out.extend([_np(recon_xy[j]) for j in range(m)])
        return out[:len(arr)]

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
        latents, true_final = rollout_case(ae, net, ddpm, seq, test_pairs, test_ds, stats, cfg, dev,
                                           ddim_steps=ddim_steps, delta_clip=delta_clip)
        step_xy = [decode(l) for l in latents]
        step_true_xy = [_np(cur[int(i)]) for i in seq] + [_np(nxt[int(seq[-1])])]
        progress = [float(prog[int(i)]) for i in seq] + [1.0]
        samples = []
        for s in range(int(k_samples)):
            torch.manual_seed(1000 + s)
            lat_s, _ = rollout_case(ae, net, ddpm, seq, test_pairs, test_ds, stats, cfg, dev,
                                    ddim_steps=ddim_steps, delta_clip=delta_clip)
            samples.append(decode(lat_s[-1]))
        ap, at = aoa_by_case.get(int(cn), (float("nan"), float("nan")))
        # AE floor = recon of the true final via its PRE-ENCODED latent (decode z_next), exactly
        # the gradient's safe_ae_floor method -- a faithful single round-trip (re-encoding the
        # decoded airfoil was lossy ~20x and inflated the floor).
        zf = torch.as_tensor(test_pairs["z_next"][int(seq[-1])], dtype=torch.float32, device=dev).unsqueeze(0)
        xy_floor = decode(zf)
        records.append({
            "case_num": int(cn),
            "xy_init": step_xy[0], "xy_pred_final": step_xy[-1], "xy_true_final": _np(true_final),
            "xy_floor_final": xy_floor,
            "aoa_pred": ap, "aoa_true": at,
            "step_xy": step_xy, "step_true_xy": step_true_xy, "progress": progress,
            "xy_samples": samples or None,
        })
    print(f"[adapters] gradient: {len(records)} cases rolled out (delta_clip={delta_clip}, "
          f"ddim={ddim_steps}, k_samples={k_samples})")
    # ---- per-step Δ magnitude vs progress (teacher-forced one-step, NATIVE delta space) ----
    # The honest magnitude diagnostic: for every test pair predict ONE step Δz given the TRUE
    # current state, and compare ‖Δz_pred‖ vs ‖Δz_true‖ binned by trajectory progress. This avoids
    # the re-encode scale artifact of the total-displacement scatter. (model_a has no per-step Δ.)
    stepdelta = None
    try:
        d_mean_t = torch.as_tensor(stats["d_mean"], dtype=torch.float32, device=dev)
        d_std_t = torch.as_tensor(stats["d_std"], dtype=torch.float32, device=dev)
        nN = len(test_ds)
        zc2, np2 = test_ds.delta_norm.shape[1], test_ds.delta_norm.shape[2]
        mag_pred = np.empty(nN, np.float64)
        bs = 256
        with torch.no_grad():
            for i0 in range(0, nN, bs):
                idx = list(range(i0, min(i0 + bs, nN)))
                b = {k: torch.stack([test_ds[j][k] for j in idx]).to(dev) for k in ["grad", "z_current", "c", "alpha"]}
                pn = ddpm.ddim_sample(net, (len(idx), zc2, np2), b["grad"], b["z_current"], b["c"], b["alpha"],
                                      num_steps=ddim_steps)
                pr = pn * d_std_t + d_mean_t                                  # raw predicted step
                mag_pred[i0:i0 + len(idx)] = pr.flatten(1).norm(dim=1).cpu().numpy()
        true_norm = torch.as_tensor(test_ds.delta_norm, dtype=torch.float32, device=dev)  # delta_norm is numpy
        true_raw = true_norm * d_std_t + d_mean_t                            # raw true step (=z_next-z_current)
        mag_true = true_raw.flatten(1).norm(dim=1).cpu().numpy()
        progress = np.asarray(test_pairs["progress_np"], np.float64)[:nN]
        stepdelta = {"progress": progress.tolist(), "mag_true": mag_true.tolist(), "mag_pred": mag_pred.tolist()}
        r = float(np.mean(mag_pred) / max(np.mean(mag_true), 1e-12))
        print(f"[adapters] gradient per-step Δ: mean‖pred‖/mean‖true‖ = {r:.3f} over {nN} pairs")
    except Exception as e:
        print(f"[adapters] step-delta diagnostic skipped ({type(e).__name__}: {e})")

    # the AE's cp_loop_point buffer is sized for a FIXED batch (32) -> partial batches (e.g. 140%32)
    # crash encode/decode. auto_batch rebuilds it per actual batch (model_a does the same). Enable it
    # AFTER the rollout (which already ran fine) so only encode_raw/recon use it.
    if hasattr(ae, "change_auto_batch"):
        ae.change_auto_batch(True)
    return records, {"ae": ae, "cfg": cfg, "encode_raw": encode_raw, "recon": recon,
                     "recon_direct": recon_direct,
                     "stepdelta": stepdelta, "device": dev}


def _gradient_aoa_percase(head, st, pairs, device):
    """Per-case FINAL AoA (init alpha + accumulated predicted per-step increments) from the
    decoupled head. Mirrors aoa.aoa_metrics_for_pairs' prediction exactly (head is a dict:
    {"net","ddpm","mode","ck"}; st = {x_mean,x_std,y_mean,y_std})."""
    from gradient_diffusion_model.aoa import _raw_features
    X, _y = _raw_features(pairs)                                    # returns a (X, y) tuple
    Xn = torch.tensor((X - st["x_mean"]) / st["x_std"], dtype=torch.float32, device=device)
    with torch.no_grad():
        if head["mode"] == "mlp":
            pn = head["net"](Xn).cpu().numpy().reshape(-1)
        else:
            ck = head["ck"]; acc = None
            for _ in range(max(1, int(ck.get("n_avg", 8)))):
                s = head["ddpm"].sample(head["net"], Xn, num_steps=int(ck.get("ddim_steps", 20))).cpu().numpy().reshape(-1)
                acc = s if acc is None else acc + s
            pn = acc / max(1, int(ck.get("n_avg", 8)))
    pred = pn * st["y_std"] + st["y_mean"]                          # per-pair predicted ΔAoA (deg)
    case = np.asarray(pairs["case_nums_np"]); slc = np.asarray(pairs["slice_curr_np"])
    a_cur = np.asarray(pairs["alpha_current_np"], np.float64).reshape(-1)
    a_next = np.asarray(pairs["alpha_np"], np.float64).reshape(-1)
    out = {}
    for cn in np.unique(case):
        idx = np.where(case == cn)[0]; idx = idx[np.argsort(slc[idx])]
        out[int(cn)] = (float(a_cur[idx[0]] + np.sum(pred[idx])), float(a_next[idx[-1]]))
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
